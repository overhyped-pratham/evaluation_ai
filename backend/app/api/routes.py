"""Phase 1 REST API routes for EvalAI."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, Header, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, Response, StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import PROJECT_ROOT, get_settings
from app.db.models import AnswerSheet, AuditEntry, Exam, Line, Mark, OcrJob, Page, Question, QuestionPaper, Rubric
from app.db.session import get_db
from app.services.document_service import (
    DocumentValidationError,
    save_uploaded_file,
    split_document_to_pages,
)
from app.services.export_service import (
    _natural_question_sort_key,
    export_exam_csv,
    export_exam_excel,
)
from app.services.grading_service import (
    GradingProviderError,
    GradingValidationError,
    grade_question_for_sheet,
)
from app.services.kaggle_runner import KaggleConfig, KaggleRunnerError, run_kaggle_ocr_job_end_to_end
from app.services.local_trocr_runner import run_local_trocr_for_job
from app.services.ocr_service import (
    OcrBatchImportError,
    count_ruled_line_pixels,
    detect_and_crop_lines,
    export_kaggle_ocr_batch,
    import_kaggle_ocr_results,
    render_line_detection_overlay,
    render_ruled_line_mask_proof,
)
from app.services.annotation.audit_history import build_marking_audit_history
from app.services.annotation.version_manager import (
    AnnotationGenerationError,
    create_annotated_version,
    get_annotation_version,
    list_annotation_versions,
    serialize_annotation_version,
)
from app.services.preprocessing_service import (
    compute_page_diagnostics,
    preprocess_page,
    render_aligned_color_page,
)
from app.services.scan_events import (
    build_sheet_evaluation_summary,
    build_sheet_scan_snapshot,
    format_sse,
    publish_sheet_event,
    subscribe_sheet_events,
    unsubscribe_sheet_events,
)
from app.services.question_mapping_service import map_lines_to_questions
from app.services.question_paper_extraction import (
    QuestionExtractionError,
    extract_question_paper_from_file,
    load_paper_extraction_metadata,
)
from app.services.question_paper_service import (
    QuestionPaperConfirmationError,
    add_or_update_questions,
    confirm_question_paper,
)
from app.services.review_service import (
    ReviewLockError,
    approve_sheet,
    edit_mark,
    edit_ocr_line_text,
    unlock_sheet_for_reapproval,
)
from app.services.rubric_service import (
    RubricValidationError,
    create_rubric_version,
    ensure_dynamic_rubric_for_question,
)
from app.services.anomaly_detector import scan_exam_anomalies, scan_sheet_anomalies
from app.services.verification import (
    ConceptGraphExtractor,
    DocumentRelevanceGuard,
    LanguageCheckEngine,
    SymPyVerificationEngine,
    UnitVerificationEngine,
)


router = APIRouter()


def _schedule_kaggle_run(
    background_tasks: BackgroundTasks,
    db: Session,
    job_id: str,
    notebook_path: Path,
    cfg: KaggleConfig,
) -> None:
    """Run a Kaggle OCR job asynchronously against the same DB engine as the request."""
    bg_session_factory = sessionmaker(
        bind=db.get_bind(),
        autoflush=False,
        autocommit=False,
        expire_on_commit=False,
    )

    def _run() -> None:
        with bg_session_factory() as bg_db:
            try:
                run_kaggle_ocr_job_end_to_end(
                    bg_db,
                    job_id=job_id,
                    notebook_path=notebook_path,
                    config=cfg,
                )
            except Exception as exc:
                try:
                    bg_db.rollback()
                except Exception:
                    pass
                bg_job = bg_db.get(OcrJob, job_id)
                if bg_job is not None:
                    bg_job.status = "failed"
                    bg_job.error_message = str(exc)[:500]
                    bg_db.commit()

    background_tasks.add_task(_run)


def _schedule_local_trocr_run(
    background_tasks: BackgroundTasks,
    db: Session,
    job_id: str,
) -> None:
    """Run local CUDA/CPU TrOCR asynchronously against the same DB engine as the request."""
    bg_session_factory = sessionmaker(
        bind=db.get_bind(),
        autoflush=False,
        autocommit=False,
        expire_on_commit=False,
    )

    def _run() -> None:
        with bg_session_factory() as bg_db:
            try:
                run_local_trocr_for_job(bg_db, job_id=job_id)
            except Exception as exc:
                try:
                    bg_db.rollback()
                except Exception:
                    pass
                bg_job = bg_db.get(OcrJob, job_id)
                if bg_job is not None:
                    bg_job.status = "failed"
                    bg_job.error_message = str(exc)[:500]
                    bg_db.commit()

    background_tasks.add_task(_run)


def _verify_operator_token(x_operator_token: str | None = Header(default=None)) -> None:
    expected = get_settings().operator_api_token
    if expected and expected != "replace_with_operator_token":
        if x_operator_token != expected:
            raise HTTPException(status_code=401, detail="Invalid or missing operator token.")


# ---------- Request Schemas ----------

class ExamCreate(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    subject: str = Field(min_length=1, max_length=120)
    language: str = Field(default="en", pattern="^(en|hi|en-hi)$")


class QuestionItem(BaseModel):
    number: str
    text: str
    max_marks: float = Field(gt=0)
    sub_parts: list[str] = Field(default_factory=list)
    has_diagram: bool = False


class QuestionsUpsert(BaseModel):
    questions: list[QuestionItem]
    user: str = "teacher"
    replace_missing: bool = False


class ConfirmPaperRequest(BaseModel):
    user: str = "teacher"


class CriterionItem(BaseModel):
    name: str
    description: str = ""
    max_marks: float = Field(gt=0)
    expected_concepts: list[str] = Field(default_factory=list)


class RubricCreate(BaseModel):
    criteria: list[CriterionItem]
    reference_answer: str | None = None
    reference_source: str | None = None
    user: str = "coordinator"


class EditMarkRequest(BaseModel):
    awarded: float
    user: str = "teacher"
    comment: str | None = None


class EditLineTextRequest(BaseModel):
    text: str
    user: str = "teacher"
    comment: str | None = None


class ApproveSheetRequest(BaseModel):
    user: str = "teacher"
    comment: str | None = None


class UnlockSheetRequest(BaseModel):
    user: str = "teacher"
    reason: str = Field(min_length=1)


# ---------- Exams ----------

@router.post("/exams", tags=["exams"])
def create_exam(payload: ExamCreate, db: Session = Depends(get_db)) -> dict[str, Any]:
    name = payload.name.strip()
    subject = payload.subject.strip()
    if not name:
        raise HTTPException(status_code=400, detail="Exam name cannot be empty.")
    if not subject:
        raise HTTPException(status_code=400, detail="Exam subject cannot be empty.")
    exam = Exam(name=name, subject=subject, language=payload.language)
    db.add(exam)
    db.commit()
    db.refresh(exam)
    return {"id": exam.id, "name": exam.name, "subject": exam.subject, "language": exam.language, "status": exam.status}


@router.get("/exams", tags=["exams"])
def list_exams(db: Session = Depends(get_db)) -> list[dict[str, Any]]:
    exams = db.query(Exam).all()
    return [{"id": e.id, "name": e.name, "subject": e.subject, "language": e.language, "status": e.status} for e in exams]


# ---------- Question Papers & Confirmation Gate ----------

def _serialize_question_paper(db: Session, paper: QuestionPaper, page_count: int | None = None) -> dict[str, Any]:
    questions = (
        db.query(Question)
        .filter(Question.paper_id == paper.id)
        .all()
    )
    questions = sorted(questions, key=lambda q: _natural_question_sort_key(q.number))
    total_marks = round(sum(float(q.max_marks) for q in questions), 4)
    meta = load_paper_extraction_metadata(paper.source_file) or {}
    return {
        "id": paper.id,
        "exam_id": paper.exam_id,
        "source_filename": Path(paper.source_file).name,
        "page_count": page_count,
        "status": paper.status,
        "is_confirmed": bool(paper.is_confirmed),
        "confirmed_by": paper.confirmed_by,
        "confirmed_at": paper.confirmed_at.isoformat() if paper.confirmed_at else None,
        "total_marks": total_marks,
        "extraction_status": meta.get("extraction_status", "manual"),
        "extraction_model": meta.get("model_id"),
        "subject": meta.get("subject", ""),
        "topics": meta.get("topics", []),
        "instructions": meta.get("instructions", []),
        "stated_total_marks": meta.get("stated_total_marks", 0.0),
        "extracted_hierarchy": meta.get("questions", []),
        "warnings": meta.get("warnings", []),
        "questions": [
            {
                "id": q.id,
                "number": q.number,
                "text": q.text,
                "max_marks": float(q.max_marks),
                "sub_parts": json.loads(q.sub_parts_json or "[]"),
                "has_diagram": bool(q.has_diagram),
                "has_active_rubric": any(r.is_active for r in q.rubrics),
            }
            for q in questions
        ],
    }


def _persist_extracted_questions(db: Session, paper: QuestionPaper, meta: dict[str, Any]) -> None:
    """Persist valid extracted leaf questions (with positive marks) into Question rows."""
    valid_items = [
        {
            "number": q["number"],
            "text": q["text"] or f"Question {q['number']}",
            "max_marks": float(q["max_marks"]),
            "sub_parts": q.get("sub_parts", []),
            "has_diagram": bool(q.get("has_diagram", False)),
        }
        for q in meta.get("flattened_questions", [])
        if float(q.get("max_marks") or 0.0) > 0
    ]
    if valid_items:
        add_or_update_questions(
            db,
            paper_id=paper.id,
            questions_data=valid_items,
            user="system:extractor",
            replace_missing=True,
        )


@router.get("/exams/{exam_id}/question-paper", tags=["question-papers"])
def get_exam_question_paper(exam_id: str, db: Session = Depends(get_db)) -> dict[str, Any] | None:
    exam = db.get(Exam, exam_id)
    if exam is None:
        raise HTTPException(status_code=404, detail="Exam not found.")
    paper = (
        db.query(QuestionPaper)
        .filter(QuestionPaper.exam_id == exam_id)
        .order_by(QuestionPaper.created_at.desc())
        .first()
    )
    if paper is None:
        return None
    return _serialize_question_paper(db, paper)


@router.post("/exams/{exam_id}/question-paper", tags=["question-papers"])
async def upload_question_paper(
    exam_id: str,
    file: UploadFile = File(...),
    auto_extract: bool = Form(default=True),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    exam = db.get(Exam, exam_id)
    if exam is None:
        raise HTTPException(status_code=404, detail="Exam not found.")

    content = await file.read()
    try:
        saved = save_uploaded_file(f"papers/{exam_id}", file.filename or "paper.pdf", content)
        page_dir = saved.parent / f"{saved.stem}_pages"
        pages = split_document_to_pages(saved, page_dir)
    except DocumentValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    paper = QuestionPaper(
        exam_id=exam_id,
        source_file=str(saved),
        status="awaiting_teacher_confirmation",
        is_confirmed=False,
    )
    db.add(paper)
    db.commit()
    db.refresh(paper)

    if auto_extract:
        try:
            meta = extract_question_paper_from_file(paper.source_file)
            _persist_extracted_questions(db, paper, meta)
            db.refresh(paper)
        except QuestionExtractionError as exc:
            from app.services.question_paper_extraction import save_paper_extraction_metadata

            save_paper_extraction_metadata(
                paper.source_file,
                {
                    "extraction_status": "extraction_error",
                    "model_id": None,
                    "subject": "",
                    "topics": [],
                    "instructions": [],
                    "stated_total_marks": 0.0,
                    "total_marks": 0.0,
                    "questions": [],
                    "flattened_questions": [],
                    "warnings": [str(exc)],
                },
            )

    return _serialize_question_paper(db, paper, page_count=len(pages))


@router.post("/question-papers/{paper_id}/extract", tags=["question-papers"])
def rerun_question_paper_extraction(paper_id: str, db: Session = Depends(get_db)) -> dict[str, Any]:
    paper = db.get(QuestionPaper, paper_id)
    if paper is None:
        raise HTTPException(status_code=404, detail="Question paper not found.")
    try:
        meta = extract_question_paper_from_file(paper.source_file)
    except QuestionExtractionError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    _persist_extracted_questions(db, paper, meta)
    db.refresh(paper)
    return _serialize_question_paper(db, paper)


@router.put("/question-papers/{paper_id}/questions", tags=["question-papers"])
def upsert_questions(paper_id: str, payload: QuestionsUpsert, db: Session = Depends(get_db)) -> dict[str, Any]:
    try:
        questions = add_or_update_questions(
            db,
            paper_id=paper_id,
            questions_data=[q.model_dump() for q in payload.questions],
            user=payload.user,
            replace_missing=payload.replace_missing,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    paper = db.get(QuestionPaper, paper_id)
    return {
        "paper_id": paper_id,
        "is_confirmed": bool(paper.is_confirmed) if paper else False,
        "total_marks": round(sum(float(q.max_marks) for q in questions), 4),
        "questions": [
            {
                "id": q.id,
                "number": q.number,
                "text": q.text,
                "max_marks": q.max_marks,
                "sub_parts": json.loads(q.sub_parts_json or "[]"),
                "has_diagram": q.has_diagram,
            }
            for q in questions
        ],
    }


@router.post("/question-papers/{paper_id}/confirm", tags=["question-papers"])
def confirm_paper(paper_id: str, payload: ConfirmPaperRequest, db: Session = Depends(get_db)) -> dict[str, Any]:
    try:
        paper = confirm_question_paper(db, paper_id=paper_id, user=payload.user)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"id": paper.id, "is_confirmed": paper.is_confirmed, "confirmed_by": paper.confirmed_by, "status": paper.status}


# ---------- Rubrics ----------

@router.post("/questions/{question_id}/rubrics", tags=["rubrics"])
def create_rubric(question_id: str, payload: RubricCreate, db: Session = Depends(get_db)) -> dict[str, Any]:
    try:
        rubric = create_rubric_version(
            db,
            question_id=question_id,
            criteria_data=[c.model_dump() for c in payload.criteria],
            user=payload.user,
            reference_answer=payload.reference_answer,
            reference_source=payload.reference_source,
        )
    except RubricValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {
        "id": rubric.id,
        "question_id": rubric.question_id,
        "version": rubric.version,
        "is_active": rubric.is_active,
        "criteria": [
            {"id": c.id, "name": c.name, "max_marks": c.max_marks, "description": c.description}
            for c in rubric.criteria
        ],
    }


# ---------- Answer Sheets & Preprocessing ----------

@router.post("/exams/{exam_id}/sheets", tags=["sheets"])
async def upload_answer_sheet(
    exam_id: str,
    background_tasks: BackgroundTasks,
    student_ref: str = Form(..., description="Anonymized student reference only"),
    language: str = Form(default="en"),
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    exam = db.get(Exam, exam_id)
    if exam is None:
        raise HTTPException(status_code=404, detail="Exam not found.")

    content = await file.read()
    try:
        saved = save_uploaded_file(f"sheets/{exam_id}", file.filename or "sheet.pdf", content)
        page_dir = saved.parent / f"{saved.stem}_pages"
        page_paths = split_document_to_pages(saved, page_dir)
    except DocumentValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    sheet = AnswerSheet(
        exam_id=exam_id,
        anonymized_student_ref=student_ref.strip(),
        source_file=str(saved),
        status="awaiting_ocr_batch",
    )
    db.add(sheet)
    db.flush()

    total_lines = 0
    page_summaries = []
    for idx, raw_page_path in enumerate(page_paths, start=1):
        processed_path = raw_page_path.parent / f"page_{idx:03d}_processed.png"
        prep = preprocess_page(raw_page_path, processed_path)
        page = Page(
            sheet_id=sheet.id,
            page_number=idx,
            image_path=str(raw_page_path),
            processed_image_path=str(prep.processed_path),
            quality_score=prep.quality_score,
            skew_angle_deg=prep.skew_angle_deg,
            is_poor_quality=prep.is_poor_quality,
            quality_flags_json=json.dumps(prep.quality_flags),
        )
        db.add(page)
        db.flush()

        crops_dir = raw_page_path.parent / f"page_{idx:03d}_lines"
        detected = detect_and_crop_lines(prep.processed_path, crops_dir, f"{sheet.id}_p{idx:02d}")
        for dline in detected:
            ln = Line(
                page_id=page.id,
                line_order=dline.line_order,
                crop_path=str(dline.crop_path),
                bbox_json=json.dumps(list(dline.bbox)),
                language=language,
                ocr_status="pending_kaggle_batch",
            )
            db.add(ln)
        total_lines += len(detected)
        page_summaries.append(
            {
                "page_id": page.id,
                "page_number": idx,
                "quality_score": prep.quality_score,
                "skew_angle_deg": prep.skew_angle_deg,
                "blur_variance": prep.blur_variance,
                "contrast_stddev": prep.contrast_stddev,
                "ink_ratio": prep.ink_ratio,
                "is_poor_quality": prep.is_poor_quality,
                "quality_flags": prep.quality_flags,
                "line_count": len(detected),
                "raw_image_url": f"/api/v1/pages/{page.id}/image?variant=raw",
                "processed_image_url": f"/api/v1/pages/{page.id}/image?variant=processed",
                "overlay_image_url": f"/api/v1/pages/{page.id}/image?variant=overlay",
                "mask_image_url": f"/api/v1/pages/{page.id}/image?variant=mask",
            }
        )

    db.commit()

    auto_job_info: dict[str, Any] | None = None
    settings = get_settings()
    if settings.local_trocr_enabled and total_lines > 0:
        page_ids = [p["page_id"] for p in page_summaries]
        pending_lines = (
            db.query(Line)
            .filter(Line.page_id.in_(page_ids), Line.ocr_status == "pending_kaggle_batch")
            .all()
        )
        job = export_kaggle_ocr_batch(db, exam_id=exam_id, lines=pending_lines)
        job.status = "local_loading_model"
        sheet.status = "awaiting_kaggle_run"
        db.commit()

        _schedule_local_trocr_run(background_tasks, db, job.id)
        auto_job_info = {
            "job_id": job.id,
            "status": "local_loading_model",
            "mode": "local_trocr",
            "model_id": settings.local_trocr_model_id,
        }
    elif settings.kaggle_auto_trigger and total_lines > 0:
        try:
            cfg = KaggleConfig.from_env()
            notebook_path = PROJECT_ROOT / "kaggle" / "trocr_batch_inference.ipynb"
            if notebook_path.exists():
                page_ids = [p["page_id"] for p in page_summaries]
                pending_lines = (
                    db.query(Line)
                    .filter(Line.page_id.in_(page_ids), Line.ocr_status == "pending_kaggle_batch")
                    .all()
                )
                job = export_kaggle_ocr_batch(db, exam_id=exam_id, lines=pending_lines)
                sheet.status = "awaiting_kaggle_run"
                db.commit()

                _schedule_kaggle_run(background_tasks, db, job.id, notebook_path, cfg)
                auto_job_info = {
                    "job_id": job.id,
                    "status": "scheduled_kaggle_run",
                    "dataset_ref": cfg.dataset_ref,
                    "kernel_ref": cfg.kernel_ref,
                }
        except KaggleRunnerError as exc:
            auto_job_info = {"status": "auto_trigger_skipped", "reason": str(exc)}

    return {
        "sheet_id": sheet.id,
        "status": sheet.status,
        "page_count": len(page_summaries),
        "total_lines": total_lines,
        "pages": page_summaries,
        "kaggle_ocr_job": auto_job_info,
        "ocr_note": (
            "Local TrOCR inference was scheduled automatically in the background."
            if auto_job_info and auto_job_info.get("mode") == "local_trocr"
            else "Kaggle TrOCR batch run was scheduled automatically in the background."
            if auto_job_info and auto_job_info.get("status") == "scheduled_kaggle_run"
            else "English OCR uses a Kaggle TrOCR batch. Export the job ZIP or configure KAGGLE_AUTO_TRIGGER / LOCAL_TROCR_ENABLED."
        ),
    }


@router.get("/sheets", tags=["sheets"])
def list_all_sheets(db: Session = Depends(get_db)) -> list[dict[str, Any]]:
    exams_by_id = {e.id: e for e in db.query(Exam).all()}
    sheets = db.query(AnswerSheet).order_by(AnswerSheet.created_at.desc()).all()
    rows: list[dict[str, Any]] = []
    for s in sheets:
        pages = db.query(Page).filter(Page.sheet_id == s.id).all()
        page_ids = [p.id for p in pages]
        line_count = db.query(Line).filter(Line.page_id.in_(page_ids)).count() if page_ids else 0
        ex = exams_by_id.get(s.exam_id)
        rows.append(
            {
                "sheet_id": s.id,
                "exam_id": s.exam_id,
                "exam_name": ex.name if ex else "",
                "exam_subject": ex.subject if ex else "",
                "student_ref": s.anonymized_student_ref,
                "source_filename": Path(s.source_file).name,
                "status": s.status,
                "page_count": len(pages),
                "total_lines": line_count,
                "created_at": s.created_at.isoformat() if s.created_at else None,
            }
        )
    return rows


@router.get("/exams/{exam_id}/sheets", tags=["sheets"])
def list_exam_sheets(exam_id: str, db: Session = Depends(get_db)) -> list[dict[str, Any]]:
    exam = db.get(Exam, exam_id)
    if exam is None:
        raise HTTPException(status_code=404, detail="Exam not found.")
    sheets = (
        db.query(AnswerSheet)
        .filter(AnswerSheet.exam_id == exam_id)
        .order_by(AnswerSheet.created_at.desc())
        .all()
    )
    rows: list[dict[str, Any]] = []
    for s in sheets:
        pages = db.query(Page).filter(Page.sheet_id == s.id).all()
        page_ids = [p.id for p in pages]
        line_count = db.query(Line).filter(Line.page_id.in_(page_ids)).count() if page_ids else 0
        rows.append(
            {
                "sheet_id": s.id,
                "student_ref": s.anonymized_student_ref,
                "source_filename": Path(s.source_file).name,
                "status": s.status,
                "page_count": len(pages),
                "total_lines": line_count,
                "created_at": s.created_at.isoformat() if s.created_at else None,
            }
        )
    return rows


@router.get("/sheets/{sheet_id}/pages", tags=["opencv-proof"])
def get_sheet_pages(sheet_id: str, db: Session = Depends(get_db)) -> dict[str, Any]:
    sheet = db.get(AnswerSheet, sheet_id)
    if sheet is None:
        raise HTTPException(status_code=404, detail="Answer sheet not found.")
    pages = (
        db.query(Page)
        .filter(Page.sheet_id == sheet_id)
        .order_by(Page.page_number.asc())
        .all()
    )
    page_items = []
    for p in pages:
        lines = (
            db.query(Line)
            .filter(Line.page_id == p.id)
            .order_by(Line.line_order.asc())
            .all()
        )
        page_items.append(
            {
                "page_id": p.id,
                "page_number": p.page_number,
                "quality_score": p.quality_score,
                "skew_angle_deg": p.skew_angle_deg,
                "is_poor_quality": p.is_poor_quality,
                "quality_flags": json.loads(p.quality_flags_json or "[]"),
                "line_count": len(lines),
                "raw_image_url": f"/api/v1/pages/{p.id}/image?variant=raw",
                "processed_image_url": f"/api/v1/pages/{p.id}/image?variant=processed",
                "overlay_image_url": f"/api/v1/pages/{p.id}/image?variant=overlay",
                "mask_image_url": f"/api/v1/pages/{p.id}/image?variant=mask",
                "lines": [
                    {
                        "line_id": ln.id,
                        "line_order": ln.line_order,
                        "bbox": json.loads(ln.bbox_json or "[0,0,0,0]"),
                        "ocr_status": ln.ocr_status,
                        "text": ln.text,
                        "confidence": ln.confidence,
                        "needs_review": ln.needs_review,
                        "crop_url": f"/api/v1/lines/{ln.id}/crop",
                    }
                    for ln in lines
                ],
            }
        )
    return {
        "sheet_id": sheet.id,
        "student_ref": sheet.anonymized_student_ref,
        "status": sheet.status,
        "page_count": len(page_items),
        "pages": page_items,
    }


@router.get("/pages/{page_id}/diagnostics", tags=["opencv-proof"])
def get_page_diagnostics(page_id: str, db: Session = Depends(get_db)) -> dict[str, Any]:
    page = db.get(Page, page_id)
    if page is None:
        raise HTTPException(status_code=404, detail="Page not found.")
    raw_path = Path(page.image_path)
    if not raw_path.exists():
        raise HTTPException(status_code=404, detail="Raw page image not found on disk.")
    proc_path = Path(page.processed_image_path) if page.processed_image_path else None
    metrics = compute_page_diagnostics(raw_path, proc_path)
    ruled_removed = count_ruled_line_pixels(proc_path) if (proc_path and proc_path.exists()) else 0
    line_count = db.query(Line).filter(Line.page_id == page.id).count()
    return {
        "page_id": page.id,
        "page_number": page.page_number,
        "quality_score": page.quality_score,
        "skew_angle_deg": page.skew_angle_deg,
        "is_poor_quality": page.is_poor_quality,
        "quality_flags": json.loads(page.quality_flags_json or "[]"),
        "line_count": line_count,
        "ruled_line_pixels_removed": ruled_removed,
        **metrics,
    }


@router.get("/pages/{page_id}/image", tags=["opencv-proof"])
def get_page_proof_image(
    page_id: str,
    variant: str = Query(default="overlay", pattern="^(raw|processed|overlay|mask|aligned)$"),
    db: Session = Depends(get_db),
) -> Response:
    page = db.get(Page, page_id)
    if page is None:
        raise HTTPException(status_code=404, detail="Page not found.")

    raw_path = Path(page.image_path)
    proc_path = Path(page.processed_image_path) if page.processed_image_path else raw_path

    if variant == "raw":
        if not raw_path.exists():
            raise HTTPException(status_code=404, detail="Raw page image not found.")
        return FileResponse(path=str(raw_path), media_type="image/png")

    if variant == "aligned":
        if not raw_path.exists():
            raise HTTPException(status_code=404, detail="Raw page image not found.")
        jpg_bytes = render_aligned_color_page(raw_path, float(page.skew_angle_deg or 0.0))
        return Response(content=jpg_bytes, media_type="image/jpeg")

    if not proc_path.exists():
        raise HTTPException(status_code=404, detail="Processed page image not found.")

    if variant == "processed":
        return FileResponse(path=str(proc_path), media_type="image/png")

    if variant == "overlay":
        lines = (
            db.query(Line)
            .filter(Line.page_id == page.id)
            .order_by(Line.line_order.asc())
            .all()
        )
        line_boxes = [(ln.line_order, json.loads(ln.bbox_json or "[0,0,0,0]")) for ln in lines]
        png_bytes = render_line_detection_overlay(proc_path, line_boxes)
        return Response(content=png_bytes, media_type="image/png")

    png_bytes, _ = render_ruled_line_mask_proof(proc_path)
    return Response(content=png_bytes, media_type="image/png")


@router.get("/lines/{line_id}/crop", tags=["opencv-proof"])
def get_line_crop_image(line_id: str, db: Session = Depends(get_db)) -> FileResponse:
    line = db.get(Line, line_id)
    if line is None or not line.crop_path:
        raise HTTPException(status_code=404, detail="Line crop not found.")
    crop_path = Path(line.crop_path)
    if not crop_path.exists():
        raise HTTPException(status_code=404, detail="Line crop image missing on disk.")
    return FileResponse(path=str(crop_path), media_type="image/png")


# ---------- Live Document Scanner Snapshot, SSE Stream & Start Evaluation ----------

@router.get("/sheets/{sheet_id}/scan-data", tags=["live-scan"])
def get_sheet_scan_data(sheet_id: str, db: Session = Depends(get_db)) -> dict[str, Any]:
    try:
        return build_sheet_scan_snapshot(db, sheet_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/sheets/{sheet_id}/evaluation-summary", tags=["live-scan"])
def get_sheet_evaluation_summary(sheet_id: str, db: Session = Depends(get_db)) -> dict[str, Any]:
    try:
        return build_sheet_evaluation_summary(db, sheet_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/sheets/{sheet_id}/events", tags=["live-scan"])
async def stream_sheet_scan_events(
    sheet_id: str,
    request: Request,
    start_page: int = Query(default=1, ge=1),
    db: Session = Depends(get_db),
) -> StreamingResponse:
    """Server-Sent Events stream delivering real OpenCV/OCR/grading events for a sheet."""
    try:
        snapshot = await asyncio.to_thread(build_sheet_scan_snapshot, db, sheet_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    loop = asyncio.get_running_loop()
    queue = subscribe_sheet_events(sheet_id, loop)

    async def event_generator():
        try:
            yield format_sse(
                "sheet_state",
                {
                    "sheet_id": snapshot["sheet_id"],
                    "workflow_mode": snapshot["workflow_mode"],
                    "status": snapshot["status"],
                    "page_count": snapshot["page_count"],
                    "total_lines": snapshot["total_lines"],
                    "ocr_completed_count": snapshot["ocr_completed_count"],
                    "ocr_pending_count": snapshot["ocr_pending_count"],
                    "ocr_failed_count": snapshot["ocr_failed_count"],
                    "mapped_count": snapshot["mapped_count"],
                    "evaluated_question_count": snapshot["evaluated_question_count"],
                    "paper_confirmed": snapshot["paper_confirmed"],
                    "groq_configured": snapshot["groq_configured"],
                    "ocr_job": snapshot["ocr_job"],
                },
            )

            # Replay real backend detections in document order starting at start_page
            for page in snapshot["pages"]:
                if page["page_number"] < start_page:
                    continue
                if await request.is_disconnected():
                    return

                yield format_sse(
                    "page_start",
                    {
                        "page_id": page["page_id"],
                        "page_number": page["page_number"],
                        "page_count": snapshot["page_count"],
                        "quality_score": page["quality_score"],
                        "is_poor_quality": page["is_poor_quality"],
                        "quality_flags": page["quality_flags"],
                        "line_count": page["line_count"],
                        "transform": page["transform"],
                    },
                )

                for diag in page["diagrams"]:
                    if await request.is_disconnected():
                        return
                    yield format_sse(
                        "diagram_detected",
                        {"page_id": page["page_id"], "page_number": page["page_number"], **diag},
                    )
                    await asyncio.sleep(0.06)

                for ln in page["lines"]:
                    if await request.is_disconnected():
                        return
                    yield format_sse("line_detected", ln)
                    if ln["ocr_status"] == "completed" and ln["text"].strip():
                        yield format_sse(
                            "ocr_recognized",
                            {
                                "page_id": ln["page_id"],
                                "line_id": ln["line_id"],
                                "line_order": ln["line_order"],
                                "text": ln["text"],
                                "confidence": ln["confidence"],
                                "is_equation_hint": ln["is_equation_hint"],
                            },
                        )
                    if ln["mapping_status"] == "mapped_by_marker" and ln["question_number"]:
                        yield format_sse(
                            "question_detected",
                            {
                                "page_id": ln["page_id"],
                                "line_id": ln["line_id"],
                                "question_id": ln["question_id"],
                                "question_number": ln["question_number"],
                            },
                        )
                    if ln["question_id"] and ln["question_number"]:
                        yield format_sse(
                            "question_matched",
                            {
                                "page_id": ln["page_id"],
                                "line_id": ln["line_id"],
                                "question_id": ln["question_id"],
                                "question_number": ln["question_number"],
                                "mapping_status": ln["mapping_status"],
                            },
                        )
                    if ln["needs_review"] or ln["ocr_status"] in ("failed", "missing_from_batch"):
                        yield format_sse(
                            "review_flag",
                            {
                                "page_id": ln["page_id"],
                                "line_id": ln["line_id"],
                                "reason": ln["ocr_error"]
                                or (
                                    "Awaiting OCR"
                                    if ln["ocr_status"] == "pending_kaggle_batch"
                                    else "Needs review"
                                ),
                            },
                        )
                    await asyncio.sleep(0.09)

                for ev in page["evaluations"]:
                    if await request.is_disconnected():
                        return
                    yield format_sse(
                        "evaluation_completed",
                        {"page_id": page["page_id"], "page_number": page["page_number"], **ev},
                    )
                    await asyncio.sleep(0.08)

                yield format_sse(
                    "page_complete",
                    {"page_id": page["page_id"], "page_number": page["page_number"]},
                )
                # Brief pause between pages during sequential stream
                await asyncio.sleep(0.35)

            yield format_sse(
                "scan_pass_complete",
                {
                    "sheet_id": sheet_id,
                    "workflow_mode": snapshot["workflow_mode"],
                    "ocr_job": snapshot["ocr_job"],
                },
            )

            # Keep stream alive for live events from Start Evaluation / Kaggle OCR updates
            while True:
                if await request.is_disconnected():
                    break
                try:
                    msg = await asyncio.wait_for(queue.get(), timeout=15.0)
                    yield format_sse(msg["event"], msg["data"])
                except asyncio.TimeoutError:
                    yield ": keep-alive\n\n"
        finally:
            unsubscribe_sheet_events(sheet_id, queue)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.post("/sheets/{sheet_id}/start-evaluation", tags=["live-scan"])
def start_sheet_evaluation(
    sheet_id: str,
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """Kick off real evaluation stages for a sheet without fabricating OCR or scores."""
    sheet = db.get(AnswerSheet, sheet_id)
    if sheet is None:
        raise HTTPException(status_code=404, detail="Answer sheet not found.")

    snap = build_sheet_scan_snapshot(db, sheet_id)

    # Stage 1: Check real OCR status honestly
    if snap["ocr_completed_count"] == 0:
        publish_sheet_event(
            sheet_id,
            "sheet_state",
            {
                "sheet_id": sheet_id,
                "workflow_mode": snap["workflow_mode"],
                "ocr_job": snap["ocr_job"],
                "note": "No completed OCR lines yet. OpenCV scan is ready; Kaggle TrOCR batch must complete before grading.",
            },
        )
        return {
            "sheet_id": sheet_id,
            "started": False,
            "stage": "awaiting_kaggle_ocr",
            "workflow_mode": snap["workflow_mode"],
            "ocr_job": snap["ocr_job"],
            "message": (
                "OpenCV lines are detected and aligned, but English OCR uses the Kaggle TrOCR batch. "
                "Export/run the Kaggle notebook and import ocr_results.json before live grading can run."
            ),
        }

    # Stage 2: Check confirmed question paper gate
    paper = (
        db.query(QuestionPaper)
        .filter(QuestionPaper.exam_id == sheet.exam_id, QuestionPaper.is_confirmed.is_(True))
        .order_by(QuestionPaper.created_at.desc())
        .first()
    )
    if paper is None:
        return {
            "sheet_id": sheet_id,
            "started": False,
            "stage": "awaiting_paper_confirmation",
            "workflow_mode": snap["workflow_mode"],
            "message": "OCR is completed, but grading is locked until a teacher confirms the question paper.",
        }

    # Stage 3: Map completed OCR lines to confirmed questions right now
    page_ids = [p["page_id"] for p in snap["pages"]]
    page_num_by_id = {p["page_id"]: int(p["page_number"]) for p in snap["pages"]}
    lines = db.query(Line).filter(Line.page_id.in_(page_ids)).all() if page_ids else []
    mapping = map_lines_to_questions(
        db,
        lines=lines,
        confirmed_questions=list(paper.questions),
        page_number_by_id=page_num_by_id,
    )

    for ln in lines:
        if ln.question_id:
            q = next((q for q in paper.questions if q.id == ln.question_id), None)
            if q:
                if ln.mapping_status == "mapped_by_marker":
                    publish_sheet_event(
                        sheet_id,
                        "question_detected",
                        {
                            "page_id": ln.page_id,
                            "line_id": ln.id,
                            "question_id": q.id,
                            "question_number": q.number,
                        },
                    )
                publish_sheet_event(
                    sheet_id,
                    "question_matched",
                    {
                        "page_id": ln.page_id,
                        "line_id": ln.id,
                        "question_id": q.id,
                        "question_number": q.number,
                        "mapping_status": ln.mapping_status,
                    },
                )

    settings = get_settings()
    if not settings.groq_api_key or settings.groq_api_key == "replace_with_secret":
        return {
            "sheet_id": sheet_id,
            "started": False,
            "stage": "mapping_done_groq_unconfigured",
            "mapping": mapping,
            "message": "Lines mapped to confirmed questions, but GROQ_API_KEY is not configured for live grading.",
        }

    exam = db.get(Exam, sheet.exam_id)
    subject = exam.subject if exam else ""
    mapped_question_ids = {ln.question_id for ln in lines if ln.question_id and ln.question_id in {q.id for q in paper.questions}}
    question_ids = [q.id for q in paper.questions if q.id in mapped_question_ids]
    if not question_ids:
        return {
            "sheet_id": sheet_id,
            "started": False,
            "stage": "no_mapped_questions",
            "workflow_mode": snap["workflow_mode"],
            "mapping": mapping,
            "message": "No OCR lines were mapped to confirmed questions; nothing to grade yet.",
        }
    bg_session_factory = sessionmaker(
        bind=db.get_bind(),
        autoflush=False,
        autocommit=False,
        expire_on_commit=False,
    )

    def _grade_in_background() -> None:
        with bg_session_factory() as bg_db:
            for qid in question_ids:
                publish_sheet_event(
                    sheet_id,
                    "evaluating_question",
                    {"sheet_id": sheet_id, "question_id": qid},
                )
                try:
                    ensure_dynamic_rubric_for_question(bg_db, qid)
                    grade_question_for_sheet(bg_db, sheet_id=sheet_id, question_id=qid, subject=subject)
                    fresh = build_sheet_scan_snapshot(bg_db, sheet_id)
                    for pg in fresh["pages"]:
                        for ev in pg["evaluations"]:
                            if ev["question_id"] == qid:
                                publish_sheet_event(
                                    sheet_id,
                                    "evaluation_completed",
                                    {"page_id": pg["page_id"], "page_number": pg["page_number"], **ev},
                                )
                except Exception as exc:
                    try:
                        bg_db.rollback()
                    except Exception:
                        pass
                    publish_sheet_event(
                        sheet_id,
                        "evaluation_error",
                        {"sheet_id": sheet_id, "question_id": qid, "error": str(exc)[:300]},
                    )
            try:
                bg_db.rollback()
            except Exception:
                pass
            try:
                ann_v = create_annotated_version(
                    bg_db,
                    sheet_id=sheet_id,
                    trigger="evaluation_completed",
                    user="system:annotator",
                )
                publish_sheet_event(
                    sheet_id,
                    "annotated_copy_ready",
                    serialize_annotation_version(ann_v),
                )
            except Exception as exc:
                publish_sheet_event(
                    sheet_id,
                    "annotation_error",
                    {"sheet_id": sheet_id, "error": str(exc)[:300]},
                )
            publish_sheet_event(sheet_id, "evaluation_finished", {"sheet_id": sheet_id})

    background_tasks.add_task(_grade_in_background)
    return {
        "sheet_id": sheet_id,
        "started": True,
        "stage": "grading_started",
        "mapping": mapping,
        "message": "Question mapping completed and live rubric-bounded grading started.",
    }


# ---------- Manual Kaggle OCR Batch Export / Import ----------

@router.post("/exams/{exam_id}/ocr-jobs/export", tags=["ocr-batch"], dependencies=[Depends(_verify_operator_token)])
def create_ocr_batch_job(exam_id: str, db: Session = Depends(get_db)) -> dict[str, Any]:
    sheets = db.query(AnswerSheet).filter(AnswerSheet.exam_id == exam_id).all()
    sheet_ids = [s.id for s in sheets]
    pages = db.query(Page).filter(Page.sheet_id.in_(sheet_ids)).all() if sheet_ids else []
    page_ids = [p.id for p in pages]
    lines = (
        db.query(Line)
        .filter(Line.page_id.in_(page_ids), Line.ocr_status == "pending_kaggle_batch")
        .all()
        if page_ids
        else []
    )
    if not lines:
        raise HTTPException(status_code=400, detail="No pending lines found for Kaggle OCR export.")

    job = export_kaggle_ocr_batch(db, exam_id=exam_id, lines=lines)
    return {
        "job_id": job.id,
        "status": job.status,
        "package_sha256": job.package_sha256,
        "line_count": len(lines),
        "download_url": f"/api/v1/ocr-jobs/{job.id}/package",
    }


@router.get("/ocr-jobs/{job_id}", tags=["ocr-batch"])
def get_ocr_job_status(job_id: str, db: Session = Depends(get_db)) -> dict[str, Any]:
    job = db.get(OcrJob, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="OCR job not found.")
    return {
        "job_id": job.id,
        "exam_id": job.exam_id,
        "status": job.status,
        "model_id": job.model_id,
        "model_revision": job.model_revision,
        "error_message": job.error_message,
        "created_at": job.created_at.isoformat() if job.created_at else None,
        "updated_at": job.updated_at.isoformat() if job.updated_at else None,
    }


@router.get("/ocr-jobs/{job_id}/package", tags=["ocr-batch"], dependencies=[Depends(_verify_operator_token)])
def download_ocr_batch_package(job_id: str, db: Session = Depends(get_db)) -> FileResponse:
    job = db.get(OcrJob, job_id)
    if job is None or not job.package_path or not Path(job.package_path).exists():
        raise HTTPException(status_code=404, detail="OCR batch package not found.")
    return FileResponse(
        path=job.package_path,
        filename=f"ocr_job_{job.id}.zip",
        media_type="application/zip",
    )


@router.post("/ocr-jobs/{job_id}/import", tags=["ocr-batch"], dependencies=[Depends(_verify_operator_token)])
async def import_ocr_batch_result(
    job_id: str,
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    raw_bytes = await file.read()
    try:
        summary = import_kaggle_ocr_results(db, job_id=job_id, raw_json_bytes=raw_bytes)
    except OcrBatchImportError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    job = db.get(OcrJob, job_id)
    if job is not None:
        for sheet in db.query(AnswerSheet).filter(AnswerSheet.exam_id == job.exam_id).all():
            publish_sheet_event(sheet.id, "ocr_batch_imported", {"job_id": job_id, **summary})
    return summary


@router.post("/ocr-jobs/{job_id}/trigger-kaggle", tags=["ocr-batch"], dependencies=[Depends(_verify_operator_token)])
def trigger_kaggle_batch_run(
    job_id: str,
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """Asynchronously push the OCR batch ZIP to Kaggle, run TrOCR, and auto-import results."""
    job = db.get(OcrJob, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="OCR job not found.")
    try:
        cfg = KaggleConfig.from_env()
    except KaggleRunnerError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    notebook_path = PROJECT_ROOT / "kaggle" / "trocr_batch_inference.ipynb"
    if not notebook_path.exists():
        raise HTTPException(status_code=500, detail="Kaggle notebook file not found.")

    _schedule_kaggle_run(background_tasks, db, job_id, notebook_path, cfg)
    return {
        "job_id": job_id,
        "status": "scheduled_kaggle_run",
        "dataset_ref": cfg.dataset_ref,
        "kernel_ref": cfg.kernel_ref,
    }


@router.post("/ocr-jobs/{job_id}/run-local", tags=["ocr-batch"], dependencies=[Depends(_verify_operator_token)])
def trigger_local_trocr_run(
    job_id: str,
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """Asynchronously run local GPU/CPU TrOCR on an existing OCR job and import results."""
    job = db.get(OcrJob, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="OCR job not found.")
    job.status = "local_loading_model"
    job.error_message = None
    db.commit()
    _schedule_local_trocr_run(background_tasks, db, job_id)
    return {
        "job_id": job_id,
        "status": "local_loading_model",
        "mode": "local_trocr",
        "model_id": get_settings().local_trocr_model_id,
    }


# ---------- Question Mapping & Grading ----------

@router.post("/sheets/{sheet_id}/map-questions", tags=["grading"])
def map_sheet_questions(sheet_id: str, db: Session = Depends(get_db)) -> dict[str, Any]:
    sheet = db.get(AnswerSheet, sheet_id)
    if sheet is None:
        raise HTTPException(status_code=404, detail="Answer sheet not found.")
    paper = (
        db.query(QuestionPaper)
        .filter(QuestionPaper.exam_id == sheet.exam_id, QuestionPaper.is_confirmed.is_(True))
        .order_by(QuestionPaper.created_at.desc())
        .first()
    )
    if paper is None:
        raise HTTPException(status_code=409, detail="No confirmed question paper found for this exam.")

    pages = db.query(Page).filter(Page.sheet_id == sheet.id).all()
    page_ids = [p.id for p in pages]
    page_num_by_id = {p.id: p.page_number for p in pages}
    lines = db.query(Line).filter(Line.page_id.in_(page_ids)).all() if page_ids else []
    result = map_lines_to_questions(
        db,
        lines=lines,
        confirmed_questions=list(paper.questions),
        page_number_by_id=page_num_by_id,
    )
    return {"sheet_id": sheet_id, **result}


@router.post("/sheets/{sheet_id}/questions/{question_id}/grade", tags=["grading"])
def grade_question(sheet_id: str, question_id: str, db: Session = Depends(get_db)) -> dict[str, Any]:
    sheet = db.get(AnswerSheet, sheet_id)
    if sheet is None:
        raise HTTPException(status_code=404, detail="Answer sheet not found.")
    exam = db.get(Exam, sheet.exam_id)
    subject = exam.subject if exam else ""

    try:
        validated = grade_question_for_sheet(db, sheet_id=sheet_id, question_id=question_id, subject=subject)
    except (QuestionPaperConfirmationError, ReviewLockError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except GradingProviderError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except GradingValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {
        "sheet_id": sheet_id,
        "question_id": question_id,
        "authoritative_total": validated.authoritative_total,
        "question_max_marks": validated.question_max_marks,
        "validation_status": validated.validation_status,
        "review_flags": validated.review_flags,
        "evidence_failures": validated.evidence_failures,
        "requires_teacher_review": True,
        "proposal": validated.parsed.model_dump(),
    }


# ---------- Teacher Review & Audit Log ----------

@router.patch("/marks/{mark_id}", tags=["review"])
def patch_mark(mark_id: str, payload: EditMarkRequest, db: Session = Depends(get_db)) -> dict[str, Any]:
    try:
        mark = edit_mark(db, mark_id=mark_id, new_awarded=payload.awarded, user=payload.user, comment=payload.comment)
    except ReviewLockError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    new_version = None
    try:
        ann_v = create_annotated_version(
            db,
            sheet_id=mark.sheet_id,
            trigger="teacher_edit",
            user=payload.user,
        )
        new_version = ann_v.version
        publish_sheet_event(mark.sheet_id, "annotated_copy_ready", serialize_annotation_version(ann_v))
    except AnnotationGenerationError:
        pass

    return {
        "id": mark.id,
        "awarded": mark.awarded,
        "status": mark.status,
        "is_teacher_edited": mark.is_teacher_edited,
        "annotation_version": new_version,
    }


@router.patch("/lines/{line_id}", tags=["review"])
def patch_line_text(line_id: str, payload: EditLineTextRequest, db: Session = Depends(get_db)) -> dict[str, Any]:
    try:
        line = edit_ocr_line_text(db, line_id=line_id, new_text=payload.text, user=payload.user, comment=payload.comment)
    except ReviewLockError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"id": line.id, "text": line.text, "ocr_status": line.ocr_status}


@router.post("/sheets/{sheet_id}/approve", tags=["review"])
def post_approve_sheet(sheet_id: str, payload: ApproveSheetRequest, db: Session = Depends(get_db)) -> dict[str, Any]:
    try:
        sheet = approve_sheet(db, sheet_id=sheet_id, user=payload.user, comment=payload.comment)
    except ReviewLockError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    new_version = None
    try:
        ann_v = create_annotated_version(
            db,
            sheet_id=sheet_id,
            trigger="sheet_approved",
            user=payload.user,
        )
        new_version = ann_v.version
        publish_sheet_event(sheet_id, "annotated_copy_ready", serialize_annotation_version(ann_v))
    except AnnotationGenerationError:
        pass

    return {
        "id": sheet.id,
        "status": sheet.status,
        "is_locked": sheet.is_locked,
        "approved_by": sheet.approved_by,
        "annotation_version": new_version,
    }


@router.post("/sheets/{sheet_id}/unlock", tags=["review"])
def post_unlock_sheet(sheet_id: str, payload: UnlockSheetRequest, db: Session = Depends(get_db)) -> dict[str, Any]:
    try:
        sheet = unlock_sheet_for_reapproval(db, sheet_id=sheet_id, user=payload.user, reason=payload.reason)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"id": sheet.id, "status": sheet.status, "is_locked": sheet.is_locked}


@router.get("/audit", tags=["review"])
def list_audit_entries(entity: str | None = None, entity_id: str | None = None, db: Session = Depends(get_db)) -> list[dict[str, Any]]:
    query = db.query(AuditEntry)
    if entity:
        query = query.filter(AuditEntry.entity == entity)
    if entity_id:
        query = query.filter(AuditEntry.entity_id == entity_id)
    entries = query.order_by(AuditEntry.timestamp.desc()).all()
    return [
        {
            "id": a.id,
            "entity": a.entity,
            "entity_id": a.entity_id,
            "action": a.action,
            "user": a.user,
            "timestamp": a.timestamp.isoformat() if a.timestamp else None,
            "old_value": json.loads(a.old_value_json) if a.old_value_json else None,
            "new_value": json.loads(a.new_value_json) if a.new_value_json else None,
            "comment": a.comment,
        }
        for a in entries
    ]


# ---------- Digital Answer-Sheet Annotations, Versioning & Audit ----------

@router.post("/sheets/{sheet_id}/annotations/generate", tags=["annotations"])
def generate_sheet_annotations(
    sheet_id: str,
    user: str = Query(default="teacher"),
    style_mode: str = Query(default="combined", pattern="^(combined|cbse_red_ink|stepwise_boxes)$"),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    try:
        ann_v = create_annotated_version(
            db,
            sheet_id=sheet_id,
            trigger="manual_regenerate",
            user=user,
            style_mode=style_mode,
        )
    except AnnotationGenerationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    data = serialize_annotation_version(ann_v)
    publish_sheet_event(sheet_id, "annotated_copy_ready", data)
    return data


@router.get("/sheets/{sheet_id}/annotations/latest", tags=["annotations"])
def get_latest_sheet_annotations(sheet_id: str, db: Session = Depends(get_db)) -> dict[str, Any] | None:
    ann_v = get_annotation_version(db, sheet_id=sheet_id)
    if ann_v is None:
        return None
    return serialize_annotation_version(ann_v)


@router.get("/sheets/{sheet_id}/annotations/versions", tags=["annotations"])
def get_sheet_annotation_versions(sheet_id: str, db: Session = Depends(get_db)) -> list[dict[str, Any]]:
    return [serialize_annotation_version(v) for v in list_annotation_versions(db, sheet_id)]


@router.get("/sheets/{sheet_id}/annotations/audit", tags=["annotations"])
def get_sheet_marking_audit(sheet_id: str, db: Session = Depends(get_db)) -> dict[str, Any]:
    try:
        return build_marking_audit_history(db, sheet_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/sheets/{sheet_id}/annotations/pages/{page_id}/image", tags=["annotations"])
def get_annotated_page_image(
    sheet_id: str,
    page_id: str,
    version: int | None = Query(default=None, ge=1),
    db: Session = Depends(get_db),
) -> FileResponse:
    ann_v = get_annotation_version(db, sheet_id=sheet_id, version=version)
    if ann_v is None:
        raise HTTPException(status_code=404, detail="No annotated copy found for this sheet.")
    page_map = json.loads(ann_v.page_images_json or "{}")
    img_path = page_map.get(page_id)
    if not img_path or not Path(img_path).exists():
        raise HTTPException(status_code=404, detail="Annotated page image not found.")
    return FileResponse(path=img_path, media_type="image/png")


@router.get("/sheets/{sheet_id}/annotations/pdf", tags=["annotations"])
def download_annotated_pdf(
    sheet_id: str,
    version: int | None = Query(default=None, ge=1),
    db: Session = Depends(get_db),
) -> FileResponse:
    ann_v = get_annotation_version(db, sheet_id=sheet_id, version=version)
    if ann_v is None or not ann_v.pdf_path or not Path(ann_v.pdf_path).exists():
        raise HTTPException(status_code=404, detail="Annotated PDF not found for this sheet.")
    return FileResponse(
        path=ann_v.pdf_path,
        filename=f"evalai_marked_{sheet_id}_v{ann_v.version:03d}.pdf",
        media_type="application/pdf",
    )


# ---------- Export ----------

@router.get("/exams/{exam_id}/export/excel", tags=["export"])
def download_excel_export(exam_id: str, db: Session = Depends(get_db)) -> Response:
    data = export_exam_excel(db, exam_id=exam_id)
    return Response(
        content=data,
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={"Content-Disposition": f'attachment; filename="evalai_{exam_id}_marks.xlsx"'},
    )


@router.get("/exams/{exam_id}/export/csv", tags=["export"])
def download_csv_export(exam_id: str, db: Session = Depends(get_db)) -> Response:
    data = export_exam_csv(db, exam_id=exam_id)
    return Response(
        content=data,
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="evalai_{exam_id}_marks.csv"'},
    )


# ---------- Deterministic Verification & QA Anomalies (adapted from Parikshak) ----------

class VerifyMathRequest(BaseModel):
    equation: str | None = Field(default=None, max_length=256)
    student_solution: str | None = Field(default=None, max_length=256)
    variable: str = Field(default="x", pattern="^[a-zA-Z]$")
    steps_text: str | None = Field(default=None, max_length=20000)
    formula_name: str | None = Field(default=None, max_length=64)
    variables: dict[str, float] | None = None
    student_result: float | None = None
    tolerance: float = Field(default=0.01, ge=0.0, le=10.0)


class VerifyUnitRequest(BaseModel):
    student_text: str = Field(max_length=5000)
    expected_quantity: str = Field(max_length=64)
    unit_required: bool = True


class VerifyRelevanceRequest(BaseModel):
    student_text: str = Field(max_length=50000)
    expected_subject: str = Field(max_length=120)
    questions: list[str] = Field(default_factory=list, max_length=100)
    ocr_confidence: float | None = Field(default=None, ge=0.0, le=1.0)


class VerifyConceptGraphRequest(BaseModel):
    question_id: str = Field(default="Q1", max_length=64)
    reference_answer: str = Field(max_length=20000)
    student_text: str = Field(max_length=50000)


class VerifyLanguageRequest(BaseModel):
    student_text: str = Field(max_length=50000)


@router.post("/verify/math", tags=["verification"])
def verify_math(payload: VerifyMathRequest) -> dict[str, Any]:
    """Deterministically verify algebraic equations, arithmetic steps, or physics formulas with SymPy."""
    if payload.equation and payload.student_solution is not None:
        return SymPyVerificationEngine.verify_algebraic_solution(
            equation_str=payload.equation,
            student_solution_str=payload.student_solution,
            variable_name=payload.variable,
        )
    if payload.formula_name and payload.variables is not None and payload.student_result is not None:
        return SymPyVerificationEngine.verify_physics_formula_substitution(
            formula_name=payload.formula_name,
            variables_dict=payload.variables,
            student_result=payload.student_result,
            tolerance=payload.tolerance,
        )
    if payload.steps_text is not None:
        return SymPyVerificationEngine.verify_arithmetic_steps(
            text=payload.steps_text,
            tolerance=payload.tolerance,
        )
    raise HTTPException(
        status_code=400,
        detail="Provide either (equation + student_solution), (formula_name + variables + student_result), or steps_text.",
    )


@router.post("/verify/unit", tags=["verification"])
def verify_unit(payload: VerifyUnitRequest) -> dict[str, Any]:
    """Check physical SI unit presence and dimensional compatibility."""
    return UnitVerificationEngine.verify_unit(
        student_text=payload.student_text,
        expected_quantity=payload.expected_quantity,
        unit_required=payload.unit_required,
    )


@router.post("/verify/relevance", tags=["verification"])
def verify_relevance(payload: VerifyRelevanceRequest) -> dict[str, Any]:
    """Deterministically guard against wrong-subject or irrelevant answer-sheet uploads."""
    return DocumentRelevanceGuard.validate(
        student_text=payload.student_text,
        expected_subject=payload.expected_subject,
        questions=payload.questions,
        ocr_confidence=payload.ocr_confidence,
    )


@router.post("/verify/concept-graph", tags=["verification"])
def verify_concept_graph(payload: VerifyConceptGraphRequest) -> dict[str, Any]:
    """Build a concept graph from a reference answer and report advisory student coverage."""
    profile = ConceptGraphExtractor.build_profile(
        question_id=payload.question_id,
        model_solution_text=payload.reference_answer,
    )
    coverage = ConceptGraphExtractor.evaluate_coverage(
        student_text=payload.student_text,
        profile=profile,
    )
    return {"profile": profile, "coverage": coverage}


@router.post("/verify/language", tags=["verification"])
def verify_language(payload: VerifyLanguageRequest) -> dict[str, Any]:
    """Return advisory spelling, grammar, and capitalization checks for teachers."""
    return LanguageCheckEngine.analyze_text(payload.student_text)


@router.get("/sheets/{sheet_id}/anomalies", tags=["anomalies"])
def get_sheet_anomalies(sheet_id: str, db: Session = Depends(get_db)) -> dict[str, Any]:
    """Detect unchecked mapped questions and deduction-invariant anomalies on a sheet."""
    try:
        return scan_sheet_anomalies(db, sheet_id=sheet_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/exams/{exam_id}/anomalies", tags=["anomalies"])
def get_exam_anomalies(
    exam_id: str,
    benchmark_mean: float = Query(default=74.0),
    benchmark_std: float = Query(default=8.5, gt=0),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """Aggregate QA anomalies and examiner scoring drift alerts across an exam."""
    if db.get(Exam, exam_id) is None:
        raise HTTPException(status_code=404, detail=f"Exam '{exam_id}' not found.")
    return scan_exam_anomalies(
        db,
        exam_id=exam_id,
        benchmark_mean=benchmark_mean,
        benchmark_std=benchmark_std,
    )
