"""Immutable version manager for digitally marked answer sheets.

Never modifies or overwrites the original uploaded answer sheet.
Every regeneration (after evaluation, teacher edit, or approval) writes a brand-new
version directory and AnnotationVersion database record.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.db.models import (
    AnnotationVersion,
    AnswerSheet,
    AuditEntry,
    Criterion,
    Line,
    Mark,
    ModelRun,
    Page,
    Question,
    QuestionPaper,
)
from app.services.annotation.pdf_generator import generate_annotated_pdf
from app.services.annotation.placement import (
    PlacedAnnotation,
    compute_group_subtotals,
    compute_page_placements,
)
from app.services.annotation.renderer import render_annotated_page
from app.services.preprocessing_service import compute_crop_transform


class AnnotationGenerationError(ValueError):
    """Raised when an annotated copy cannot be built yet (e.g. no validated marks)."""


def _next_version_number(db: Session, sheet_id: str) -> int:
    latest = (
        db.query(AnnotationVersion)
        .filter(AnnotationVersion.sheet_id == sheet_id)
        .order_by(AnnotationVersion.version.desc())
        .first()
    )
    return 1 if latest is None else latest.version + 1


import math


def validate_sheet_marks_for_annotation(
    db: Session,
    sheet_id: str,
) -> tuple[AnswerSheet, QuestionPaper | None, list[Mark], float, float]:
    """Deterministically validate all prerequisite marks before rendering an annotated copy.

    Checks:
    - Sheet exists
    - Validated marks exist (explains which upstream step is incomplete if not)
    - No duplicate mark rows per (question_id, criterion_id)
    - Every question_id exists in the database and belongs to the exam's paper
    - Every awarded mark is numeric, finite, and within [0, configured_max]
    - Authoritative total equals exact sum of validated question-wise marks
    """
    sheet = db.get(AnswerSheet, sheet_id)
    if sheet is None:
        raise AnnotationGenerationError(f"Answer sheet '{sheet_id}' not found.")

    confirmed_paper = (
        db.query(QuestionPaper)
        .filter(QuestionPaper.exam_id == sheet.exam_id, QuestionPaper.is_confirmed.is_(True))
        .order_by(QuestionPaper.created_at.desc())
        .first()
    )
    paper = confirmed_paper or (
        db.query(QuestionPaper)
        .filter(QuestionPaper.exam_id == sheet.exam_id)
        .order_by(QuestionPaper.created_at.desc())
        .first()
    )

    marks = db.query(Mark).filter(Mark.sheet_id == sheet_id).all()
    if not marks:
        if confirmed_paper is None:
            raise AnnotationGenerationError(
                "Question paper is not confirmed yet. Review and confirm the question paper in Upload & OCR first."
            )
        page_ids = [p.id for p in db.query(Page).filter(Page.sheet_id == sheet_id).all()]
        completed_ocr = (
            db.query(Line)
            .filter(Line.page_id.in_(page_ids), Line.ocr_status == "completed")
            .count()
            if page_ids
            else 0
        )
        if completed_ocr == 0:
            raise AnnotationGenerationError(
                "Kaggle OCR results have not been imported for this sheet yet. Run the Kaggle TrOCR batch and import ocr_results.json before evaluating."
            )
        raise AnnotationGenerationError(
            "No validated AI marks exist for this sheet yet. Click Start Evaluation to grade the OCR answers first."
        )

    questions = list(paper.questions) if paper else []
    q_by_id = {q.id: q for q in questions}
    seen_pairs: set[tuple[str, str]] = set()
    sum_awarded = 0.0

    for m in marks:
        pair = (m.question_id, m.criterion_id)
        if pair in seen_pairs:
            raise AnnotationGenerationError(
                f"Duplicate mark detected for question '{m.question_id}', criterion '{m.criterion_id}'."
            )
        seen_pairs.add(pair)
        if q_by_id and m.question_id not in q_by_id:
            raise AnnotationGenerationError(
                f"Mark '{m.id}' references question '{m.question_id}', which is not in the active question paper."
            )
        val = float(m.awarded)
        mx = float(m.configured_max)
        if math.isnan(val) or math.isinf(val) or math.isnan(mx) or math.isinf(mx):
            raise AnnotationGenerationError(f"Mark '{m.id}' has a non-numeric or infinite score.")
        if val < -1e-6 or val > mx + 1e-6:
            raise AnnotationGenerationError(
                f"Mark '{m.id}' ({val}) is outside valid bounds [0, {mx}]."
            )
        if m.status == "stale_regrade_required":
            raise AnnotationGenerationError(
                f"Mark '{m.id}' is stale after an OCR text edit. Re-run evaluation before generating the marked copy."
            )
        sum_awarded += val

    total_awarded = round(sum_awarded, 4)
    total_max_marks = round(
        sum(float(q.max_marks) for q in questions)
        if questions
        else sum(float(m.configured_max) for m in marks),
        4,
    )
    if total_awarded > total_max_marks + 1e-6:
        raise AnnotationGenerationError(
            f"Validated total ({total_awarded}) exceeds maximum possible marks ({total_max_marks})."
        )
    return sheet, paper, marks, total_awarded, total_max_marks


def create_annotated_version(
    db: Session,
    sheet_id: str,
    trigger: str = "manual_regenerate",
    user: str = "system",
    style_mode: str = "combined",
) -> AnnotationVersion:
    """Build and persist a new immutable annotated answer-sheet copy & PDF."""
    sheet, paper, marks, total_awarded, total_max_marks = validate_sheet_marks_for_annotation(db, sheet_id)
    questions = list(paper.questions) if paper else []
    q_by_id = {q.id: q for q in questions}

    # Latest model run metadata for traceability
    latest_run = (
        db.query(ModelRun)
        .filter(ModelRun.capability == "rubric_grading", ModelRun.status == "completed")
        .order_by(ModelRun.created_at.desc())
        .first()
    )

    # Latest teacher edit comment per mark
    mark_comments: dict[str, str] = {}
    mark_ids = [m.id for m in marks]
    if mark_ids:
        edits = (
            db.query(AuditEntry)
            .filter(AuditEntry.entity == "mark", AuditEntry.entity_id.in_(mark_ids))
            .order_by(AuditEntry.timestamp.desc())
            .all()
        )
        for ed in edits:
            if ed.entity_id not in mark_comments and ed.comment:
                mark_comments[ed.entity_id] = ed.comment

    marks_by_q: dict[str, list[Mark]] = {}
    for m in marks:
        marks_by_q.setdefault(m.question_id, []).append(m)

    crit_ids = {m.criterion_id for m in marks}
    criteria_by_id = (
        {c.id: c for c in db.query(Criterion).filter(Criterion.id.in_(crit_ids)).all()}
        if crit_ids
        else {}
    )

    # Independently compute authoritative total from validated marks
    total_awarded = round(sum(float(m.awarded) for m in marks), 4)
    total_max_marks = round(
        sum(float(q.max_marks) for q in questions)
        if questions
        else sum(float(m.configured_max) for m in marks),
        4,
    )

    pages = (
        db.query(Page)
        .filter(Page.sheet_id == sheet_id)
        .order_by(Page.page_number.asc())
        .all()
    )
    if not pages:
        raise AnnotationGenerationError("Answer sheet has zero pages.")

    version_num = _next_version_number(db, sheet_id)
    settings = get_settings()
    version_dir = settings.storage_dir / "annotations" / sheet_id / f"v{version_num:03d}"
    pages_out_dir = version_dir / "pages"
    pages_out_dir.mkdir(parents=True, exist_ok=True)

    all_placed: list[PlacedAnnotation] = []
    placed_by_page: dict[str, list[PlacedAnnotation]] = {}
    page_transforms: dict[str, dict[str, Any]] = {}
    placed_question_ids: set[str] = set()

    # Pre-scan which pages each mapped question appears on so multi-page answers
    # receive their final awarded score badge ONLY on their ending page.
    lines_by_page: dict[str, list[Line]] = {}
    pages_by_q: dict[str, list[int]] = {}
    for p in pages:
        p_lines = db.query(Line).filter(Line.page_id == p.id).order_by(Line.line_order.asc()).all()
        lines_by_page[p.id] = p_lines
        seen_on_page: set[str] = set()
        for ln in p_lines:
            if ln.question_id and ln.question_id in marks_by_q and ln.question_id not in seen_on_page:
                seen_on_page.add(ln.question_id)
                pages_by_q.setdefault(ln.question_id, []).append(p.page_number)
    last_page_by_q = {qid: max(pnums) for qid, pnums in pages_by_q.items()}

    for p in pages:
        raw_path = Path(p.image_path)
        if not raw_path.exists():
            raise AnnotationGenerationError(f"Original page image missing: {raw_path}")
        tx = compute_crop_transform(raw_path, float(p.skew_angle_deg or 0.0))
        page_transforms[p.id] = tx

        lines = lines_by_page[p.id]
        q_lines: dict[str, list[Line]] = {}
        for ln in lines:
            if ln.question_id and ln.question_id in marks_by_q:
                # For multi-page answers, place final awarded mark on the ending page
                if last_page_by_q.get(ln.question_id, p.page_number) == p.page_number:
                    q_lines.setdefault(ln.question_id, []).append(ln)

        entries: list[dict[str, Any]] = []
        for qid, lns in q_lines.items():
            q = q_by_id.get(qid)
            q_marks = marks_by_q[qid]
            bboxes = [json.loads(ln.bbox_json or "[0,0,0,0]") for ln in lns]
            x0 = min(b[0] for b in bboxes)
            y0 = min(b[1] for b in bboxes)
            x1 = max(b[2] for b in bboxes)
            y1 = max(b[3] for b in bboxes)
            awarded = round(sum(float(m.awarded) for m in q_marks), 4)
            ai_prop = round(
                sum(float(m.proposed_awarded if m.proposed_awarded is not None else m.awarded) for m in q_marks),
                4,
            )
            q_max = round(float(q.max_marks) if q else sum(float(m.configured_max) for m in q_marks), 4)
            flags: list[str] = []
            for m in q_marks:
                flags.extend(json.loads(m.review_flags_json or "[]"))
            comments = [mark_comments[m.id] for m in q_marks if m.id in mark_comments]
            latest_upd = max((m.updated_at for m in q_marks if m.updated_at), default=None)
            line_bbox_by_id = {ln.id: json.loads(ln.bbox_json or "[0,0,0,0]") for ln in lns}
            step_entries: list[dict[str, Any]] = []
            for m in q_marks:
                ev_list = json.loads(m.evidence_json or "[]")
                ev_line_ids = [
                    lid
                    for ev in ev_list
                    for lid in (ev.get("line_ids") or [])
                    if lid in line_bbox_by_id
                ]
                if ev_line_ids:
                    s_boxes = [line_bbox_by_id[lid] for lid in ev_line_ids]
                    s_bbox = [
                        min(b[0] for b in s_boxes),
                        min(b[1] for b in s_boxes),
                        max(b[2] for b in s_boxes),
                        max(b[3] for b in s_boxes),
                    ]
                else:
                    s_bbox = [x0, y0, x1, y1]
                step_entries.append(
                    {
                        "mark_id": m.id,
                        "criterion_id": m.criterion_id,
                        "criterion_name": criteria_by_id[m.criterion_id].name
                        if m.criterion_id in criteria_by_id
                        else m.criterion_id,
                        "awarded": float(m.awarded),
                        "max_marks": float(m.configured_max),
                        "bbox": s_bbox,
                        "line_ids": ev_line_ids or [ln.id for ln in lns],
                        "is_teacher_edited": bool(m.is_teacher_edited),
                    }
                )
            entries.append(
                {
                    "question_id": qid,
                    "question_number": q.number if q else qid,
                    "bbox": [x0, y0, x1, y1],
                    "awarded": awarded,
                    "ai_proposed_awarded": ai_prop,
                    "max_marks": q_max,
                    "is_teacher_edited": any(m.is_teacher_edited for m in q_marks),
                    "needs_review": bool(flags) or any(m.validation_status != "valid" for m in q_marks),
                    "validation_status": q_marks[0].validation_status,
                    "model_id": latest_run.model_id if latest_run else None,
                    "model_revision": latest_run.revision if latest_run else None,
                    "evaluation_timestamp": latest_upd.isoformat() if latest_upd else None,
                    "teacher_comment": "; ".join(comments) if comments else None,
                    "approved_by": sheet.approved_by if sheet.is_locked else None,
                    "approved_at": sheet.approved_at.isoformat() if (sheet.is_locked and sheet.approved_at) else None,
                    "line_ids": [ln.id for ln in lns],
                    "steps": step_entries,
                }
            )
            placed_question_ids.add(qid)

        placed = compute_page_placements(
            page_id=p.id,
            page_number=p.page_number,
            raw_width=tx["raw_width"],
            raw_height=tx["raw_height"],
            offset_x=tx["offset_x"],
            offset_y=tx["offset_y"],
            question_entries=entries,
        )
        placed_by_page[p.id] = placed
        all_placed.extend(placed)

    group_subtotals = compute_group_subtotals(all_placed)
    approval_status = (
        f"Approved by {sheet.approved_by}"
        if sheet.is_locked and sheet.approved_by
        else "AI Proposed (Pending Approval)"
    )

    import shutil

    page_image_map: dict[str, str] = {}
    ordered_paths: list[Path] = []
    for p in pages:
        # Preserve an explicit immutable copy of the source page alongside the marked page
        orig_copy = pages_out_dir / f"original_page_{p.page_number:02d}.png"
        if not orig_copy.exists():
            try:
                shutil.copy2(str(p.image_path), str(orig_copy))
            except OSError as exc:
                raise AnnotationGenerationError(
                    f"Could not copy original page image {p.image_path}: {exc}"
                ) from exc

        out_png = pages_out_dir / f"evaluated_page_{p.page_number:02d}.png"
        try:
            render_annotated_page(
                raw_image_path=Path(p.image_path),
                output_path=out_png,
                annotations=placed_by_page.get(p.id, []),
                skew_angle_deg=float(p.skew_angle_deg or 0.0),
                page_number=p.page_number,
                total_pages=len(pages),
                is_summary_page=(p.page_number == 1),
                total_awarded=total_awarded,
                total_max_marks=total_max_marks,
                group_subtotals=group_subtotals,
                approval_status=approval_status,
                student_ref=sheet.anonymized_student_ref,
                style_mode=style_mode,
            )
        except AnnotationGenerationError:
            raise
        except Exception as exc:
            raise AnnotationGenerationError(
                f"Failed to render annotated page {p.page_number}: {exc}"
            ) from exc
        page_image_map[p.id] = str(out_png)
        ordered_paths.append(out_png)

    try:
        pdf_path, pdf_sha256 = generate_annotated_pdf(
            ordered_paths,
            version_dir / "final_annotated_answer_sheet.pdf",
        )
    except AnnotationGenerationError:
        raise
    except Exception as exc:
        raise AnnotationGenerationError(f"Failed to generate annotated PDF: {exc}") from exc

    ann_version = AnnotationVersion(
        sheet_id=sheet_id,
        version=version_num,
        trigger=trigger,
        created_by=user,
        total_awarded=total_awarded,
        total_max_marks=total_max_marks,
        pdf_path=str(pdf_path),
        pdf_sha256=pdf_sha256,
        page_images_json=json.dumps(page_image_map),
        annotations_json=json.dumps([a.to_dict() for a in all_placed]),
    )
    db.add(ann_version)
    db.add(
        AuditEntry(
            entity="annotation_version",
            entity_id=sheet_id,
            action="annotated_copy_generated",
            user=user,
            new_value_json=json.dumps(
                {
                    "version": version_num,
                    "trigger": trigger,
                    "total_awarded": total_awarded,
                    "total_max_marks": total_max_marks,
                    "annotation_count": len(all_placed),
                    "pdf_sha256": pdf_sha256,
                }
            ),
        )
    )
    db.commit()
    db.refresh(ann_version)
    return ann_version


def get_annotation_version(
    db: Session,
    sheet_id: str,
    version: int | None = None,
) -> AnnotationVersion | None:
    query = db.query(AnnotationVersion).filter(AnnotationVersion.sheet_id == sheet_id)
    if version is not None:
        return query.filter(AnnotationVersion.version == version).first()
    return query.order_by(AnnotationVersion.version.desc()).first()


def list_annotation_versions(db: Session, sheet_id: str) -> list[AnnotationVersion]:
    return (
        db.query(AnnotationVersion)
        .filter(AnnotationVersion.sheet_id == sheet_id)
        .order_by(AnnotationVersion.version.desc())
        .all()
    )


def serialize_annotation_version(v: AnnotationVersion) -> dict[str, Any]:
    page_map = json.loads(v.page_images_json or "{}")
    anns = json.loads(v.annotations_json or "[]")
    return {
        "id": v.id,
        "sheet_id": v.sheet_id,
        "version": v.version,
        "trigger": v.trigger,
        "created_by": v.created_by,
        "total_awarded": v.total_awarded,
        "total_max_marks": v.total_max_marks,
        "pdf_sha256": v.pdf_sha256,
        "pdf_download_url": f"/api/v1/sheets/{v.sheet_id}/annotations/pdf?version={v.version}",
        "page_image_urls": {
            pid: f"/api/v1/sheets/{v.sheet_id}/annotations/pages/{pid}/image?version={v.version}"
            for pid in page_map.keys()
        },
        "annotations": anns,
        "created_at": v.created_at.isoformat() if v.created_at else None,
    }
