"""Real-time SSE event bus and honest sheet scan snapshot builder.

All events emitted here come directly from database state, OpenCV geometry,
real Kaggle OCR job statuses, and real Groq grading outputs — never fabricated.
"""
from __future__ import annotations

import asyncio
import json
import re
import threading
from pathlib import Path
from typing import Any

from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.db.models import (
    AnswerSheet,
    Criterion,
    Line,
    Mark,
    OcrJob,
    Page,
    Question,
    QuestionPaper,
    Rubric,
)
from app.services.ocr_service import detect_diagram_regions
from app.services.preprocessing_service import compute_crop_transform


_EQUATION_RE = re.compile(r"(?:[=≠≤≥∑∫√±×÷]|(?:\d\s*[\+\-\*/\^]\s*\d))")

_lock = threading.Lock()
_subscribers: dict[str, list[tuple[asyncio.AbstractEventLoop, asyncio.Queue[dict[str, Any]]]]] = {}


def format_sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


def _put_nowait_drop_oldest(queue: asyncio.Queue[dict[str, Any]], payload: dict[str, Any]) -> None:
    try:
        queue.put_nowait(payload)
    except asyncio.QueueFull:
        try:
            queue.get_nowait()
        except asyncio.QueueEmpty:
            pass
        try:
            queue.put_nowait(payload)
        except asyncio.QueueFull:
            pass


def publish_sheet_event(sheet_id: str, event: str, data: dict[str, Any]) -> None:
    """Publish a live processing event to all active SSE listeners for a sheet."""
    payload = {"event": event, "data": data}
    with _lock:
        targets = list(_subscribers.get(sheet_id, []))
    for loop, queue in targets:
        try:
            loop.call_soon_threadsafe(_put_nowait_drop_oldest, queue, payload)
        except RuntimeError:
            pass


def subscribe_sheet_events(
    sheet_id: str,
    loop: asyncio.AbstractEventLoop,
) -> asyncio.Queue[dict[str, Any]]:
    queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=500)
    with _lock:
        _subscribers.setdefault(sheet_id, []).append((loop, queue))
    return queue


def unsubscribe_sheet_events(sheet_id: str, queue: asyncio.Queue[dict[str, Any]]) -> None:
    with _lock:
        entries = _subscribers.get(sheet_id)
        if not entries:
            return
        _subscribers[sheet_id] = [(lp, q) for lp, q in entries if q is not queue]
        if not _subscribers[sheet_id]:
            _subscribers.pop(sheet_id, None)


def _is_equation_hint(text: str) -> bool:
    return bool(text and _EQUATION_RE.search(text))


def _group_paragraphs(lines: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Group consecutive lines into visual paragraph blocks based on real vertical gaps."""
    if not lines:
        return []
    ordered = sorted(lines, key=lambda ln: (ln["bbox"][1], ln["line_order"]))
    heights = [max(1, ln["bbox"][3] - ln["bbox"][1]) for ln in ordered]
    median_h = sorted(heights)[len(heights) // 2]
    gap_limit = max(24, int(median_h * 0.7))

    paragraphs: list[dict[str, Any]] = []
    cur: list[dict[str, Any]] = [ordered[0]]
    for ln in ordered[1:]:
        prev = cur[-1]
        gap = ln["bbox"][1] - prev["bbox"][3]
        same_q = ln.get("question_id") == prev.get("question_id")
        if gap <= gap_limit and same_q:
            cur.append(ln)
        else:
            paragraphs.append(_make_paragraph(len(paragraphs) + 1, cur))
            cur = [ln]
    paragraphs.append(_make_paragraph(len(paragraphs) + 1, cur))
    return paragraphs


def _make_paragraph(index: int, lines: list[dict[str, Any]]) -> dict[str, Any]:
    x0 = min(ln["bbox"][0] for ln in lines)
    y0 = min(ln["bbox"][1] for ln in lines)
    x1 = max(ln["bbox"][2] for ln in lines)
    y1 = max(ln["bbox"][3] for ln in lines)
    q_ids = [ln["question_id"] for ln in lines if ln.get("question_id")]
    q_nums = [ln["question_number"] for ln in lines if ln.get("question_number")]
    return {
        "id": f"para_{index:02d}",
        "bbox": [x0, y0, x1, y1],
        "line_ids": [ln["line_id"] for ln in lines],
        "question_id": q_ids[0] if q_ids else None,
        "question_number": q_nums[0] if q_nums else None,
    }


def _find_ocr_job_for_sheet(db: Session, exam_id: str, sheet_line_ids: set[str]) -> OcrJob | None:
    """Return the best matching OcrJob for this sheet (exact single-sheet match preferred)."""
    jobs = (
        db.query(OcrJob)
        .filter(OcrJob.exam_id == exam_id)
        .order_by(OcrJob.created_at.desc())
        .all()
    )
    if sheet_line_ids:
        partial_match: OcrJob | None = None
        for job in jobs:
            try:
                expected = set(json.loads(job.expected_line_ids_json or "[]"))
            except Exception:
                expected = set()
            if not expected:
                continue
            if expected == sheet_line_ids:
                return job
            if partial_match is None and (expected & sheet_line_ids):
                partial_match = job
        return partial_match
    return None


def _compute_pipeline_status(
    *,
    latest_paper: QuestionPaper | None,
    confirmed_paper: QuestionPaper | None,
    confirmed_q_count: int,
    latest_job: OcrJob | None,
    total_lines: int,
    ocr_completed_count: int,
    ocr_pending_count: int,
    ocr_failed_count: int,
    evaluated_q_count: int,
    any_review_flags: bool,
    has_validation_errors: bool,
    groq_configured: bool,
) -> dict[str, dict[str, str]]:
    """Derive exact persisted backend pipeline status for the 3-stage UI checklist."""
    # Stage 1: Question Paper
    if confirmed_paper is not None and confirmed_q_count > 0:
        qp_state = "Confirmed"
        qp_msg = f"Confirmed by {confirmed_paper.confirmed_by or 'teacher'} ({confirmed_q_count} questions)."
    elif latest_paper is not None:
        meta_status = ""
        try:
            from app.services.question_paper_extraction import load_paper_extraction_metadata

            meta = load_paper_extraction_metadata(latest_paper.source_file) or {}
            meta_status = str(meta.get("extraction_status") or "")
        except Exception:
            meta_status = ""
        if meta_status == "extraction_error":
            qp_state = "Failed"
            qp_msg = "Question extraction failed. Re-run extraction or edit questions manually in Upload & OCR."
        else:
            q_cnt = len(latest_paper.questions)
            qp_state = "Pending"
            qp_msg = (
                f"Extracted {q_cnt} question(s); review and click Confirm Question Paper."
                if q_cnt > 0
                else "Question paper uploaded; extract or add questions and confirm."
            )
    else:
        qp_state = "Pending"
        qp_msg = "Upload a question paper under Upload & OCR and confirm it."

    # Stage 2: Kaggle / Local TrOCR
    active_job_states = {
        "queued",
        "uploading",
        "running",
        "scheduled_kaggle_run",
        "local_loading_model",
        "local_running",
        "polling",
        "processing_result",
    }
    if total_lines > 0 and ocr_completed_count == total_lines:
        ocr_state = "Completed"
        ocr_msg = f"All {ocr_completed_count}/{total_lines} lines recognized."
    elif ocr_completed_count > 0 and ocr_failed_count > 0:
        ocr_state = "Completed with Errors"
        ocr_msg = f"{ocr_completed_count}/{total_lines} lines done; {ocr_failed_count} failed or missing."
    elif ocr_completed_count > 0:
        ocr_state = "Processing"
        ocr_msg = f"{ocr_completed_count}/{total_lines} lines recognized; {ocr_pending_count} remaining."
    elif latest_job and latest_job.status == "failed":
        ocr_state = "Failed"
        is_local_job = (latest_job.status or "").startswith("local_")
        err = (latest_job.error_message or ("Local TrOCR job failed." if is_local_job else "Kaggle OCR job failed."))[:140]
        ocr_msg = f"Job {latest_job.id} failed: {err}"
    elif latest_job and latest_job.status in active_job_states:
        ocr_state = "Processing"
        is_local_job = (latest_job.status or "").startswith("local_")
        runner_label = "Local TrOCR" if is_local_job else "Kaggle TrOCR"
        ocr_msg = f"{runner_label} job {latest_job.id} ({latest_job.status})."
    elif ocr_failed_count > 0 and ocr_completed_count == 0:
        ocr_state = "Failed"
        ocr_msg = f"{ocr_failed_count}/{total_lines} lines failed OCR."
    else:
        ocr_state = "Pending"
        job_ref = f" ({latest_job.id}: {latest_job.status})" if latest_job else ""
        cfg = get_settings()
        if cfg.local_trocr_enabled:
            ocr_msg = f"Local TrOCR GPU runner is enabled — ready to transcribe{job_ref}."
        elif cfg.kaggle_auto_trigger:
            ocr_msg = f"Kaggle auto-trigger is enabled — queued for TrOCR GPU run{job_ref}."
        else:
            ocr_msg = f"Waiting for manual Kaggle TrOCR batch run & ocr_results.json import{job_ref}."

    # Stage 3: AI Marks
    if has_validation_errors:
        ai_state = "Failed"
        ai_msg = "One or more marks failed deterministic backend validation."
    elif evaluated_q_count > 0 and any_review_flags:
        ai_state = "Needs Review"
        ai_msg = f"{evaluated_q_count} question(s) graded; review flagged items before approval."
    elif evaluated_q_count > 0:
        ai_state = "Completed"
        ai_msg = f"{evaluated_q_count} question(s) evaluated with validated marks."
    elif qp_state != "Confirmed":
        ai_state = "Waiting"
        ai_msg = "Confirm the question paper first."
    elif ocr_state not in ("Completed", "Completed with Errors"):
        ai_state = "Waiting"
        if latest_job and (latest_job.status or "").startswith("local_"):
            ai_msg = "Wait for local TrOCR to finish transcribing lines before running AI evaluation."
        else:
            ai_msg = "Import completed Kaggle OCR results before running AI evaluation."
    elif not groq_configured:
        ai_state = "Failed"
        ai_msg = "GROQ_API_KEY is not configured."
    else:
        ai_state = "Waiting"
        ai_msg = "Prerequisites ready — click Start Evaluation to grade answers with Groq GPT-OSS 120B."

    return {
        "question_paper": {"state": qp_state, "message": qp_msg},
        "kaggle_ocr": {"state": ocr_state, "message": ocr_msg},
        "ai_marks": {"state": ai_state, "message": ai_msg},
    }


def build_sheet_scan_snapshot(db: Session, sheet_id: str) -> dict[str, Any]:
    """Assemble the complete real scan state for a sheet directly from DB + OpenCV."""
    sheet = db.get(AnswerSheet, sheet_id)
    if sheet is None:
        raise ValueError(f"Answer sheet '{sheet_id}' not found.")

    confirmed_paper = (
        db.query(QuestionPaper)
        .filter(QuestionPaper.exam_id == sheet.exam_id, QuestionPaper.is_confirmed.is_(True))
        .order_by(QuestionPaper.created_at.desc())
        .first()
    )
    latest_paper = confirmed_paper or (
        db.query(QuestionPaper)
        .filter(QuestionPaper.exam_id == sheet.exam_id)
        .order_by(QuestionPaper.created_at.desc())
        .first()
    )
    paper = confirmed_paper
    questions = list(paper.questions) if paper else []
    q_by_id = {q.id: q for q in questions}

    pages = (
        db.query(Page)
        .filter(Page.sheet_id == sheet_id)
        .order_by(Page.page_number.asc())
        .all()
    )
    page_ids = [p.id for p in pages]
    all_sheet_line_ids = {
        row[0]
        for row in (db.query(Line.id).filter(Line.page_id.in_(page_ids)).all() if page_ids else [])
    }
    latest_job = _find_ocr_job_for_sheet(db, sheet.exam_id, all_sheet_line_ids)

    # Load all real marks for this sheet grouped by question_id
    mark_rows = db.query(Mark).filter(Mark.sheet_id == sheet_id).all()
    crit_ids = {m.criterion_id for m in mark_rows}
    criteria_by_id = (
        {c.id: c for c in db.query(Criterion).filter(Criterion.id.in_(crit_ids)).all()}
        if crit_ids
        else {}
    )
    marks_by_q: dict[str, list[Mark]] = {}
    for m in mark_rows:
        marks_by_q.setdefault(m.question_id, []).append(m)

    # Check which confirmed questions have an active rubric
    rubric_q_ids: set[str] = set()
    if questions:
        rubrics = (
            db.query(Rubric)
            .filter(Rubric.question_id.in_([q.id for q in questions]), Rubric.is_active.is_(True))
            .all()
        )
        rubric_q_ids = {r.question_id for r in rubrics}

    page_payloads: list[dict[str, Any]] = []
    ocr_completed_count = 0
    ocr_pending_count = 0
    ocr_failed_count = 0
    total_lines = 0
    mapped_count = 0

    for p in pages:
        raw_path = Path(p.image_path)
        proc_path = Path(p.processed_image_path) if p.processed_image_path else None
        transform = (
            compute_crop_transform(raw_path, float(p.skew_angle_deg or 0.0))
            if raw_path.exists()
            else {
                "raw_width": 1000,
                "raw_height": 1400,
                "offset_x": 0,
                "offset_y": 0,
                "processed_width": 1000,
                "processed_height": 1400,
                "skew_angle_deg": float(p.skew_angle_deg or 0.0),
            }
        )
        lines = (
            db.query(Line)
            .filter(Line.page_id == p.id)
            .order_by(Line.line_order.asc())
            .all()
        )
        line_payloads: list[dict[str, Any]] = []
        for ln in lines:
            total_lines += 1
            if ln.ocr_status == "completed":
                ocr_completed_count += 1
            elif ln.ocr_status in ("failed", "missing_from_batch"):
                ocr_failed_count += 1
            else:
                ocr_pending_count += 1
            if ln.question_id:
                mapped_count += 1
            q = q_by_id.get(ln.question_id) if ln.question_id else None
            bbox = json.loads(ln.bbox_json or "[0,0,0,0]")
            line_payloads.append(
                {
                    "line_id": ln.id,
                    "page_id": p.id,
                    "page_number": p.page_number,
                    "line_order": ln.line_order,
                    "bbox": bbox,
                    "text": ln.text or "",
                    "ocr_status": ln.ocr_status,
                    "confidence": ln.confidence,
                    "needs_review": bool(ln.needs_review),
                    "ocr_error": ln.ocr_error,
                    "mapping_status": ln.mapping_status,
                    "question_id": ln.question_id,
                    "question_number": q.number if q else None,
                    "is_equation_hint": (
                        _is_equation_hint(ln.text) if ln.ocr_status == "completed" else False
                    ),
                    "crop_url": f"/api/v1/lines/{ln.id}/crop",
                }
            )

        diagrams = (
            detect_diagram_regions(proc_path) if (proc_path and proc_path.exists()) else []
        )
        paragraphs = _group_paragraphs(line_payloads)

        # Build per-page question mark anchors ONLY for real Mark rows
        question_overlays: list[dict[str, Any]] = []
        q_lines_on_page: dict[str, list[dict[str, Any]]] = {}
        for ln_data in line_payloads:
            qid = ln_data.get("question_id")
            if qid and qid in marks_by_q:
                q_lines_on_page.setdefault(qid, []).append(ln_data)

        for qid, q_lns in q_lines_on_page.items():
            q = q_by_id.get(qid)
            q_marks = marks_by_q[qid]
            awarded_total = round(sum(float(m.awarded) for m in q_marks), 2)
            max_total = round(
                float(q.max_marks) if q else sum(float(m.configured_max) for m in q_marks), 2
            )
            x0 = min(ln["bbox"][0] for ln in q_lns)
            y0 = min(ln["bbox"][1] for ln in q_lns)
            x1 = max(ln["bbox"][2] for ln in q_lns)
            y1 = max(ln["bbox"][3] for ln in q_lns)
            flags: list[str] = []
            for m in q_marks:
                flags.extend(json.loads(m.review_flags_json or "[]"))
            unique_flags = sorted(set(flags))
            line_bbox_map = {ln["line_id"]: ln["bbox"] for ln in q_lns}
            def _step_verdict(aw: float, mx: float) -> str:
                if mx <= 0 or aw <= 0:
                    return "wrong"
                if aw >= mx - 1e-6:
                    return "correct"
                return "partial"

            criteria_payload = []
            for m in q_marks:
                ev_list = json.loads(m.evidence_json or "[]")
                ev_lids = [
                    lid
                    for ev in ev_list
                    for lid in (ev.get("line_ids") or [])
                    if lid in line_bbox_map
                ]
                if ev_lids:
                    s_boxes = [line_bbox_map[lid] for lid in ev_lids]
                    s_bbox = [
                        min(b[0] for b in s_boxes),
                        min(b[1] for b in s_boxes),
                        max(b[2] for b in s_boxes),
                        max(b[3] for b in s_boxes),
                    ]
                else:
                    s_bbox = [x0, y0, x1, y1]
                criteria_payload.append(
                    {
                        "mark_id": m.id,
                        "criterion_id": m.criterion_id,
                        "criterion_name": criteria_by_id[m.criterion_id].name
                        if m.criterion_id in criteria_by_id
                        else m.criterion_id,
                        "awarded": float(m.awarded),
                        "max_marks": float(m.configured_max),
                        "verdict": _step_verdict(float(m.awarded), float(m.configured_max)),
                        "bbox": s_bbox,
                        "explanation": m.explanation,
                        "evidence": ev_list,
                        "missing_concepts": json.loads(m.missing_concepts_json or "[]"),
                        "status": m.status,
                        "is_teacher_edited": bool(m.is_teacher_edited),
                    }
                )

            question_overlays.append(
                {
                    "question_id": qid,
                    "question_number": q.number if q else qid,
                    "question_text": q.text if q else "",
                    "bbox": [x0, y0, x1, y1],
                    "line_ids": [ln["line_id"] for ln in q_lns],
                    "awarded": awarded_total,
                    "max_marks": max_total,
                    "validation_status": q_marks[0].validation_status,
                    "review_flags": unique_flags,
                    "needs_review": bool(unique_flags)
                    or any(m.validation_status != "valid" for m in q_marks),
                    "criteria": criteria_payload,
                }
            )

        page_payloads.append(
            {
                "page_id": p.id,
                "page_number": p.page_number,
                "quality_score": p.quality_score,
                "skew_angle_deg": p.skew_angle_deg,
                "is_poor_quality": bool(p.is_poor_quality),
                "quality_flags": json.loads(p.quality_flags_json or "[]"),
                "transform": transform,
                "image_url": f"/api/v1/pages/{p.id}/image?variant=aligned",
                "processed_image_url": f"/api/v1/pages/{p.id}/image?variant=processed",
                "overlay_image_url": f"/api/v1/pages/{p.id}/image?variant=overlay",
                "mask_image_url": f"/api/v1/pages/{p.id}/image?variant=mask",
                "line_count": len(line_payloads),
                "lines": line_payloads,
                "paragraphs": paragraphs,
                "diagrams": diagrams,
                "evaluations": question_overlays,
            }
        )

    # Determine honest workflow mode from real DB state
    active_job_states = {
        "queued",
        "uploading",
        "running",
        "scheduled_kaggle_run",
        "local_loading_model",
        "local_running",
        "polling",
        "processing_result",
    }
    if marks_by_q:
        workflow_mode = "evaluated"
    elif ocr_completed_count > 0:
        workflow_mode = "ocr_completed_awaiting_eval"
    elif latest_job and latest_job.status in active_job_states:
        workflow_mode = "kaggle_running"
    elif ocr_pending_count > 0:
        workflow_mode = "awaiting_kaggle_ocr"
    else:
        workflow_mode = "opencv_only"

    settings = get_settings()
    groq_ok = bool(settings.groq_api_key and settings.groq_api_key != "replace_with_secret")
    paper_total_marks = round(sum(float(q.max_marks) for q in questions), 4) if questions else 0.0
    has_validated_marks = bool(mark_rows)
    validated_total_awarded = round(sum(float(m.awarded) for m in mark_rows), 4) if mark_rows else None
    validated_total_max = paper_total_marks if questions else (
        round(sum(float(m.configured_max) for m in mark_rows), 4) if mark_rows else 0.0
    )
    any_review_flags = any(
        bool(json.loads(m.review_flags_json or "[]")) or m.validation_status != "valid"
        for m in mark_rows
    )
    has_val_errors = any(m.validation_status in ("invalid", "failed") for m in mark_rows)
    pipeline_status = _compute_pipeline_status(
        latest_paper=latest_paper,
        confirmed_paper=confirmed_paper,
        confirmed_q_count=len(questions),
        latest_job=latest_job,
        total_lines=total_lines,
        ocr_completed_count=ocr_completed_count,
        ocr_pending_count=ocr_pending_count,
        ocr_failed_count=ocr_failed_count,
        evaluated_q_count=len(marks_by_q),
        any_review_flags=any_review_flags,
        has_validation_errors=has_val_errors,
        groq_configured=groq_ok,
    )

    return {
        "sheet_id": sheet.id,
        "exam_id": sheet.exam_id,
        "student_ref": sheet.anonymized_student_ref,
        "status": sheet.status,
        "page_count": len(page_payloads),
        "total_lines": total_lines,
        "ocr_completed_count": ocr_completed_count,
        "ocr_pending_count": ocr_pending_count,
        "ocr_failed_count": ocr_failed_count,
        "mapped_count": mapped_count,
        "evaluated_question_count": len(marks_by_q),
        "has_validated_marks": has_validated_marks,
        "validated_total_awarded": validated_total_awarded,
        "validated_total_max_marks": validated_total_max,
        "paper_total_marks": paper_total_marks,
        "workflow_mode": workflow_mode,
        "paper_confirmed": paper is not None,
        "confirmed_question_count": len(questions),
        "rubric_ready_question_count": len(rubric_q_ids),
        "groq_configured": groq_ok,
        "pipeline_status": pipeline_status,
        "ocr_job": (
            {
                "job_id": latest_job.id,
                "status": latest_job.status,
                "model_id": latest_job.model_id,
                "error_message": latest_job.error_message,
            }
            if latest_job
            else None
        ),
        "pages": page_payloads,
    }


def build_sheet_evaluation_summary(db: Session, sheet_id: str) -> dict[str, Any]:
    """Build authoritative evaluation summary for a sheet where totals strictly match question sums."""
    sheet = db.get(AnswerSheet, sheet_id)
    if sheet is None:
        raise ValueError(f"Answer sheet '{sheet_id}' not found.")

    paper = (
        db.query(QuestionPaper)
        .filter(QuestionPaper.exam_id == sheet.exam_id, QuestionPaper.is_confirmed.is_(True))
        .order_by(QuestionPaper.created_at.desc())
        .first()
    )
    if paper is None:
        paper = (
            db.query(QuestionPaper)
            .filter(QuestionPaper.exam_id == sheet.exam_id)
            .order_by(QuestionPaper.created_at.desc())
            .first()
        )
    from app.services.export_service import _natural_question_sort_key

    questions = (
        sorted(list(paper.questions), key=lambda q: _natural_question_sort_key(q.number))
        if paper
        else []
    )

    pages = db.query(Page).filter(Page.sheet_id == sheet_id).all()
    page_ids = [p.id for p in pages]
    lines = db.query(Line).filter(Line.page_id.in_(page_ids)).all() if page_ids else []
    lines_by_q: dict[str, list[Line]] = {}
    ocr_pending = 0
    for ln in lines:
        if ln.ocr_status != "completed":
            ocr_pending += 1
        if ln.question_id:
            lines_by_q.setdefault(ln.question_id, []).append(ln)

    marks = db.query(Mark).filter(Mark.sheet_id == sheet_id).all()
    crit_ids = {m.criterion_id for m in marks}
    criteria_by_id = (
        {c.id: c for c in db.query(Criterion).filter(Criterion.id.in_(crit_ids)).all()}
        if crit_ids
        else {}
    )
    marks_by_q: dict[str, list[Mark]] = {}
    for m in marks:
        marks_by_q.setdefault(m.question_id, []).append(m)

    question_results: list[dict[str, Any]] = []
    unanswered: list[str] = []
    review_required: list[str] = []
    total_awarded = 0.0
    total_max = 0.0

    for q in questions:
        q_marks = marks_by_q.get(q.id, [])
        q_lines = lines_by_q.get(q.id, [])
        q_max = round(float(q.max_marks), 4)
        total_max += q_max
        flags: list[str] = []
        for m in q_marks:
            flags.extend(json.loads(m.review_flags_json or "[]"))
        unique_flags = sorted(set(flags))

        if q_marks:
            awarded = round(sum(float(m.awarded) for m in q_marks), 4)
            q_status = "evaluated"
            needs_review = bool(unique_flags) or any(
                m.validation_status != "valid" for m in q_marks
            )
            if any(m.status == "stale_regrade_required" for m in q_marks):
                q_status = "stale_regrade_required"
                needs_review = True
        elif q_lines:
            awarded = 0.0
            q_status = "mapped_pending_eval"
            needs_review = True
        elif ocr_pending > 0 and not any(ln.ocr_status == "completed" for ln in lines):
            awarded = 0.0
            q_status = "pending_ocr"
            needs_review = False
        else:
            awarded = 0.0
            q_status = "unanswered"
            needs_review = True
            unanswered.append(q.number)

        total_awarded += awarded
        if needs_review:
            review_required.append(q.number)

        question_results.append(
            {
                "question_id": q.id,
                "question_number": q.number,
                "question_text": q.text,
                "max_marks": q_max,
                "awarded": awarded,
                "status": q_status,
                "needs_review": needs_review,
                "review_flags": unique_flags,
                "line_ids": [ln.id for ln in q_lines],
                "criteria": [
                    {
                        "mark_id": m.id,
                        "criterion_id": m.criterion_id,
                        "criterion_name": criteria_by_id[m.criterion_id].name
                        if m.criterion_id in criteria_by_id
                        else m.criterion_id,
                        "awarded": float(m.awarded),
                        "max_marks": float(m.configured_max),
                        "explanation": m.explanation,
                        "evidence": json.loads(m.evidence_json or "[]"),
                        "missing_concepts": json.loads(m.missing_concepts_json or "[]"),
                        "status": m.status,
                        "is_teacher_edited": bool(m.is_teacher_edited),
                    }
                    for m in q_marks
                ],
            }
        )

    total_awarded = round(total_awarded, 4)
    total_max = round(total_max, 4)
    if sheet.is_locked:
        completion = "approved"
    elif question_results and all(qr["status"] in ("evaluated", "unanswered") for qr in question_results) and marks:
        completion = "ready_for_teacher_review"
    elif any(qr["status"] == "pending_ocr" for qr in question_results):
        completion = "awaiting_ocr"
    elif marks:
        completion = "partially_evaluated"
    else:
        completion = "not_evaluated"

    return {
        "sheet_id": sheet.id,
        "exam_id": sheet.exam_id,
        "student_ref": sheet.anonymized_student_ref,
        "sheet_status": sheet.status,
        "is_locked": bool(sheet.is_locked),
        "approved_by": sheet.approved_by,
        "paper_confirmed": bool(paper.is_confirmed) if paper else False,
        "total_awarded": total_awarded,
        "total_max_marks": total_max,
        "question_count": len(question_results),
        "unanswered_questions": unanswered,
        "review_required_questions": review_required,
        "completion_status": completion,
        "question_results": question_results,
    }
