"""CBSE On-Screen Marking (OSM) compliant Excel (.xlsx) and CSV export service.

Fixes:
1. Selects ONLY the active question paper (latest confirmed, else latest uploaded)
   instead of concatenating historical re-uploads (which caused duplicate columns
   and inflated Max Marks).
2. Uses natural CBSE question sorting (1, 2, ..., 10; (a), (b); Roman i..x).
3. Leaves ungraded questions/sheets blank instead of fabricating `0.0` marks, and
   computes Summary averages strictly over evaluated sheets.
4. Adds a `Stepwise OSM` sheet with criterion-level awarded marks, deductions,
   and teacher-approval provenance matching CBSE On-Screen Marking.
"""
from __future__ import annotations

import csv
import io
import json
import re
from typing import Any

from sqlalchemy.orm import Session

from app.db.models import AnswerSheet, Criterion, Mark, Question, QuestionPaper

_ROMAN_MAP: dict[str, int] = {
    "i": 1,
    "ii": 2,
    "iii": 3,
    "iv": 4,
    "v": 5,
    "vi": 6,
    "vii": 7,
    "viii": 8,
    "ix": 9,
    "x": 10,
    "xi": 11,
    "xii": 12,
    "xiii": 13,
    "xiv": 14,
    "xv": 15,
}


def _natural_question_sort_key(number: str) -> tuple[Any, ...]:
    """Sort CBSE question numbers naturally: Q1, Q2(a)(i), Q2(a)(ii), ..., Q10."""
    raw = (number or "").strip()
    # Put numbered questions (1, 2, 10) before unnumbered subparts like "(a)"
    has_leading_num = 0 if re.match(r"^\d+", raw) else 1
    parts = re.findall(r"\d+|[a-zA-Z]+", raw)
    key: list[Any] = [has_leading_num]
    for part in parts:
        pl = part.lower()
        if part.isdigit():
            key.append((0, int(part), ""))
        elif pl in _ROMAN_MAP:
            key.append((2, _ROMAN_MAP[pl], pl))
        else:
            key.append((1, 0, pl))
    return tuple(key)


def cbse_grade_from_percentage(pct: float) -> str:
    """Return CBSE grade band from percentage score (0–100)."""
    if pct >= 91.0:
        return "A1"
    if pct >= 81.0:
        return "A2"
    if pct >= 71.0:
        return "B1"
    if pct >= 61.0:
        return "B2"
    if pct >= 51.0:
        return "C1"
    if pct >= 41.0:
        return "C2"
    if pct >= 33.0:
        return "D"
    return "E"


def _select_active_question_paper(db: Session, exam_id: str) -> tuple[QuestionPaper | None, int]:
    """Select the single authoritative question paper for an exam.

    Prefers the latest confirmed paper; falls back to the latest uploaded paper.
    Returns (active_paper, total_paper_count).
    """
    papers = (
        db.query(QuestionPaper)
        .filter(QuestionPaper.exam_id == exam_id)
        .order_by(QuestionPaper.created_at.asc())
        .all()
    )
    if not papers:
        return None, 0

    confirmed = [p for p in papers if p.is_confirmed]
    if confirmed:
        confirmed_sorted = sorted(
            confirmed,
            key=lambda p: (
                p.confirmed_at.isoformat() if p.confirmed_at else "",
                p.created_at.isoformat() if p.created_at else "",
            ),
        )
        return confirmed_sorted[-1], len(papers)
    return max(
        papers,
        key=lambda p: p.created_at.isoformat() if p.created_at else "",
    ), len(papers)


def _format_question_col(q: Question) -> str:
    num = str(q.number).strip()
    label = num if num.upper().startswith("Q") else f"Q{num}"
    return f"{label} (/{float(q.max_marks):g})"


def _derive_evaluation_state(sheet_status: str, marks: list[Mark]) -> str:
    if not marks:
        if sheet_status == "awaiting_kaggle_run":
            return "Awaiting OCR"
        return "Pending Evaluation"
    statuses = {m.status for m in marks}
    if "stale_regrade_required" in statuses:
        return "Re-grade Required"
    if sheet_status == "approved":
        return "Approved"
    if any(m.validation_status == "needs_review" for m in marks):
        return "Needs Review"
    if "teacher_edited" in statuses:
        return "Teacher Edited"
    return "AI Proposed (Unapproved)"


def build_exam_osm_data(db: Session, exam_id: str) -> dict[str, Any]:
    """Build active-paper, duplicate-free CBSE OSM export structures."""
    active_paper, total_papers = _select_active_question_paper(db, exam_id)
    if active_paper is None:
        raw_questions: list[Question] = []
    else:
        raw_questions = db.query(Question).filter(Question.paper_id == active_paper.id).all()

    # Deduplicate by normalized question number while preserving natural CBSE order
    sorted_questions = sorted(raw_questions, key=lambda q: _natural_question_sort_key(q.number))
    unique_questions: list[Question] = []
    seen_numbers: set[str] = set()
    for q in sorted_questions:
        norm_num = re.sub(r"\s+", "", str(q.number).strip().lower())
        if norm_num in seen_numbers:
            continue
        seen_numbers.add(norm_num)
        unique_questions.append(q)

    # Map duplicate question IDs from older papers (if any sheet was graded against an older paper)
    all_q_ids = {q.id for q in unique_questions}
    q_by_id = {q.id: q for q in unique_questions}
    q_by_norm = {re.sub(r"\s+", "", str(q.number).strip().lower()): q for q in unique_questions}

    # Pre-fetch criteria for stepwise OSM sheet
    all_criteria = db.query(Criterion).all()
    criteria_by_id = {c.id: c for c in all_criteria}

    q_columns = [_format_question_col(q) for q in unique_questions]
    total_max_marks = round(sum(float(q.max_marks) for q in unique_questions), 4)

    headers = (
        ["Student Ref", "Sheet ID", "Sheet Status", "Evaluation State"]
        + q_columns
        + [
            "Total",
            "Max Marks",
            "Percentage",
            "CBSE Grade",
            "Deductions",
            "Questions Graded",
        ]
    )

    sheets = db.query(AnswerSheet).filter(AnswerSheet.exam_id == exam_id).all()
    rows: list[dict[str, Any]] = []
    stepwise_rows: list[list[Any]] = []
    evaluated_totals: list[float] = []
    evaluated_pcts: list[float] = []
    pass_count = 0
    approved_count = 0

    for sheet in sheets:
        sheet_marks = db.query(Mark).filter(Mark.sheet_id == sheet.id).all()
        by_q: dict[str, float] = {}

        for m in sheet_marks:
            target_q = q_by_id.get(m.question_id)
            if target_q is None:
                # Try resolving older-paper question by number
                old_q = db.get(Question, m.question_id)
                if old_q is not None:
                    norm = re.sub(r"\s+", "", str(old_q.number).strip().lower())
                    target_q = q_by_norm.get(norm)
            q_key = target_q.id if target_q is not None else m.question_id
            awarded_val = float(m.awarded)
            by_q[q_key] = round(by_q.get(q_key, 0.0) + awarded_val, 4)

            crit = criteria_by_id.get(m.criterion_id)
            q_label = (
                f"Q{target_q.number}"
                if target_q is not None and not str(target_q.number).upper().startswith("Q")
                else (str(target_q.number) if target_q is not None else m.question_id)
            )
            cfg_max = float(m.configured_max or (crit.max_marks if crit else 0.0))
            deduction = round(max(0.0, cfg_max - awarded_val), 4)
            flags = []
            try:
                flags = json.loads(m.review_flags_json or "[]")
            except Exception:
                flags = []
            stepwise_rows.append(
                [
                    sheet.anonymized_student_ref,
                    sheet.id,
                    q_label,
                    crit.name if crit else m.criterion_id,
                    awarded_val,
                    cfg_max,
                    deduction,
                    m.status,
                    "Yes" if m.is_teacher_edited else "No",
                    ", ".join(str(f) for f in flags),
                ]
            )

        has_marks = len(sheet_marks) > 0
        eval_state = _derive_evaluation_state(sheet.status, sheet_marks)
        if eval_state == "Approved":
            approved_count += 1

        if has_marks:
            total_val: float | str = round(sum(by_q.values()), 4)
            evaluated_totals.append(float(total_val))
            if total_max_marks > 0:
                pct = round((float(total_val) / total_max_marks) * 100.0, 2)
                pct_val: float | str = pct
                grade_val = cbse_grade_from_percentage(pct)
                evaluated_pcts.append(pct)
                if pct >= 33.0:
                    pass_count += 1
            else:
                pct_val = ""
                grade_val = ""
            deductions_val: float | str = round(max(0.0, total_max_marks - float(total_val)), 4)
        else:
            total_val = ""
            pct_val = ""
            grade_val = ""
            deductions_val = ""

        graded_count = sum(1 for qid in by_q if qid in all_q_ids or not all_q_ids)
        row: dict[str, Any] = {
            "Student Ref": sheet.anonymized_student_ref,
            "Sheet ID": sheet.id,
            "Sheet Status": sheet.status,
            "Evaluation State": eval_state,
            "Total": total_val,
            "Max Marks": total_max_marks,
            "Percentage": pct_val,
            "CBSE Grade": grade_val,
            "Deductions": deductions_val,
            "Questions Graded": f"{graded_count}/{len(unique_questions)}",
        }
        for q, col in zip(unique_questions, q_columns):
            row[col] = by_q[q.id] if q.id in by_q else ""
        rows.append(row)

    summary_metrics = [
        ("Active Paper ID", active_paper.id if active_paper else "None"),
        ("Active Paper Confirmed", "Yes" if (active_paper and active_paper.is_confirmed) else "No"),
        ("Historical Papers Ignored", max(0, total_papers - 1)),
        ("Unique Questions", len(unique_questions)),
        ("Paper Max Marks", total_max_marks),
        ("Total Sheets", len(rows)),
        ("Evaluated Sheets", len(evaluated_totals)),
        ("Pending / Awaiting OCR Sheets", len(rows) - len(evaluated_totals)),
        ("Teacher Approved Sheets", approved_count),
        ("Average Total (Evaluated Only)", round(sum(evaluated_totals) / len(evaluated_totals), 2) if evaluated_totals else "N/A"),
        ("Average Percentage (Evaluated Only)", f"{round(sum(evaluated_pcts) / len(evaluated_pcts), 2)}%" if evaluated_pcts else "N/A"),
        ("Highest Total (Evaluated Only)", max(evaluated_totals) if evaluated_totals else "N/A"),
        ("Lowest Total (Evaluated Only)", min(evaluated_totals) if evaluated_totals else "N/A"),
        ("Pass Count (>=33%)", pass_count if evaluated_totals else "N/A"),
    ]

    return {
        "headers": headers,
        "rows": rows,
        "stepwise_rows": stepwise_rows,
        "summary_metrics": summary_metrics,
    }


def build_exam_marks_matrix(db: Session, exam_id: str) -> tuple[list[str], list[dict]]:
    """Backward-compatible helper returning (headers, rows) for CSV/matrix consumers."""
    data = build_exam_osm_data(db, exam_id)
    return data["headers"], data["rows"]


def export_exam_csv(db: Session, exam_id: str) -> bytes:
    headers, rows = build_exam_marks_matrix(db, exam_id)
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=headers)
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue().encode("utf-8")


def export_exam_excel(db: Session, exam_id: str) -> bytes:
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter

    data = build_exam_osm_data(db, exam_id)
    headers: list[str] = data["headers"]
    rows: list[dict[str, Any]] = data["rows"]
    stepwise_rows: list[list[Any]] = data["stepwise_rows"]
    summary_metrics: list[tuple[str, Any]] = data["summary_metrics"]

    header_fill = PatternFill(start_color="1E3A5F", end_color="1E3A5F", fill_type="solid")
    header_font = Font(color="FFFFFF", bold=True)
    header_align = Alignment(horizontal="center", vertical="center", wrap_text=True)

    def _style_header(ws: Any, col_count: int) -> None:
        ws.freeze_panes = "A2"
        ws.row_dimensions[1].height = 28
        for idx in range(1, col_count + 1):
            cell = ws.cell(row=1, column=idx)
            cell.fill = header_fill
            cell.font = header_font
            cell.alignment = header_align

    def _autofit(ws: Any) -> None:
        for col in ws.columns:
            col_letter = get_column_letter(col[0].column)
            max_len = 0
            for cell in col:
                val = "" if cell.value is None else str(cell.value)
                max_len = max(max_len, len(val))
            ws.column_dimensions[col_letter].width = min(max(max_len + 3, 12), 42)

    wb = Workbook()

    # Sheet 1: Marks (CBSE OSM question-wise matrix)
    ws = wb.active
    ws.title = "Marks"
    ws.append(headers)
    for row in rows:
        ws.append([None if row.get(h) == "" else row.get(h) for h in headers])
    _style_header(ws, len(headers))
    _autofit(ws)

    # Sheet 2: Stepwise OSM (criterion-level marks & deductions; no AI prose/OCR text)
    step_headers = [
        "Student Ref",
        "Sheet ID",
        "Question",
        "Criterion",
        "Awarded",
        "Max Marks",
        "Deduction",
        "Status",
        "Teacher Edited",
        "Review Flags",
    ]
    ws_step = wb.create_sheet("Stepwise OSM")
    ws_step.append(step_headers)
    for srow in stepwise_rows:
        ws_step.append(srow)
    _style_header(ws_step, len(step_headers))
    _autofit(ws_step)

    # Sheet 3: Summary (honest evaluated vs pending breakdown)
    summary = wb.create_sheet("Summary")
    summary.append(["Metric", "Value"])
    for metric, val in summary_metrics:
        summary.append([metric, val])
    _style_header(summary, 2)
    _autofit(summary)

    out = io.BytesIO()
    wb.save(out)
    return out.getvalue()
