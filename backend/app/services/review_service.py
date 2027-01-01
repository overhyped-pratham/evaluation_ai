"""Teacher review workflow, approval lock, and immutable audit log (F22–F24)."""
from __future__ import annotations

import json
import math
from datetime import datetime, timezone

from sqlalchemy.orm import Session

from app.db.models import AnswerSheet, AuditEntry, Line, Mark


class ReviewLockError(PermissionError):
    """Raised when attempting to modify an approved/locked sheet without unlocking first."""


def edit_mark(
    db: Session,
    mark_id: str,
    new_awarded: float,
    user: str,
    comment: str | None = None,
) -> Mark:
    mark = db.get(Mark, mark_id)
    if mark is None:
        raise ValueError(f"Mark '{mark_id}' not found.")

    sheet = db.get(AnswerSheet, mark.sheet_id)
    if sheet is None:
        raise ValueError(f"AnswerSheet '{mark.sheet_id}' not found.")
    if sheet.is_locked:
        raise ReviewLockError(
            "Approved sheet is locked. Unlock it with a logged reason before editing marks."
        )

    if math.isnan(new_awarded) or math.isinf(new_awarded):
        raise ValueError(f"Edited mark {new_awarded} must be a finite number.")
    if new_awarded < 0 or new_awarded > mark.configured_max:
        raise ValueError(
            f"Edited mark {new_awarded} must be within [0, {mark.configured_max}]."
        )

    old_awarded = mark.awarded
    mark.awarded = float(new_awarded)
    mark.is_teacher_edited = True
    mark.status = "teacher_edited"

    db.add(
        AuditEntry(
            entity="mark",
            entity_id=mark.id,
            action="mark_edited",
            user=user,
            old_value_json=json.dumps({"awarded": old_awarded}),
            new_value_json=json.dumps({"awarded": mark.awarded}),
            comment=comment,
        )
    )
    db.commit()
    db.refresh(mark)
    return mark


def edit_ocr_line_text(
    db: Session,
    line_id: str,
    new_text: str,
    user: str,
    comment: str | None = None,
) -> Line:
    """Editing OCR text invalidates existing grading results for that question so re-grading is required."""
    line = db.get(Line, line_id)
    if line is None:
        raise ValueError(f"Line '{line_id}' not found.")

    from app.db.models import Page

    page = db.get(Page, line.page_id)
    if page is None:
        raise ValueError(f"Page '{line.page_id}' not found.")
    sheet = db.get(AnswerSheet, page.sheet_id)
    if sheet is None:
        raise ValueError(f"AnswerSheet '{page.sheet_id}' not found.")
    if sheet.is_locked:
        raise ReviewLockError("Approved sheet is locked. Unlock before editing OCR text.")

    old_text = line.text
    line.text = new_text
    line.needs_review = False
    line.ocr_status = "completed"

    invalidated_marks = 0
    if line.question_id:
        marks = (
            db.query(Mark)
            .filter(Mark.sheet_id == sheet.id, Mark.question_id == line.question_id)
            .all()
        )
        for mark in marks:
            mark.status = "stale_regrade_required"
            mark.validation_status = "needs_regrade"
            invalidated_marks += 1

    db.add(
        AuditEntry(
            entity="line",
            entity_id=line.id,
            action="ocr_text_edited",
            user=user,
            old_value_json=json.dumps({"text": old_text}),
            new_value_json=json.dumps({"text": new_text, "invalidated_marks": invalidated_marks}),
            comment=comment,
        )
    )
    db.commit()
    db.refresh(line)
    return line


def approve_sheet(db: Session, sheet_id: str, user: str, comment: str | None = None) -> AnswerSheet:
    sheet = db.get(AnswerSheet, sheet_id)
    if sheet is None:
        raise ValueError(f"AnswerSheet '{sheet_id}' not found.")
    if sheet.is_locked:
        raise ValueError("Answer sheet is already approved and locked.")

    marks = db.query(Mark).filter(Mark.sheet_id == sheet.id).all()
    if not marks:
        raise ValueError("Cannot approve a sheet that has no marks.")
    if any(m.status == "stale_regrade_required" for m in marks):
        raise ValueError("Cannot approve sheet while stale marks require re-grading.")

    old_status = sheet.status
    sheet.is_locked = True
    sheet.status = "approved"
    sheet.approved_at = datetime.now(timezone.utc)
    sheet.approved_by = user
    for mark in marks:
        mark.status = "teacher_approved"

    db.add(
        AuditEntry(
            entity="answer_sheet",
            entity_id=sheet.id,
            action="approved_and_locked",
            user=user,
            old_value_json=json.dumps({"is_locked": False, "status": old_status}),
            new_value_json=json.dumps({"is_locked": True, "status": "approved"}),
            comment=comment,
        )
    )
    db.commit()
    db.refresh(sheet)
    return sheet


def unlock_sheet_for_reapproval(db: Session, sheet_id: str, user: str, reason: str) -> AnswerSheet:
    if not reason.strip():
        raise ValueError("A reason is required to unlock an approved sheet.")
    sheet = db.get(AnswerSheet, sheet_id)
    if sheet is None:
        raise ValueError(f"AnswerSheet '{sheet_id}' not found.")
    if not sheet.is_locked:
        raise ValueError("Answer sheet is not approved/locked; nothing to unlock.")

    old_status = sheet.status
    sheet.is_locked = False
    sheet.status = "needs_reapproval"
    db.add(
        AuditEntry(
            entity="answer_sheet",
            entity_id=sheet.id,
            action="unlocked_for_edit",
            user=user,
            old_value_json=json.dumps({"is_locked": True, "status": old_status}),
            new_value_json=json.dumps({"is_locked": False, "status": "needs_reapproval"}),
            comment=reason,
        )
    )
    db.commit()
    db.refresh(sheet)
    return sheet
