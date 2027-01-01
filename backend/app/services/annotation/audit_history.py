"""Complete marking audit history builder tracing every displayed mark to its source."""
from __future__ import annotations

import json
from typing import Any

from sqlalchemy.orm import Session

from app.db.models import AnnotationVersion, AnswerSheet, AuditEntry, Mark


def build_marking_audit_history(db: Session, sheet_id: str) -> dict[str, Any]:
    """Return full versioned annotation trail and mark/approval audit events for a sheet."""
    sheet = db.get(AnswerSheet, sheet_id)
    if sheet is None:
        raise ValueError(f"Answer sheet '{sheet_id}' not found.")

    versions = (
        db.query(AnnotationVersion)
        .filter(AnnotationVersion.sheet_id == sheet_id)
        .order_by(AnnotationVersion.version.desc())
        .all()
    )
    marks = db.query(Mark).filter(Mark.sheet_id == sheet_id).all()
    mark_ids = [m.id for m in marks]

    audit_entries = (
        db.query(AuditEntry)
        .filter(
            ((AuditEntry.entity == "answer_sheet") & (AuditEntry.entity_id == sheet_id))
            | ((AuditEntry.entity == "annotation_version") & (AuditEntry.entity_id == sheet_id))
            | ((AuditEntry.entity == "mark") & (AuditEntry.entity_id.in_(mark_ids) if mark_ids else False))
        )
        .order_by(AuditEntry.timestamp.desc())
        .all()
    )

    # Trace per-question history across immutable versions
    question_history: dict[str, list[dict[str, Any]]] = {}
    for v in versions:
        for ann in json.loads(v.annotations_json or "[]"):
            qnum = str(ann.get("question_number", ann.get("question_id")))
            question_history.setdefault(qnum, []).append(
                {
                    "version": v.version,
                    "trigger": v.trigger,
                    "created_at": v.created_at.isoformat() if v.created_at else None,
                    "question_id": ann.get("question_id"),
                    "page_id": ann.get("page_id"),
                    "page_number": ann.get("page_number"),
                    "ai_proposed_awarded": ann.get("ai_proposed_awarded"),
                    "awarded": ann.get("awarded"),
                    "max_marks": ann.get("max_marks"),
                    "normalized_anchor": ann.get("normalized_anchor"),
                    "placement_side": ann.get("placement_side"),
                    "model_id": ann.get("model_id"),
                    "model_revision": ann.get("model_revision"),
                    "evaluation_timestamp": ann.get("evaluation_timestamp"),
                    "is_teacher_edited": ann.get("is_teacher_edited"),
                    "teacher_comment": ann.get("teacher_comment"),
                    "approved_by": ann.get("approved_by"),
                    "approved_at": ann.get("approved_at"),
                    "line_ids": ann.get("line_ids", []),
                }
            )

    return {
        "sheet_id": sheet.id,
        "student_ref": sheet.anonymized_student_ref,
        "is_locked": bool(sheet.is_locked),
        "approved_by": sheet.approved_by,
        "approved_at": sheet.approved_at.isoformat() if sheet.approved_at else None,
        "version_count": len(versions),
        "versions": [
            {
                "version": v.version,
                "trigger": v.trigger,
                "created_by": v.created_by,
                "total_awarded": v.total_awarded,
                "total_max_marks": v.total_max_marks,
                "pdf_sha256": v.pdf_sha256,
                "pdf_download_url": f"/api/v1/sheets/{sheet.id}/annotations/pdf?version={v.version}",
                "created_at": v.created_at.isoformat() if v.created_at else None,
            }
            for v in versions
        ],
        "question_history": question_history,
        "audit_events": [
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
            for a in audit_entries
        ],
    }
