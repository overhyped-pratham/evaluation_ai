"""Question paper management and mandatory teacher confirmation gate (F14–F16)."""
from __future__ import annotations

import json
from datetime import datetime, timezone

from sqlalchemy.orm import Session

from app.db.models import AuditEntry, Question, QuestionPaper


class QuestionPaperConfirmationError(PermissionError):
    """Raised when grading is attempted before a question paper is confirmed."""


def add_or_update_questions(
    db: Session,
    paper_id: str,
    questions_data: list[dict],
    user: str = "teacher",
    replace_missing: bool = False,
) -> list[Question]:
    paper = db.get(QuestionPaper, paper_id)
    if paper is None:
        raise ValueError(f"QuestionPaper '{paper_id}' not found.")

    # Any edit after confirmation invalidates confirmation until re-confirmed.
    was_confirmed = paper.is_confirmed
    if was_confirmed:
        paper.is_confirmed = False
        paper.confirmed_at = None
        paper.status = "edited_requires_reconfirmation"

    existing_by_number = {q.number: q for q in paper.questions}
    keep_numbers: set[str] = set()
    updated: list[Question] = []
    for item in questions_data:
        number = str(item["number"]).strip()
        if not number:
            raise ValueError("Question number cannot be empty.")
        max_marks = float(item["max_marks"])
        if max_marks <= 0:
            raise ValueError(f"Question {number} max_marks must be positive.")
        keep_numbers.add(number)

        if number in existing_by_number:
            q = existing_by_number[number]
            q.text = item["text"].strip()
            q.max_marks = max_marks
            q.sub_parts_json = json.dumps(item.get("sub_parts", []))
            q.has_diagram = bool(item.get("has_diagram", False))
        else:
            q = Question(
                paper_id=paper.id,
                number=number,
                text=item["text"].strip(),
                sub_parts_json=json.dumps(item.get("sub_parts", [])),
                max_marks=max_marks,
                has_diagram=bool(item.get("has_diagram", False)),
            )
            db.add(q)
        updated.append(q)

    if replace_missing:
        for num, q in list(existing_by_number.items()):
            if num not in keep_numbers:
                db.delete(q)

    db.add(
        AuditEntry(
            entity="question_paper",
            entity_id=paper.id,
            action="questions_updated",
            user=user,
            old_value_json=json.dumps({"is_confirmed": was_confirmed}),
            new_value_json=json.dumps({"question_count": len(updated), "is_confirmed": paper.is_confirmed}),
        )
    )
    db.commit()
    for q in updated:
        db.refresh(q)
    return updated


def confirm_question_paper(db: Session, paper_id: str, user: str) -> QuestionPaper:
    paper = db.get(QuestionPaper, paper_id)
    if paper is None:
        raise ValueError(f"QuestionPaper '{paper_id}' not found.")
    question_count = db.query(Question).filter(Question.paper_id == paper.id).count()
    if question_count == 0:
        raise ValueError("Cannot confirm a question paper with zero questions.")

    paper.is_confirmed = True
    paper.confirmed_at = datetime.now(timezone.utc)
    paper.confirmed_by = user
    paper.status = "confirmed"

    db.add(
        AuditEntry(
            entity="question_paper",
            entity_id=paper.id,
            action="confirmed",
            user=user,
            old_value_json=json.dumps({"is_confirmed": False}),
            new_value_json=json.dumps({"is_confirmed": True, "question_count": question_count}),
        )
    )
    db.commit()
    db.refresh(paper)
    return paper


def ensure_paper_confirmed(paper: QuestionPaper) -> None:
    """Enforce F16: grading is disabled until teacher confirms the question paper."""
    if not paper.is_confirmed:
        raise QuestionPaperConfirmationError(
            "Question paper must be confirmed by a teacher before grading can run."
        )
