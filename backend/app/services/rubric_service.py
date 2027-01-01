"""Rubric creation and strict maximum-mark validation (§6.2, F10)."""
from __future__ import annotations

import json
import math

from sqlalchemy.orm import Session

from app.db.models import AuditEntry, Criterion, Question, Rubric


class RubricValidationError(ValueError):
    """Raised when criterion maxima do not equal the question's maximum marks."""


def create_rubric_version(
    db: Session,
    question_id: str,
    criteria_data: list[dict],
    user: str = "coordinator",
    reference_answer: str | None = None,
    reference_source: str | None = None,
) -> Rubric:
    question = db.get(Question, question_id)
    if question is None:
        raise RubricValidationError(f"Question '{question_id}' not found.")
    if not criteria_data:
        raise RubricValidationError("Rubric must define at least one criterion.")

    total_max = 0.0
    for item in criteria_data:
        max_marks = float(item["max_marks"])
        if max_marks <= 0 or math.isnan(max_marks) or math.isinf(max_marks):
            raise RubricValidationError(
                f"Criterion '{item.get('name', '')}' must have positive finite max_marks."
            )
        total_max += max_marks

    if not math.isclose(total_max, float(question.max_marks), abs_tol=1e-6):
        raise RubricValidationError(
            f"Sum of criterion max_marks ({total_max}) must equal question max_marks ({question.max_marks})."
        )

    # Deactivate prior versions for this question
    next_version = 1
    for existing in question.rubrics:
        if existing.is_active:
            existing.is_active = False
        next_version = max(next_version, existing.version + 1)

    rubric = Rubric(
        question_id=question.id,
        version=next_version,
        is_active=True,
        reference_answer=reference_answer,
        reference_source=reference_source,
    )
    db.add(rubric)
    db.flush()

    for item in criteria_data:
        criterion = Criterion(
            rubric_id=rubric.id,
            name=item["name"].strip(),
            description=item.get("description", "").strip(),
            max_marks=float(item["max_marks"]),
            expected_concepts_json=json.dumps(item.get("expected_concepts", [])),
        )
        db.add(criterion)

    db.add(
        AuditEntry(
            entity="rubric",
            entity_id=rubric.id,
            action="created",
            user=user,
            new_value_json=json.dumps(
                {
                    "question_id": question.id,
                    "version": next_version,
                    "total_max_marks": total_max,
                    "criteria_count": len(criteria_data),
                }
            ),
        )
    )
    db.commit()
    db.refresh(rubric)
    return rubric


def ensure_dynamic_rubric_for_question(
    db: Session,
    question_id: str,
    user: str = "system:dynamic_eval",
) -> Rubric:
    """Return active rubric for a question, or create a dynamic rubric matching question.max_marks."""
    existing = (
        db.query(Rubric)
        .filter(Rubric.question_id == question_id, Rubric.is_active.is_(True))
        .first()
    )
    if existing is not None and existing.criteria:
        return existing

    question = db.get(Question, question_id)
    if question is None:
        raise RubricValidationError(f"Question '{question_id}' not found.")

    return create_rubric_version(
        db,
        question_id=question.id,
        criteria_data=[
            {
                "name": "Dynamic Answer Evaluation",
                "description": (
                    "Evaluate conceptual correctness, completeness, explanation quality, "
                    "steps/calculations, and diagram relevance directly against the actual "
                    "question text and award partial marks where partial understanding is shown."
                ),
                "max_marks": float(question.max_marks),
                "expected_concepts": [],
            }
        ],
        user=user,
        reference_source="dynamic_llm_question_aware",
    )
