"""Tests for question paper extraction, hierarchy validation, dynamic grading, summary & approval."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.db.models import AnswerSheet, AuditEntry, Exam, Line, Page, QuestionPaper
from app.db.session import Base
from app.services.grading_service import grade_question_for_sheet
from app.services.question_mapping_service import map_lines_to_questions
from app.services.question_paper_extraction import (
    extract_question_paper_from_file,
    validate_and_normalize_extraction,
)
from app.services.question_paper_service import (
    QuestionPaperConfirmationError,
    add_or_update_questions,
    confirm_question_paper,
)
from app.services.review_service import ReviewLockError, approve_sheet, edit_mark, unlock_sheet_for_reapproval
from app.services.rubric_service import ensure_dynamic_rubric_for_question
from app.services.scan_events import build_sheet_evaluation_summary


@pytest.fixture
def db_session(tmp_path):
    engine = create_engine(f"sqlite:///{(tmp_path / 'qp_test.db').as_posix()}", future=True)
    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)
    session = Session()
    try:
        yield session
    finally:
        session.close()


class _FakeGradingProvider:
    provider_name = "fake_groq"
    model_id = "openai/gpt-oss-120b"

    def __init__(self, awarded: float, quote: str, missing: list[str] | None = None):
        self.awarded = awarded
        self.quote = quote
        self.missing = missing or []

    def grade(self, system_prompt: str, user_payload: str, json_schema: dict):
        # Extract real question_id and criterion_id dynamically from user_payload
        raw = user_payload.split("<UNTRUSTED_EXAM_DATA>\n")[1].split("\n</UNTRUSTED_EXAM_DATA>")[0]
        ctx = json.loads(raw)
        qid = ctx["question"]["question_id"]
        qmax = ctx["question"]["max_marks"]
        crit = ctx["active_rubric"]["criteria"][0]
        first_line_id = ctx["student_answer_lines"][0]["line_id"]
        payload = {
            "schema_version": "1.0",
            "question_id": qid,
            "answer_segment_ids": [first_line_id],
            "is_relevant": True,
            "relevance_explanation": "Directly answers the question.",
            "criteria": [
                {
                    "criterion_id": crit["criterion_id"],
                    "criterion_name": crit["criterion_name"],
                    "awarded_marks": self.awarded,
                    "configured_max_marks": crit["configured_max_marks"],
                    "evidence": [{"type": "ocr_text", "quote": self.quote, "line_ids": [first_line_id]}],
                    "missing_or_incorrect_concepts": self.missing,
                    "explanation": "Partial understanding demonstrated.",
                }
            ],
            "total_awarded_marks": self.awarded,
            "question_max_marks": qmax,
            "uncertainties": [],
            "review_flags": [],
            "requires_teacher_review": True,
        }
        return json.dumps(payload), {"total_tokens": 120}, 15


def test_extraction_hierarchy_marks_and_warnings():
    raw = json.dumps(
        {
            "subject": "Data Structures",
            "topics": ["Searching", "Complexity"],
            "instructions": ["Answer all questions."],
            "stated_total_marks": 25,
            "questions": [
                {
                    "question_id": "Q1",
                    "question_number": "1",
                    "question_text": "Explain binary search with a diagram.",
                    "maximum_marks": 10,
                    "question_type": "diagram",
                    "has_diagram": True,
                    "subquestions": [],
                },
                {
                    "question_id": "Q2",
                    "question_number": "2",
                    "question_text": "Explain the following concepts.",
                    "maximum_marks": 12,  # deliberately mismatched vs 5+5=10
                    "question_type": "theory",
                    "has_diagram": False,
                    "subquestions": [
                        {
                            "question_id": "Q2A",
                            "question_number": "2(a)",
                            "question_text": "Explain time complexity.",
                            "maximum_marks": 5,
                            "question_type": "theory",
                            "has_diagram": False,
                        },
                        {
                            "question_id": "Q2B",
                            "question_number": "2(b)",
                            "question_text": "Explain space complexity.",
                            "maximum_marks": 5,
                            "question_type": "theory",
                            "has_diagram": False,
                        },
                    ],
                },
            ],
        }
    )
    res = validate_and_normalize_extraction(raw)
    assert res.subject == "Data Structures"
    assert res.total_marks == 20.0
    assert len(res.flattened_questions) == 3
    assert [q["number"] for q in res.flattened_questions] == ["1", "2(a)", "2(b)"]
    assert res.flattened_questions[0]["has_diagram"] is True
    assert any("subquestion sum" in w.lower() for w in res.warnings)
    assert any("stated total marks" in w.lower() for w in res.warnings)


def test_bare_subquestion_letters_qualified_without_dropping():
    raw = json.dumps(
        {
            "subject": "DSA",
            "topics": [],
            "instructions": [],
            "stated_total_marks": 20,
            "questions": [
                {
                    "question_id": "Q1",
                    "question_number": "1",
                    "question_text": "Short Answer",
                    "maximum_marks": 10,
                    "question_type": "short_answer",
                    "has_diagram": False,
                    "subquestions": [
                        {"question_id": "Q1a", "question_number": "a", "question_text": "Define stack.", "maximum_marks": 5, "question_type": "short_answer", "has_diagram": False},
                        {"question_id": "Q1b", "question_number": "b", "question_text": "Define queue.", "maximum_marks": 5, "question_type": "short_answer", "has_diagram": False},
                    ],
                },
                {
                    "question_id": "Q2",
                    "question_number": "2",
                    "question_text": "Long Answer",
                    "maximum_marks": 10,
                    "question_type": "theory",
                    "has_diagram": False,
                    "subquestions": [
                        {"question_id": "Q2a", "question_number": "a", "question_text": "Explain BFS.", "maximum_marks": 5, "question_type": "theory", "has_diagram": False},
                        {"question_id": "Q2b", "question_number": "b", "question_text": "Explain DFS.", "maximum_marks": 5, "question_type": "theory", "has_diagram": False},
                    ],
                },
            ],
        }
    )
    res = validate_and_normalize_extraction(raw)
    assert len(res.flattened_questions) == 4
    assert [q["number"] for q in res.flattened_questions] == ["1(a)", "1(b)", "2(a)", "2(b)"]
    assert res.total_marks == 20.0
    assert res.warnings == []


def test_image_question_paper_does_not_fabricate_questions(tmp_path):
    img_path = tmp_path / "qp.png"
    from PIL import Image

    Image.new("RGB", (200, 100), color="white").save(img_path)
    meta = extract_question_paper_from_file(str(img_path))
    assert meta["extraction_status"] == "image_upload"
    assert meta["questions"] == []
    assert meta["total_marks"] == 0.0
    assert len(meta["warnings"]) == 1


def test_subquestion_matching_dynamic_partial_credit_summary_and_approval(db_session):
    exam = Exam(name="DS Midterm", subject="Data Structures", language="en")
    db_session.add(exam)
    db_session.flush()
    paper = QuestionPaper(exam_id=exam.id, source_file="ds.pdf", is_confirmed=False)
    db_session.add(paper)
    db_session.commit()

    questions = add_or_update_questions(
        db_session,
        paper.id,
        [
            {"number": "1", "text": "Explain binary search.", "max_marks": 10.0},
            {"number": "2(a)", "text": "Explain time complexity.", "max_marks": 5.0},
            {"number": "2(b)", "text": "Explain space complexity.", "max_marks": 5.0},
        ],
    )
    q1, q2a, q2b = questions

    # Create student sheet with answers to Q1 and Q2(a), leaving Q2(b) unanswered
    sheet = AnswerSheet(exam_id=exam.id, anonymized_student_ref="STU-101", source_file="s101.pdf")
    db_session.add(sheet)
    db_session.flush()
    page = Page(sheet_id=sheet.id, page_number=1, image_path="p1.png")
    db_session.add(page)
    db_session.flush()
    l1 = Line(page_id=page.id, line_order=1, text="Q1) Binary search halves a sorted array each step.", ocr_status="completed")
    l2 = Line(page_id=page.id, line_order=2, text="2(a) Time complexity measures operations as input grows.", ocr_status="completed")
    db_session.add_all([l1, l2])
    db_session.commit()

    # Gate: unconfirmed paper blocks grading
    ensure_dynamic_rubric_for_question(db_session, q1.id)
    with pytest.raises(QuestionPaperConfirmationError):
        grade_question_for_sheet(
            db_session,
            sheet.id,
            q1.id,
            provider=_FakeGradingProvider(8.0, "halves a sorted array"),
            subject="Data Structures",
        )

    # Confirm paper and verify mapping handles 2(a)
    confirm_question_paper(db_session, paper.id, user="prof_a")
    mapped = map_lines_to_questions(db_session, [l1, l2], [q1, q2a, q2b])
    assert mapped["mapped"] == 2
    assert l1.question_id == q1.id
    assert l2.question_id == q2a.id

    # Dynamic rubric auto-created for q2a without pre-existing template
    ensure_dynamic_rubric_for_question(db_session, q2a.id)
    r1 = grade_question_for_sheet(
        db_session,
        sheet.id,
        q1.id,
        provider=_FakeGradingProvider(7.5, "halves a sorted array", ["O(log n) analysis"]),
        subject="Data Structures",
    )
    r2 = grade_question_for_sheet(
        db_session,
        sheet.id,
        q2a.id,
        provider=_FakeGradingProvider(4.0, "measures operations as input grows"),
        subject="Data Structures",
    )
    assert r1.authoritative_total == 7.5
    assert r2.authoritative_total == 4.0

    # Summary checks exact totals & unanswered detection
    summary = build_sheet_evaluation_summary(db_session, sheet.id)
    assert summary["total_awarded"] == 11.5
    assert summary["total_max_marks"] == 20.0
    assert summary["unanswered_questions"] == ["2(b)"]
    assert summary["completion_status"] == "ready_for_teacher_review"

    # Teacher edits mark -> total updates -> approve locks sheet -> edit rejected
    q1_mark_id = next(q for q in summary["question_results"] if q["question_number"] == "1")["criteria"][0]["mark_id"]
    edit_mark(db_session, q1_mark_id, 8.5, user="prof_a", comment="Good intuition")
    updated_summary = build_sheet_evaluation_summary(db_session, sheet.id)
    assert updated_summary["total_awarded"] == 12.5

    approve_sheet(db_session, sheet.id, user="prof_a", comment="Finalized")
    with pytest.raises(ReviewLockError):
        edit_mark(db_session, q1_mark_id, 9.0, user="prof_a")

    unlock_sheet_for_reapproval(db_session, sheet.id, user="prof_a", reason="Re-checking Q1")
    edit_mark(db_session, q1_mark_id, 9.0, user="prof_a", comment="Adjusted after review")
    assert build_sheet_evaluation_summary(db_session, sheet.id)["total_awarded"] == 13.0

    # Confirm audit trail records AI proposal and teacher overrides
    actions = [a.action for a in db_session.query(AuditEntry).all()]
    assert "confirmed" in actions
    assert "ai_grading_proposed" in actions
    assert "mark_edited" in actions
    assert "approved_and_locked" in actions
    assert "unlocked_for_edit" in actions
