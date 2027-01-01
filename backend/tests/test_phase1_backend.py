"""Phase 1 backend acceptance tests (Appendix A11).

Uses an isolated temporary SQLite database and fake GradingProvider (never called live in unit tests).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

# Ensure backend/ is on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.db.models import AnswerSheet, AuditEntry, Exam, Line, Mark, OcrJob, Page, QuestionPaper
from app.db.session import Base
from app.services.document_service import DocumentValidationError, sanitize_filename, validate_upload
from app.services.export_service import export_exam_csv
from app.services.grading_service import (
    GradingValidationError,
    grade_question_for_sheet,
    validate_grading_output,
)
from app.services.ocr_service import OcrBatchImportError, detect_and_crop_lines, import_kaggle_ocr_results
from app.services.question_mapping_service import map_lines_to_questions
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
from app.services.rubric_service import RubricValidationError, create_rubric_version


@pytest.fixture
def db_session(tmp_path):
    engine = create_engine(f"sqlite:///{(tmp_path / 'test.db').as_posix()}", future=True)
    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)
    session = Session()
    try:
        yield session
    finally:
        session.close()


class _FakeProvider:
    provider_name = "fake_test"
    model_id = "fake-model"

    def __init__(self, payload: dict):
        self._payload = payload

    def grade(self, system_prompt: str, user_payload: str, json_schema: dict):
        return json.dumps(self._payload), {"total_tokens": 100}, 12


def _setup_exam_with_rubric(db_session):
    exam = Exam(name="Midterm", subject="Physics", language="en")
    db_session.add(exam)
    db_session.flush()
    paper = QuestionPaper(exam_id=exam.id, source_file="paper.pdf", is_confirmed=False)
    db_session.add(paper)
    db_session.commit()

    questions = add_or_update_questions(
        db_session,
        paper.id,
        [{"number": "1", "text": "State Ohm's law and explain its formula.", "max_marks": 5.0}],
    )
    q1 = questions[0]
    rubric = create_rubric_version(
        db_session,
        q1.id,
        [
            {"name": "Concept", "description": "Core law statement", "max_marks": 3.0},
            {"name": "Formula", "description": "Mathematical expression", "max_marks": 2.0},
        ],
    )
    sheet = AnswerSheet(exam_id=exam.id, anonymized_student_ref="STU-001", source_file="s1.pdf")
    db_session.add(sheet)
    db_session.flush()
    page = Page(sheet_id=sheet.id, page_number=1, image_path="p1.png")
    db_session.add(page)
    db_session.flush()
    ln1 = Line(
        page_id=page.id,
        line_order=1,
        text="Q1) Voltage equals current multiplied by resistance.",
        ocr_status="completed",
    )
    ln2 = Line(
        page_id=page.id,
        line_order=2,
        text="V = I * R",
        ocr_status="completed",
    )
    db_session.add_all([ln1, ln2])
    db_session.commit()
    return exam, paper, q1, rubric, sheet, page, [ln1, ln2]


def test_upload_validation_and_sanitization():
    assert validate_upload("exam_paper.pdf", 1024) == "exam_paper.pdf"
    assert sanitize_filename("../../secret.png") == "secret.png"
    with pytest.raises(DocumentValidationError):
        validate_upload("malware.exe", 100)
    with pytest.raises(DocumentValidationError):
        validate_upload("empty.pdf", 0)


def test_rubric_maxima_must_equal_question_max(db_session):
    exam = Exam(name="Quiz", subject="Science", language="en")
    db_session.add(exam)
    db_session.flush()
    paper = QuestionPaper(exam_id=exam.id, source_file="q.pdf")
    db_session.add(paper)
    db_session.commit()
    q = add_or_update_questions(db_session, paper.id, [{"number": "1", "text": "Define force.", "max_marks": 5}])[0]

    with pytest.raises(RubricValidationError):
        create_rubric_version(db_session, q.id, [{"name": "Def", "max_marks": 3}])


def test_confirmation_gate_blocks_grading_until_confirmed(db_session):
    exam, paper, q1, rubric, sheet, page, lines = _setup_exam_with_rubric(db_session)
    map_lines_to_questions(db_session, lines, [q1])

    with pytest.raises(QuestionPaperConfirmationError):
        grade_question_for_sheet(db_session, sheet.id, q1.id, provider=_FakeProvider({}))

    confirm_question_paper(db_session, paper.id, user="teacher_a")
    assert paper.is_confirmed is True


def test_question_mapping_marks_ambiguous_lines_unresolved(db_session):
    exam, paper, q1, rubric, sheet, page, lines = _setup_exam_with_rubric(db_session)
    orphan = Line(page_id=page.id, line_order=0, text="Some header text without marker", ocr_status="completed")
    db_session.add(orphan)
    db_session.commit()

    stats = map_lines_to_questions(db_session, [orphan] + lines, [q1])
    assert stats["unresolved"] == 1
    assert stats["mapped"] == 2
    assert orphan.mapping_status == "unresolved"
    assert orphan.needs_review is True


def test_question_mapping_supports_roman_subparts_without_false_matches(db_session):
    exam = Exam(name="English", subject="English", language="en")
    db_session.add(exam)
    db_session.flush()
    paper = QuestionPaper(exam_id=exam.id, source_file="eng.pdf", is_confirmed=True)
    db_session.add(paper)
    db_session.commit()

    questions = add_or_update_questions(
        db_session,
        paper.id,
        [
            {"number": "1(i)", "text": "Part i", "max_marks": 1.0},
            {"number": "1(ii)", "text": "Part ii", "max_marks": 1.0},
        ],
    )
    sheet = AnswerSheet(exam_id=exam.id, anonymized_student_ref="STU-R", source_file="s.png")
    db_session.add(sheet)
    db_session.flush()
    page = Page(sheet_id=sheet.id, page_number=1, image_path="p1.png")
    db_session.add(page)
    db_session.flush()

    ln0 = Line(page_id=page.id, line_order=1, text="(1) Section-A", ocr_status="completed")
    ln1 = Line(page_id=page.id, line_order=2, text="(i) Option D", ocr_status="completed")
    ln2 = Line(page_id=page.id, line_order=3, text="I think this continues part i", ocr_status="completed")
    ln3 = Line(page_id=page.id, line_order=4, text="(ii) Option B", ocr_status="completed")
    db_session.add_all([ln0, ln1, ln2, ln3])
    db_session.commit()

    stats = map_lines_to_questions(db_session, [ln0, ln1, ln2, ln3], questions)
    assert stats == {"mapped": 3, "unresolved": 1}
    assert ln0.mapping_status == "unresolved"
    assert ln1.question_id == questions[0].id
    assert ln2.question_id == questions[0].id
    assert ln2.mapping_status == "mapped_by_continuation"
    assert ln3.question_id == questions[1].id


def test_grading_validation_recalculates_total_and_flags_bad_evidence(db_session):
    exam, paper, q1, rubric, sheet, page, lines = _setup_exam_with_rubric(db_session)
    confirm_question_paper(db_session, paper.id, user="teacher")
    map_lines_to_questions(db_session, lines, [q1])
    c_concept, c_formula = list(rubric.criteria)

    # Hallucinated quote + wrong model total (model says 1.0, real sum is 4.0)
    bad_ev_payload = {
        "schema_version": "1.0",
        "question_id": q1.id,
        "answer_segment_ids": [lines[0].id],
        "is_relevant": True,
        "relevance_explanation": "Relevant.",
        "criteria": [
            {
                "criterion_id": c_concept.id,
                "criterion_name": c_concept.name,
                "awarded_marks": 2.0,
                "configured_max_marks": 3.0,
                "evidence": [{"type": "ocr_text", "quote": "this quote does not exist", "line_ids": [lines[0].id]}],
                "missing_or_incorrect_concepts": [],
                "explanation": "Mostly right.",
            },
            {
                "criterion_id": c_formula.id,
                "criterion_name": c_formula.name,
                "awarded_marks": 2.0,
                "configured_max_marks": 2.0,
                "evidence": [{"type": "ocr_text", "quote": "V = I * R", "line_ids": [lines[1].id]}],
                "missing_or_incorrect_concepts": [],
                "explanation": "Exact formula.",
            },
        ],
        "total_awarded_marks": 1.0,
        "question_max_marks": 5.0,
        "uncertainties": [],
        "review_flags": [],
        "requires_teacher_review": True,
    }
    validated = grade_question_for_sheet(db_session, sheet.id, q1.id, provider=_FakeProvider(bad_ev_payload))
    assert validated.authoritative_total == 4.0
    assert "evidence_validation_failed" in validated.review_flags
    assert validated.validation_status == "needs_review"

    # Unknown criterion must be rejected outright
    bad_crit_payload = json.loads(json.dumps(bad_ev_payload))
    bad_crit_payload["criteria"][0]["criterion_id"] = "invented_criterion"
    with pytest.raises(GradingValidationError):
        validate_grading_output(json.dumps(bad_crit_payload), q1, list(rubric.criteria), lines)

    # Mark above configured max must be rejected outright
    over_max_payload = json.loads(json.dumps(bad_ev_payload))
    over_max_payload["criteria"][0]["awarded_marks"] = 99.0
    with pytest.raises(GradingValidationError):
        validate_grading_output(json.dumps(over_max_payload), q1, list(rubric.criteria), lines)


def test_review_lock_text_invalidation_audit_and_export(db_session):
    exam, paper, q1, rubric, sheet, page, lines = _setup_exam_with_rubric(db_session)
    confirm_question_paper(db_session, paper.id, user="teacher")
    map_lines_to_questions(db_session, lines, [q1])
    c1, c2 = list(rubric.criteria)

    payload = {
        "schema_version": "1.0",
        "question_id": q1.id,
        "answer_segment_ids": [lines[0].id],
        "is_relevant": True,
        "relevance_explanation": "Relevant.",
        "criteria": [
            {
                "criterion_id": c1.id,
                "criterion_name": c1.name,
                "awarded_marks": 2.5,
                "configured_max_marks": 3.0,
                "evidence": [{"type": "ocr_text", "quote": "Voltage equals current", "line_ids": [lines[0].id]}],
                "missing_or_incorrect_concepts": [],
                "explanation": "Good.",
            },
            {
                "criterion_id": c2.id,
                "criterion_name": c2.name,
                "awarded_marks": 2.0,
                "configured_max_marks": 2.0,
                "evidence": [{"type": "ocr_text", "quote": "V = I * R", "line_ids": [lines[1].id]}],
                "missing_or_incorrect_concepts": [],
                "explanation": "Correct.",
            },
        ],
        "total_awarded_marks": 4.5,
        "question_max_marks": 5.0,
        "uncertainties": [],
        "review_flags": [],
        "requires_teacher_review": True,
    }
    grade_question_for_sheet(db_session, sheet.id, q1.id, provider=_FakeProvider(payload))
    mark = db_session.query(Mark).filter(Mark.criterion_id == c1.id).first()
    edit_mark(db_session, mark.id, 3.0, user="teacher_a", comment="Full credit.")

    # Approve locks sheet
    approve_sheet(db_session, sheet.id, user="teacher_a")
    with pytest.raises(ReviewLockError):
        edit_mark(db_session, mark.id, 2.0, user="teacher_a")

    # Export CSV matches authoritative total (3.0 + 2.0 = 5.0)
    csv_text = export_exam_csv(db_session, exam.id).decode("utf-8")
    assert "STU-001" in csv_text
    assert "5.0" in csv_text

    # Unlock + OCR text edit invalidates marks and requires re-grade before approval
    unlock_sheet_for_reapproval(db_session, sheet.id, user="teacher_a", reason="OCR typo")
    edit_ocr_line_text(db_session, lines[0].id, "Q1) Voltage equals current times resistance.", user="teacher_a")
    db_session.refresh(mark)
    assert mark.status == "stale_regrade_required"
    with pytest.raises(ValueError):
        approve_sheet(db_session, sheet.id, user="teacher_a")

    assert db_session.query(AuditEntry).count() >= 5


def test_kaggle_ocr_import_validation_and_idempotency(db_session):
    exam, paper, q1, rubric, sheet, page, lines = _setup_exam_with_rubric(db_session)
    job = OcrJob(
        exam_id=exam.id,
        status="prepared_for_kaggle",
        expected_line_ids_json=json.dumps([lines[0].id, lines[1].id]),
    )
    db_session.add(job)
    db_session.commit()

    # Wrong job ID rejected
    bad_job = json.dumps(
        {
            "schema_version": "1.0",
            "job_id": "wrong_job",
            "status": "completed",
            "model_id": "microsoft/trocr-base-handwritten",
            "model_revision": "abc123",
            "results": [],
        }
    ).encode("utf-8")
    with pytest.raises(OcrBatchImportError):
        import_kaggle_ocr_results(db_session, job.id, bad_job)

    # Valid partial failure payload with confidence=null
    good_partial = json.dumps(
        {
            "schema_version": "1.0",
            "job_id": job.id,
            "status": "completed_with_errors",
            "model_id": "microsoft/trocr-base-handwritten",
            "model_revision": "abc123",
            "results": [
                {
                    "sheet_id": sheet.id,
                    "page_id": page.id,
                    "line_id": lines[0].id,
                    "line_order": 1,
                    "text": "Q1) Ohm law text",
                    "confidence": None,
                    "status": "success",
                    "error": None,
                }
            ],
        }
    ).encode("utf-8")

    res1 = import_kaggle_ocr_results(db_session, job.id, good_partial)
    assert res1["status"] == "partially_completed"
    assert res1["succeeded"] == 1
    assert res1["missing_line_ids"] == [lines[1].id]

    # Idempotent repeat import produces identical state
    res2 = import_kaggle_ocr_results(db_session, job.id, good_partial)
    assert res2 == res1


def test_detect_and_crop_lines_preserves_solid_bands(tmp_path):
    from PIL import Image, ImageDraw

    img = Image.new("L", (900, 300), 255)
    draw = ImageDraw.Draw(img)
    draw.rectangle((40, 60, 760, 95), fill=0)
    draw.rectangle((40, 140, 680, 175), fill=0)
    page_path = tmp_path / "solid.png"
    img.save(page_path)

    lines = detect_and_crop_lines(page_path, tmp_path / "crops", "solid")
    assert len(lines) == 2
    assert lines[0].bbox[1] < 70 and lines[1].bbox[1] > 120


def test_detect_and_crop_lines_ruled_sheet_and_valley_split(tmp_path):
    import cv2
    import numpy as np

    h, w = 800, 1200
    canvas = np.full((h, w), 255, dtype=np.uint8)

    # Vertical double margin lines + gently bowed horizontal ruled lines
    cv2.line(canvas, (140, 20), (140, h - 20), 0, 2)
    cv2.line(canvas, (150, 20), (150, h - 20), 0, 2)
    for base_y in (180, 290, 400, 510):
        pts = np.array(
            [[x, int(base_y + 8 * np.sin(np.pi * x / w))] for x in range(20, w - 20, 40)],
            dtype=np.int32,
        )
        cv2.polylines(canvas, [pts], isClosed=False, color=0, thickness=2)

    # Dot-matrix perforation row (must be filtered out)
    for x in range(600, 1100, 45):
        cv2.circle(canvas, (x, 60), 4, 0, -1)

    # Two handwritten-like text bands across ruled lines, bridged by a narrow descender
    for x in range(200, 960, 24):
        cv2.rectangle(canvas, (x, 225), (x + 14, 268), 0, -1)
    for x in range(200, 940, 24):
        cv2.rectangle(canvas, (x, 335), (x + 14, 378), 0, -1)
    # Descender bridge connecting line 1 and line 2
    cv2.line(canvas, (450, 265), (446, 340), 0, 3)

    page_path = tmp_path / "ruled.png"
    cv2.imwrite(str(page_path), canvas)

    lines = detect_and_crop_lines(page_path, tmp_path / "ruled_crops", "ruled")
    assert len(lines) == 2
    assert lines[0].bbox[3] < 335
    assert lines[1].bbox[1] > 268
    assert all(ln.crop_path.exists() for ln in lines)
