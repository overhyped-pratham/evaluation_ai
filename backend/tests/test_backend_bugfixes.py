"""Regression tests for backend bug fixes."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.db.models import AnswerSheet, Exam, Line, Mark, OcrJob, Page, QuestionPaper
from app.db.session import Base
from app.services.anomaly_detector import scan_exam_anomalies
from app.services.document_service import DocumentValidationError, save_uploaded_file
from app.services.export_service import _select_active_question_paper
from app.services.grading_service import grade_question_for_sheet
from app.services.local_trocr_runner import run_local_trocr_for_job
from app.services.ocr_service import import_kaggle_ocr_results
from app.services.question_mapping_service import _extract_marker_candidate, map_lines_to_questions
from app.services.question_paper_service import add_or_update_questions, confirm_question_paper
from app.services.review_service import ReviewLockError, approve_sheet, edit_mark, unlock_sheet_for_reapproval
from app.services.rubric_service import create_rubric_version
from app.services.scan_events import build_sheet_evaluation_summary, publish_sheet_event, subscribe_sheet_events


@pytest.fixture
def db_session(tmp_path):
    engine = create_engine(f"sqlite:///{(tmp_path / 'regression.db').as_posix()}", future=True)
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


def _setup_sheet(db_session):
    exam = Exam(name="Midterm", subject="Physics", language="en")
    db_session.add(exam)
    db_session.flush()
    paper = QuestionPaper(exam_id=exam.id, source_file="paper.pdf", is_confirmed=False)
    db_session.add(paper)
    db_session.commit()
    questions = add_or_update_questions(
        db_session,
        paper.id,
        [{"number": "1", "text": "State Ohm's law.", "max_marks": 5.0}],
    )
    q1 = questions[0]
    rubric = create_rubric_version(
        db_session,
        q1.id,
        [{"name": "Concept", "description": "Core law statement", "max_marks": 5.0}],
    )
    sheet = AnswerSheet(exam_id=exam.id, anonymized_student_ref="STU-001", source_file="s1.pdf")
    db_session.add(sheet)
    db_session.flush()
    page = Page(sheet_id=sheet.id, page_number=1, image_path="p1.png")
    db_session.add(page)
    db_session.flush()
    line = Line(
        page_id=page.id,
        line_order=1,
        text="Q1) Voltage equals current multiplied by resistance.",
        ocr_status="completed",
    )
    db_session.add(line)
    db_session.commit()
    confirm_question_paper(db_session, paper.id, user="teacher")
    map_lines_to_questions(db_session, [line], [q1])
    return exam, paper, q1, rubric, sheet, page, line


def _valid_payload(q1, rubric, line):
    c = rubric.criteria[0]
    return {
        "schema_version": "1.0",
        "question_id": q1.id,
        "answer_segment_ids": [line.id],
        "is_relevant": True,
        "relevance_explanation": "Relevant.",
        "criteria": [
            {
                "criterion_id": c.id,
                "criterion_name": c.name,
                "awarded_marks": 4.0,
                "configured_max_marks": 5.0,
                "evidence": [{"type": "ocr_text", "quote": "Voltage equals current", "line_ids": [line.id]}],
                "missing_or_incorrect_concepts": [],
                "explanation": "Good.",
            }
        ],
        "total_awarded_marks": 4.0,
        "question_max_marks": 5.0,
        "uncertainties": [],
        "review_flags": [],
        "requires_teacher_review": True,
    }


def test_grading_refuses_locked_sheet_and_preserves_teacher_edits(db_session):
    exam, paper, q1, rubric, sheet, page, line = _setup_sheet(db_session)
    payload = _valid_payload(q1, rubric, line)
    grade_question_for_sheet(db_session, sheet.id, q1.id, provider=_FakeProvider(payload))
    mark = db_session.query(Mark).filter(Mark.sheet_id == sheet.id).first()
    edit_mark(db_session, mark.id, 3.0, user="teacher")

    with pytest.raises(ReviewLockError):
        grade_question_for_sheet(db_session, sheet.id, q1.id, provider=_FakeProvider(payload))

    approve_sheet(db_session, sheet.id, user="teacher")
    with pytest.raises(ReviewLockError):
        grade_question_for_sheet(db_session, sheet.id, q1.id, provider=_FakeProvider(payload))


def test_review_service_rejects_nan_and_invalid_lock_transitions(db_session):
    exam, paper, q1, rubric, sheet, page, line = _setup_sheet(db_session)
    with pytest.raises(ValueError):
        approve_sheet(db_session, sheet.id, user="teacher")
    with pytest.raises(ValueError):
        unlock_sheet_for_reapproval(db_session, sheet.id, user="teacher", reason="Not locked")

    grade_question_for_sheet(
        db_session, sheet.id, q1.id, provider=_FakeProvider(_valid_payload(q1, rubric, line))
    )
    mark = db_session.query(Mark).filter(Mark.sheet_id == sheet.id).first()
    with pytest.raises(ValueError):
        edit_mark(db_session, mark.id, math.nan, user="teacher")
    with pytest.raises(ValueError):
        edit_mark(db_session, mark.id, math.inf, user="teacher")

    approve_sheet(db_session, sheet.id, user="teacher")
    with pytest.raises(ValueError):
        approve_sheet(db_session, sheet.id, user="teacher")


def test_question_paper_upsert_rejects_duplicates_and_nonfinite_marks(db_session):
    exam = Exam(name="Midterm", subject="Physics", language="en")
    db_session.add(exam)
    db_session.flush()
    paper = QuestionPaper(exam_id=exam.id, source_file="paper.pdf", is_confirmed=False)
    db_session.add(paper)
    db_session.commit()

    with pytest.raises(ValueError):
        add_or_update_questions(
            db_session,
            paper.id,
            [
                {"number": "1", "text": "A", "max_marks": 5.0},
                {"number": "1", "text": "B", "max_marks": 5.0},
            ],
        )
    with pytest.raises(ValueError):
        add_or_update_questions(
            db_session,
            paper.id,
            [{"number": "1", "text": "A", "max_marks": float("inf")}],
        )
    assert db_session.query(QuestionPaper).filter(QuestionPaper.id == paper.id).one().is_confirmed is False


def test_mapping_fixes_multichar_ocr_digit_confusion(db_session):
    candidate, kind = _extract_marker_candidate("Q1O) Explain the concept.")
    assert kind == "arabic"
    assert candidate == "10"


def test_ocr_reimport_text_change_invalidates_marks(db_session):
    exam, paper, q1, rubric, sheet, page, line = _setup_sheet(db_session)
    grade_question_for_sheet(
        db_session, sheet.id, q1.id, provider=_FakeProvider(_valid_payload(q1, rubric, line))
    )
    mark = db_session.query(Mark).filter(Mark.sheet_id == sheet.id).first()
    assert mark.status == "ai_proposed"

    job = OcrJob(
        exam_id=exam.id,
        status="prepared_for_kaggle",
        expected_line_ids_json=json.dumps([line.id]),
    )
    db_session.add(job)
    db_session.commit()
    payload = json.dumps(
        {
            "schema_version": "1.0",
            "job_id": job.id,
            "status": "completed",
            "model_id": "microsoft/trocr-base-handwritten",
            "model_revision": "abc123",
            "results": [
                {
                    "sheet_id": sheet.id,
                    "page_id": page.id,
                    "line_id": line.id,
                    "line_order": 1,
                    "text": "Q1) Completely different OCR output.",
                    "confidence": None,
                    "status": "success",
                    "error": None,
                }
            ],
        }
    ).encode("utf-8")
    summary = import_kaggle_ocr_results(db_session, job.id, payload)
    db_session.refresh(mark)
    assert mark.status == "stale_regrade_required"
    assert summary["invalidated_mark_count"] == 1
    assert build_sheet_evaluation_summary(db_session, sheet.id)["completion_status"] != "ready_for_teacher_review"


def test_active_paper_and_anomaly_use_latest_confirmed_paper(db_session):
    exam = Exam(name="Exam", subject="Physics", language="en")
    db_session.add(exam)
    db_session.flush()
    old_paper = QuestionPaper(exam_id=exam.id, source_file="old.pdf", is_confirmed=True)
    db_session.add(old_paper)
    db_session.flush()
    new_paper = QuestionPaper(exam_id=exam.id, source_file="new.pdf", is_confirmed=True)
    db_session.add(new_paper)
    db_session.commit()
    # Force deterministic timestamps irrespective of clock resolution
    old_paper.created_at = old_paper.created_at.replace(year=2020)
    new_paper.created_at = new_paper.created_at.replace(year=2024)
    db_session.commit()

    selected, total = _select_active_question_paper(db_session, exam.id)
    assert total == 2
    assert selected is not None and selected.id == new_paper.id
    anomalies = scan_exam_anomalies(db_session, exam.id)
    assert anomalies["exam_id"] == exam.id


def test_save_uploaded_file_rejects_sibling_prefix_traversal(tmp_path, monkeypatch):
    from app.core.config import get_settings

    storage = tmp_path / "storage"
    evil = tmp_path / "storage_evil"
    storage.mkdir()
    evil.mkdir()
    settings = get_settings()
    monkeypatch.setattr(settings, "storage_dir", storage)
    with pytest.raises(DocumentValidationError):
        save_uploaded_file("../storage_evil", "sheet.png", b"x")


def test_local_runner_handles_missing_crop_path(db_session, monkeypatch):
    from app.services import local_trocr_runner

    exam = Exam(name="Exam", subject="Physics", language="en")
    db_session.add(exam)
    db_session.flush()
    sheet = AnswerSheet(exam_id=exam.id, anonymized_student_ref="STU-CROP", source_file="s.pdf")
    db_session.add(sheet)
    db_session.flush()
    page = Page(sheet_id=sheet.id, page_number=1, image_path="p1.png")
    db_session.add(page)
    db_session.flush()
    line = Line(page_id=page.id, line_order=1, text="", ocr_status="pending_kaggle_batch")
    db_session.add(line)
    db_session.flush()
    job = OcrJob(
        exam_id=exam.id,
        status="queued",
        expected_line_ids_json=json.dumps([line.id]),
    )
    db_session.add(job)
    db_session.commit()

    class _DummyModel:
        dtype = "cpu"

        def generate(self, *args, **kwargs):
            raise AssertionError("model should not run for a missing crop")

    class _DummyProcessor:
        def __call__(self, **kwargs):
            return self

    monkeypatch.setattr(
        local_trocr_runner,
        "_load_trocr",
        lambda model_id: (_DummyProcessor(), _DummyModel(), "cpu", "rev-test"),
    )

    summary = run_local_trocr_for_job(db_session, job.id, batch_size=4)
    assert summary["succeeded"] == 0
    assert summary["failed"] == 1
    assert summary["status"] == "failed"


def test_publish_sheet_event_drops_oldest_when_queue_full():
    import asyncio

    async def _run():
        loop = asyncio.get_running_loop()
        queue = subscribe_sheet_events("sheet-full", loop)
        for i in range(510):
            publish_sheet_event("sheet-full", "evt", {"i": i})
            await asyncio.sleep(0)
        assert queue.qsize() <= 500
        assert not queue.empty()

    asyncio.run(_run())
