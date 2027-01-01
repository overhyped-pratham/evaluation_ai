"""Tests for digital answer-sheet annotations, PDF generation, versioning, audit & Excel restriction."""
from __future__ import annotations

import hashlib
import io
import json
import sys
from pathlib import Path

import pytest
from openpyxl import load_workbook
from PIL import Image
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core.config import get_settings
from app.db.models import AnswerSheet, Exam, Line, Mark, ModelRun, Page, QuestionPaper
from app.db.session import Base
from app.services.annotation.audit_history import build_marking_audit_history
from app.services.annotation.pdf_generator import generate_annotated_pdf
from app.services.annotation.placement import compute_group_subtotals, compute_page_placements
from app.services.annotation.renderer import render_annotated_page
from app.services.annotation.version_manager import (
    AnnotationGenerationError,
    create_annotated_version,
    list_annotation_versions,
)
from app.services.export_service import export_exam_excel
from app.services.question_paper_service import add_or_update_questions, confirm_question_paper
from app.services.review_service import approve_sheet, edit_mark
from app.services.rubric_service import create_rubric_version


@pytest.fixture
def db_and_storage(tmp_path, monkeypatch):
    engine = create_engine(f"sqlite:///{(tmp_path / 'ann_test.db').as_posix()}", future=True)
    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)
    session = Session()
    settings = get_settings()
    storage = tmp_path / "storage"
    storage.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(settings, "storage_dir", storage)
    try:
        yield session, storage
    finally:
        session.close()


def test_placement_normalization_margins_and_collision_resolution():
    placed = compute_page_placements(
        page_id="p1",
        page_number=1,
        raw_width=1000,
        raw_height=1400,
        offset_x=100,
        offset_y=50,
        question_entries=[
            {
                "question_id": "q1",
                "question_number": "1",
                "bbox": [40, 100, 820, 260],  # left margin = (100+40)/1000 = 14%
                "awarded": 8.0,
                "ai_proposed_awarded": 8.0,
                "max_marks": 10.0,
            },
            {
                "question_id": "q2a",
                "question_number": "2(a)",
                "bbox": [40, 110, 820, 270],  # overlaps vertically -> must separate cleanly
                "awarded": 4.0,
                "ai_proposed_awarded": 4.0,
                "max_marks": 5.0,
            },
            {
                "question_id": "q2b",
                "question_number": "2(b)",
                "bbox": [0, 500, 750, 700],  # right margin = (1000 - 850)/1000 = 15%
                "awarded": 3.0,
                "ai_proposed_awarded": 3.0,
                "max_marks": 5.0,
            },
        ],
    )
    assert len(placed) == 3
    p_q1, p_q2a, p_q2b = placed
    assert p_q1.placement_side == "left_margin"
    assert p_q2a.placement_side == "left_margin"
    assert abs(p_q2a.normalized_anchor[1] - p_q1.normalized_anchor[1]) >= 0.06
    assert all(0.0 <= v <= 1.0 for a in placed for v in a.normalized_anchor)

    # Verify right_margin fallback when left margin is narrow (<9.5%)
    right_placed = compute_page_placements(
        page_id="p2",
        page_number=2,
        raw_width=1000,
        raw_height=1400,
        offset_x=20,
        offset_y=0,
        question_entries=[
            {
                "question_id": "q3",
                "question_number": "3",
                "bbox": [10, 500, 750, 700],  # left=3%, right=23%
                "awarded": 7.0,
                "ai_proposed_awarded": 7.0,
                "max_marks": 10.0,
            }
        ],
    )
    assert right_placed[0].placement_side == "right_margin"

    subtotals = compute_group_subtotals(placed)
    assert "2" in subtotals
    assert subtotals["2"]["awarded"] == 7.0
    assert subtotals["2"]["max_marks"] == 10.0


def test_renderer_preserves_original_and_generates_multipage_pdf(tmp_path):
    raw_p1 = tmp_path / "raw_p1.png"
    raw_p2 = tmp_path / "raw_p2.png"
    Image.new("RGB", (800, 1100), color="white").save(raw_p1)
    Image.new("RGB", (800, 1100), color="white").save(raw_p2)
    orig_sha = hashlib.sha256(raw_p1.read_bytes()).hexdigest()

    placed_p1 = compute_page_placements(
        page_id="p1",
        page_number=1,
        raw_width=800,
        raw_height=1100,
        offset_x=0,
        offset_y=0,
        question_entries=[
            {
                "question_id": "q1",
                "question_number": "1",
                "bbox": [120, 200, 740, 420],
                "awarded": 8.0,
                "ai_proposed_awarded": 8.0,
                "max_marks": 10.0,
            }
        ],
    )
    out_p1 = tmp_path / "marked_p1.png"
    out_p2 = tmp_path / "marked_p2.png"
    render_annotated_page(
        raw_image_path=raw_p1,
        output_path=out_p1,
        annotations=placed_p1,
        page_number=1,
        total_pages=2,
        is_summary_page=True,
        total_awarded=8.0,
        total_max_marks=10.0,
        student_ref="STU-999",
    )
    render_annotated_page(
        raw_image_path=raw_p2,
        output_path=out_p2,
        annotations=[],
        page_number=2,
        total_pages=2,
    )

    # Original image must be completely untouched
    assert hashlib.sha256(raw_p1.read_bytes()).hexdigest() == orig_sha
    assert out_p1.exists() and out_p2.exists()

    # Check annotated image actually contains red examiner ink
    marked_img = Image.open(out_p1).convert("RGB")
    assert marked_img.size == (800, 1100)
    pixels = marked_img.get_flattened_data() if hasattr(marked_img, "get_flattened_data") else marked_img.getdata()
    red_pixels = sum(1 for r, g, b in pixels if r > 150 and g < 80 and b < 80)
    assert red_pixels > 500

    # Assemble multi-page PDF and verify with pypdfium2
    pdf_out, sha = generate_annotated_pdf([out_p1, out_p2], tmp_path / "marked.pdf")
    assert pdf_out.exists() and len(sha) == 64
    import pypdfium2 as pdfium

    pdf = pdfium.PdfDocument(str(pdf_out))
    try:
        assert len(pdf) == 2
    finally:
        pdf.close()


def test_versioning_audit_history_and_excel_restriction(db_and_storage):
    db, storage = db_and_storage
    exam = Exam(name="Midterm", subject="Physics", language="en")
    db.add(exam)
    db.flush()
    paper = QuestionPaper(exam_id=exam.id, source_file="paper.pdf", is_confirmed=False)
    db.add(paper)
    db.commit()

    questions = add_or_update_questions(
        db,
        paper.id,
        [
            {"number": "1", "text": "Define velocity.", "max_marks": 10.0},
            {"number": "2(a)", "text": "Define speed.", "max_marks": 5.0},
        ],
    )
    q1, q2a = questions
    r1 = create_rubric_version(db, q1.id, [{"name": "Concept", "max_marks": 10.0}])
    r2 = create_rubric_version(db, q2a.id, [{"name": "Concept", "max_marks": 5.0}])
    confirm_question_paper(db, paper.id, user="teacher_x")

    raw_p1 = storage / "sheet_p1.png"
    Image.new("RGB", (900, 1200), color="white").save(raw_p1)
    raw_sha = hashlib.sha256(raw_p1.read_bytes()).hexdigest()

    sheet = AnswerSheet(exam_id=exam.id, anonymized_student_ref="STU-042", source_file=str(raw_p1))
    db.add(sheet)
    db.flush()
    page = Page(sheet_id=sheet.id, page_number=1, image_path=str(raw_p1), skew_angle_deg=0.0)
    db.add(page)
    db.flush()
    l1 = Line(
        page_id=page.id,
        line_order=1,
        bbox_json=json.dumps([130, 180, 780, 260]),
        text="Q1 Velocity is displacement per unit time.",
        ocr_status="completed",
        question_id=q1.id,
    )
    l2 = Line(
        page_id=page.id,
        line_order=2,
        bbox_json=json.dumps([130, 420, 780, 500]),
        text="2(a) Speed is distance per unit time.",
        ocr_status="completed",
        question_id=q2a.id,
    )
    db.add_all([l1, l2])
    db.add(ModelRun(capability="rubric_grading", provider="groq", model_id="openai/gpt-oss-120b", status="completed"))
    db.commit()

    # Refuses generation before validated marks exist
    with pytest.raises(AnnotationGenerationError):
        create_annotated_version(db, sheet.id)

    m1 = Mark(
        sheet_id=sheet.id,
        question_id=q1.id,
        criterion_id=r1.criteria[0].id,
        proposed_awarded=7.0,
        awarded=7.0,
        configured_max=10.0,
        explanation="SECRET_AI_EXPLANATION_MUST_NOT_ENTER_EXCEL",
        evidence_json=json.dumps([{"type": "ocr_text", "quote": "SECRET_QUOTE_TEXT", "line_ids": [l1.id]}]),
        validation_status="valid",
        status="ai_proposed",
    )
    m2 = Mark(
        sheet_id=sheet.id,
        question_id=q2a.id,
        criterion_id=r2.criteria[0].id,
        proposed_awarded=4.0,
        awarded=4.0,
        configured_max=5.0,
        explanation="Good definition",
        validation_status="valid",
        status="ai_proposed",
    )
    db.add_all([m1, m2])
    db.commit()

    # Version 1: after AI evaluation
    v1 = create_annotated_version(db, sheet.id, trigger="evaluation_completed", user="system")
    assert v1.version == 1
    assert v1.total_awarded == 11.0
    assert v1.total_max_marks == 15.0

    # Teacher edits Q1 from 7 -> 9, regenerate v2 (v1 retained!)
    edit_mark(db, m1.id, 9.0, user="teacher_x", comment="Awarded full clarity")
    v2 = create_annotated_version(db, sheet.id, trigger="teacher_edit", user="teacher_x")
    assert v2.version == 2
    assert v2.total_awarded == 13.0

    # Approve and generate v3
    approve_sheet(db, sheet.id, user="teacher_x", comment="Checked and approved")
    v3 = create_annotated_version(db, sheet.id, trigger="sheet_approved", user="teacher_x")
    assert v3.version == 3
    assert len(list_annotation_versions(db, sheet.id)) == 3

    # Original file remains immutable across all 3 versions
    assert hashlib.sha256(raw_p1.read_bytes()).hexdigest() == raw_sha

    # Audit history traces Q1 across v1 -> v2 -> v3
    audit = build_marking_audit_history(db, sheet.id)
    assert audit["version_count"] == 3
    q1_hist = audit["question_history"]["1"]
    assert len(q1_hist) == 3
    assert q1_hist[0]["approved_by"] == "teacher_x"
    assert q1_hist[0]["awarded"] == 9.0
    assert q1_hist[0]["ai_proposed_awarded"] == 7.0
    assert q1_hist[0]["model_id"] == "openai/gpt-oss-120b"
    assert q1_hist[2]["awarded"] == 7.0

    # Excel export MUST contain ONLY administrative marks data (no explanations/OCR/quotes!)
    xlsx_bytes = export_exam_excel(db, exam.id)
    wb = load_workbook(io.BytesIO(xlsx_bytes))
    all_cells = [
        str(cell.value)
        for ws in wb.worksheets
        for row in ws.iter_rows()
        for cell in row
        if cell.value is not None
    ]
    joined = " ".join(all_cells)
    assert "SECRET_AI_EXPLANATION_MUST_NOT_ENTER_EXCEL" not in joined
    assert "SECRET_QUOTE_TEXT" not in joined
    assert "displacement per unit time" not in joined
    assert "STU-042" in joined
    assert "Max Marks" in joined
    assert "13" in joined


def test_stepwise_verdict_colors_and_styles(tmp_path):
    from app.services.annotation.placement import classify_verdict

    assert classify_verdict(0.75, 0.75) == "correct"
    assert classify_verdict(0.5, 1.25) == "partial"
    assert classify_verdict(0.0, 0.25) == "wrong"

    raw_p = tmp_path / "step_raw.png"
    Image.new("RGB", (900, 1200), color="white").save(raw_p)
    placed = compute_page_placements(
        page_id="p1",
        page_number=1,
        raw_width=900,
        raw_height=1200,
        offset_x=0,
        offset_y=0,
        question_entries=[
            {
                "question_id": "q32",
                "question_number": "32",
                "bbox": [120, 120, 780, 620],
                "awarded": 1.25,
                "ai_proposed_awarded": 1.25,
                "max_marks": 2.25,
                "steps": [
                    {"mark_id": "m1", "criterion_id": "c1", "criterion_name": "Matrix", "awarded": 0.75, "max_marks": 0.75, "bbox": [120, 120, 720, 240]},
                    {"mark_id": "m2", "criterion_id": "c2", "criterion_name": "Multiply", "awarded": 0.5, "max_marks": 1.25, "bbox": [120, 300, 740, 420]},
                    {"mark_id": "m3", "criterion_id": "c3", "criterion_name": "Final", "awarded": 0.0, "max_marks": 0.25, "bbox": [120, 480, 760, 600]},
                ],
            }
        ],
    )
    assert [s.verdict for s in placed[0].steps] == ["correct", "partial", "wrong"]

    out_combined = tmp_path / "combined.png"
    out_cbse = tmp_path / "cbse.png"
    render_annotated_page(raw_p, out_combined, placed, is_summary_page=True, total_awarded=1.25, total_max_marks=2.25, style_mode="combined")
    render_annotated_page(raw_p, out_cbse, placed, is_summary_page=True, total_awarded=1.25, total_max_marks=2.25, style_mode="cbse_red_ink")

    img = Image.open(out_combined).convert("RGB")
    pixels = list(img.get_flattened_data() if hasattr(img, "get_flattened_data") else img.getdata())
    has_green = any(g > 130 and r < 80 and b < 110 for r, g, b in pixels)
    has_amber = any(r > 180 and g > 90 and b < 60 for r, g, b in pixels)
    has_red = any(r > 150 and g < 70 and b < 70 for r, g, b in pixels)
    assert has_green and has_amber and has_red
    assert out_cbse.exists()


def test_pre_annotation_validation_rejects_duplicates_and_bounds(db_and_storage):
    from app.services.annotation.version_manager import validate_sheet_marks_for_annotation

    db, storage = db_and_storage
    exam = Exam(name="ValTest", subject="DSA", language="en")
    db.add(exam)
    db.flush()
    paper = QuestionPaper(exam_id=exam.id, source_file="p.pdf", is_confirmed=False)
    db.add(paper)
    db.commit()
    q1 = add_or_update_questions(db, paper.id, [{"number": "1(a)", "text": "Define DS", "max_marks": 2.0}])[0]
    r1 = create_rubric_version(db, q1.id, [{"name": "Concept", "max_marks": 2.0}])
    sheet = AnswerSheet(exam_id=exam.id, anonymized_student_ref="STU-V", source_file="s.pdf")
    db.add(sheet)
    db.commit()

    # Unconfirmed paper message
    with pytest.raises(AnnotationGenerationError, match="not confirmed"):
        validate_sheet_marks_for_annotation(db, sheet.id)

    confirm_question_paper(db, paper.id, user="t1")
    # Missing OCR message
    with pytest.raises(AnnotationGenerationError, match="OCR"):
        validate_sheet_marks_for_annotation(db, sheet.id)

    # Duplicate mark pair rejected
    m1 = Mark(sheet_id=sheet.id, question_id=q1.id, criterion_id=r1.criteria[0].id, awarded=1.5, configured_max=2.0)
    m2 = Mark(sheet_id=sheet.id, question_id=q1.id, criterion_id=r1.criteria[0].id, awarded=1.0, configured_max=2.0)
    db.add_all([m1, m2])
    db.commit()
    with pytest.raises(AnnotationGenerationError, match="Duplicate mark"):
        validate_sheet_marks_for_annotation(db, sheet.id)

    # Out-of-bounds mark rejected
    db.delete(m2)
    m1.awarded = 5.0
    db.commit()
    with pytest.raises(AnnotationGenerationError, match="outside valid bounds"):
        validate_sheet_marks_for_annotation(db, sheet.id)
