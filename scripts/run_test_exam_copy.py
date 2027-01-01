"""End-to-end live evaluation on a synthetic 3-question test exam copy (no student PII).

Tests:
- Q1: Semantically correct paraphrase (partial/full credit expected)
- Q2: Keyword present but incorrect formula/reasoning (low marks expected)
- Q3: Completely off-topic response (is_relevant=false / off_topic flag expected)
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.db.models import AnswerSheet, Exam, Line, Page, QuestionPaper
from app.db.session import Base
from app.services.export_service import export_exam_csv
from app.services.grading_service import grade_question_for_sheet
from app.services.question_mapping_service import map_lines_to_questions
from app.services.question_paper_service import add_or_update_questions, confirm_question_paper
from app.services.rubric_service import create_rubric_version


def main() -> None:
    tmp_dir = Path(tempfile.mkdtemp())
    engine = create_engine(f"sqlite:///{(tmp_dir / 'exam_copy.db').as_posix()}", future=True)
    Base.metadata.create_all(bind=engine)
    db = sessionmaker(bind=engine, expire_on_commit=False)()

    exam = Exam(name="Sample Physics Test Copy", subject="Physics", language="en")
    db.add(exam)
    db.flush()
    paper = QuestionPaper(exam_id=exam.id, source_file="sample_paper.pdf")
    db.add(paper)
    db.commit()

    questions = add_or_update_questions(
        db,
        paper.id,
        [
            {"number": "1", "text": "State Ohm's law and write its mathematical formula.", "max_marks": 5.0},
            {"number": "2", "text": "State Newton's second law of motion and write the equation relating force, mass, and acceleration.", "max_marks": 5.0},
            {"number": "3", "text": "Explain what kinetic energy is and give its SI unit.", "max_marks": 5.0},
        ],
    )
    q1, q2, q3 = questions

    create_rubric_version(
        db,
        q1.id,
        [
            {"name": "Concept", "description": "States relationship between voltage, current, and resistance at constant temperature", "max_marks": 3.0},
            {"name": "Formula", "description": "Writes V = I * R or equivalent", "max_marks": 2.0},
        ],
    )
    create_rubric_version(
        db,
        q2.id,
        [
            {"name": "Law statement", "description": "Explains force equals rate of change of momentum / proportional to acceleration", "max_marks": 3.0},
            {"name": "Formula", "description": "Correctly writes F = m * a", "max_marks": 2.0},
        ],
    )
    create_rubric_version(
        db,
        q3.id,
        [
            {"name": "Definition", "description": "Explains energy possessed by a body due to motion", "max_marks": 3.0},
            {"name": "SI Unit", "description": "Correctly states Joule (J)", "max_marks": 2.0},
        ],
    )
    confirm_question_paper(db, paper.id, user="teacher_demo")

    # Synthetic student answer sheet lines (simulating OCR output after Kaggle import)
    sheet = AnswerSheet(exam_id=exam.id, anonymized_student_ref="SYN-COPY-01", source_file="copy.png")
    db.add(sheet)
    db.flush()
    page = Page(sheet_id=sheet.id, page_number=1, image_path="copy.png")
    db.add(page)
    db.flush()

    raw_lines = [
        "Q1) At constant temperature, the potential difference across a wire grows in proportion to the electric current flowing through it, with resistance as the proportionality constant.",
        "Mathematically, V = I * R.",
        "Q2) Force depends on mass and acceleration of an object.",
        "The equation is F = m / a.",
        "Q3) Photosynthesis is the process by which green plants make food using sunlight, water, and carbon dioxide.",
    ]
    lines = []
    for idx, text in enumerate(raw_lines, start=1):
        ln = Line(page_id=page.id, line_order=idx, text=text, ocr_status="completed", confidence=None)
        db.add(ln)
        lines.append(ln)
    db.commit()

    mapping = map_lines_to_questions(db, lines, questions)
    print(f"=== Question Mapping: {mapping} ===\n")

    grand_total = 0.0
    grand_max = 0.0
    for q in questions:
        print(f"--- Q{q.number}: {q.text} (Max: {q.max_marks}) ---")
        res = grade_question_for_sheet(db, sheet.id, q.id, subject="Physics")
        grand_total += res.authoritative_total
        grand_max += res.question_max_marks
        print(f"  Relevant: {res.parsed.is_relevant} ({res.parsed.relevance_explanation})")
        print(f"  Authoritative Total: {res.authoritative_total} / {res.question_max_marks}")
        print(f"  Validation Status: {res.validation_status} | Review Flags: {res.review_flags}")
        if res.evidence_failures:
            print(f"  Evidence Failures: {res.evidence_failures}")
        for c in res.parsed.criteria:
            quotes = [e.quote for e in c.evidence]
            print(f"  * {c.criterion_name}: {c.awarded_marks}/{c.configured_max_marks}")
            print(f"    Evidence: {quotes}")
            print(f"    Missing/Incorrect: {c.missing_or_incorrect_concepts}")
            print(f"    Reason: {c.explanation}")
        print()

    print(f"=== Grand Total (UNAPPROVED AI PROPOSAL): {grand_total} / {grand_max} ===\n")
    print("=== CSV Export Preview ===")
    print(export_exam_csv(db, exam.id).decode("utf-8"))


if __name__ == "__main__":
    main()
