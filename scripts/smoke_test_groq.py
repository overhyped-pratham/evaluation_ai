"""Live end-to-end smoke test for GroqCloud `openai/gpt-oss-120b` grading (uses synthetic data only)."""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.db.models import AnswerSheet, Exam, Line, Page, QuestionPaper
from app.db.session import Base
from app.services.grading_service import grade_question_for_sheet
from app.services.question_mapping_service import map_lines_to_questions
from app.services.question_paper_service import add_or_update_questions, confirm_question_paper
from app.services.rubric_service import create_rubric_version


def main() -> None:
    tmp_dir = Path(tempfile.mkdtemp())
    engine = create_engine(f"sqlite:///{(tmp_dir / 'smoke.db').as_posix()}", future=True)
    Base.metadata.create_all(bind=engine)
    db = sessionmaker(bind=engine, expire_on_commit=False)()

    exam = Exam(name="Smoke", subject="Physics", language="en")
    db.add(exam)
    db.flush()
    paper = QuestionPaper(exam_id=exam.id, source_file="smoke.pdf")
    db.add(paper)
    db.commit()

    q1 = add_or_update_questions(
        db,
        paper.id,
        [{"number": "1", "text": "State Ohm's law and write its mathematical formula.", "max_marks": 5.0}],
    )[0]
    create_rubric_version(
        db,
        q1.id,
        [
            {"name": "Concept", "description": "States relationship between voltage, current, and resistance", "max_marks": 3.0},
            {"name": "Formula", "description": "Writes V = I * R or equivalent", "max_marks": 2.0},
        ],
    )
    confirm_question_paper(db, paper.id, user="smoke_tester")

    sheet = AnswerSheet(exam_id=exam.id, anonymized_student_ref="SYN-001", source_file="smoke.png")
    db.add(sheet)
    db.flush()
    page = Page(sheet_id=sheet.id, page_number=1, image_path="smoke.png")
    db.add(page)
    db.flush()
    l1 = Line(
        page_id=page.id,
        line_order=1,
        text="Q1) Voltage across a conductor is directly proportional to current when temperature is constant.",
        ocr_status="completed",
    )
    l2 = Line(
        page_id=page.id,
        line_order=2,
        text="V = I * R",
        ocr_status="completed",
    )
    db.add_all([l1, l2])
    db.commit()

    map_lines_to_questions(db, [l1, l2], [q1])
    res = grade_question_for_sheet(db, sheet.id, q1.id, subject="Physics")
    print(f"authoritative_total: {res.authoritative_total} / {res.question_max_marks}")
    print(f"validation_status: {res.validation_status}")
    print(f"review_flags: {res.review_flags}")
    print(f"evidence_failures: {res.evidence_failures}")
    for c in res.parsed.criteria:
        print(f"  - {c.criterion_name}: {c.awarded_marks}/{c.configured_max_marks} | {c.explanation}")


if __name__ == "__main__":
    main()
