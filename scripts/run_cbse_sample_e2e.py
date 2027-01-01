"""Full end-to-end pipeline run on data/sample/cbse_english_p2.png:
OpenCV preprocessing + line cropping -> Kaggle TrOCR GPU batch -> question mapping -> Groq grading.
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

from app.core.config import get_settings
from app.db.models import AnswerSheet, Exam, Line, Page, QuestionPaper
from app.db.session import Base
from app.services.document_service import split_document_to_pages
from app.services.export_service import export_exam_csv
from app.services.grading_service import grade_question_for_sheet
from app.services.kaggle_runner import KaggleConfig, run_kaggle_ocr_job_end_to_end
from app.services.ocr_service import detect_and_crop_lines, export_kaggle_ocr_batch
from app.services.preprocessing_service import preprocess_page
from app.services.question_mapping_service import map_lines_to_questions
from app.services.question_paper_service import add_or_update_questions, confirm_question_paper
from app.services.rubric_service import create_rubric_version


def main() -> None:
    sample_path = ROOT / "data" / "sample" / "cbse_english_p2.png"
    notebook_path = ROOT / "kaggle" / "trocr_batch_inference.ipynb"
    if not sample_path.exists():
        raise FileNotFoundError(f"Missing sample copy: {sample_path}")

    tmp = Path(tempfile.mkdtemp(prefix="evalai_cbse_e2e_"))
    settings = get_settings()
    orig_storage = settings.storage_dir
    settings.storage_dir = tmp / "storage"
    settings.storage_dir.mkdir(parents=True, exist_ok=True)

    engine = create_engine(f"sqlite:///{(tmp / 'cbse_e2e.db').as_posix()}", future=True)
    Base.metadata.create_all(bind=engine)
    db = sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)()

    try:
        exam = Exam(name="CBSE Class 12 English Sample", subject="English", language="en")
        db.add(exam)
        db.flush()
        paper = QuestionPaper(exam_id=exam.id, source_file="cbse_english_paper.pdf")
        db.add(paper)
        db.commit()

        questions = add_or_update_questions(
            db,
            paper.id,
            [
                {
                    "number": "1(i)",
                    "text": "Identify the correct option describing FOMO as presented in the passage.",
                    "max_marks": 1.0,
                },
                {
                    "number": "1(ii)",
                    "text": "Identify the correct reason why people feel constant pressure to stay updated online.",
                    "max_marks": 1.0,
                },
                {
                    "number": "1(iii)",
                    "text": "Explain how the 'experience economy' has affected individuals.",
                    "max_marks": 2.0,
                },
                {
                    "number": "1(iv)",
                    "text": "Explain how FOMO affects an individual's decision-making ability.",
                    "max_marks": 2.0,
                },
            ],
        )
        q1, q2, q3, q4 = questions

        create_rubric_version(
            db,
            q1.id,
            [{"name": "Option Selection", "description": "Selects option (D) fear of being left out of rewarding experience", "max_marks": 1.0}],
        )
        create_rubric_version(
            db,
            q2.id,
            [{"name": "Option Selection", "description": "Selects option (B) constant edits and updates on social media platforms", "max_marks": 1.0}],
        )
        create_rubric_version(
            db,
            q3.id,
            [
                {"name": "Social Pressure", "description": "Explains increased pressure on individuals to participate in trending experiences", "max_marks": 1.0},
                {"name": "Passage Examples", "description": "Mentions examples such as music festivals or viral food crazes", "max_marks": 1.0},
            ],
        )
        create_rubric_version(
            db,
            q4.id,
            [
                {"name": "Hesitation / Indecision", "description": "Explains that people hesitate to commit to plans", "max_marks": 1.0},
                {"name": "Reasoning", "description": "Connects hesitation to fear of missing better alternatives", "max_marks": 1.0},
            ],
        )
        confirm_question_paper(db, paper.id, user="teacher_demo")

        # Preprocess & detect lines on cbse_english_p2.png
        sheet = AnswerSheet(exam_id=exam.id, anonymized_student_ref="CBSE-SAMPLE-P2", source_file=str(sample_path))
        db.add(sheet)
        db.flush()

        page_dir = tmp / "pages"
        raw_pages = split_document_to_pages(sample_path, page_dir)
        processed_path = page_dir / "page_001_processed.png"
        prep = preprocess_page(raw_pages[0], processed_path)
        page = Page(
            sheet_id=sheet.id,
            page_number=1,
            image_path=str(raw_pages[0]),
            processed_image_path=str(prep.processed_path),
            quality_score=prep.quality_score,
            skew_angle_deg=prep.skew_angle_deg,
            is_poor_quality=prep.is_poor_quality,
            quality_flags_json=json.dumps(prep.quality_flags),
        )
        db.add(page)
        db.flush()

        detected = detect_and_crop_lines(prep.processed_path, page_dir / "lines", f"{sheet.id}_p01")
        line_rows: list[Line] = []
        for dline in detected:
            ln = Line(
                page_id=page.id,
                line_order=dline.line_order,
                crop_path=str(dline.crop_path),
                bbox_json=json.dumps(list(dline.bbox)),
                language="en",
                ocr_status="pending_kaggle_batch",
            )
            db.add(ln)
            line_rows.append(ln)
        db.commit()
        print(f"[1/4] Preprocessed & detected {len(line_rows)} lines (quality={prep.quality_score}, skew={prep.skew_angle_deg}).")

        # Export & run Kaggle TrOCR GPU batch
        job = export_kaggle_ocr_batch(db, exam_id=exam.id, lines=line_rows)
        print(f"[2/4] Exported OCR batch {job.id}. Triggering Kaggle TrOCR notebook...")
        cfg = KaggleConfig.from_env()
        ocr_summary = run_kaggle_ocr_job_end_to_end(db, job_id=job.id, notebook_path=notebook_path, config=cfg)
        print(f"[2/4] Kaggle OCR finished: {ocr_summary}")

        for ln in line_rows:
            db.refresh(ln)

        # Map lines to confirmed questions
        map_stats = map_lines_to_questions(db, line_rows, questions)
        print(f"\n[3/4] Question mapping: {map_stats}")
        q_by_id = {q.id: q.number for q in questions}
        print("=== TrOCR Extracted Lines ===")
        for ln in sorted(line_rows, key=lambda x: x.line_order):
            q_label = q_by_id.get(ln.question_id, "UNRESOLVED") if ln.question_id else "UNRESOLVED"
            print(f"  L{ln.line_order:02d} [{q_label:6s} | {ln.mapping_status:22s}]: {ln.text!r}")

        # Grade each question via Groq
        print("\n[4/4] Grading via GroqCloud...")
        grading_reports = []
        grand_total = 0.0
        grand_max = 0.0
        for q in questions:
            mapped_lines = [ln for ln in line_rows if ln.question_id == q.id]
            grand_max += q.max_marks
            if not mapped_lines:
                print(f"  - Q{q.number}: SKIPPED (0 mapped lines)")
                grading_reports.append({"question": q.number, "status": "no_mapped_lines"})
                continue
            res = grade_question_for_sheet(db, sheet.id, q.id, subject="English")
            grand_total += res.authoritative_total
            print(
                f"  - Q{q.number}: {res.authoritative_total}/{res.question_max_marks} "
                f"(status={res.validation_status}, flags={res.review_flags})"
            )
            for c in res.parsed.criteria:
                print(f"      * {c.criterion_name}: {c.awarded_marks}/{c.configured_max_marks} | quotes={[e.quote for e in c.evidence]}")
            grading_reports.append(
                {
                    "question": q.number,
                    "authoritative_total": res.authoritative_total,
                    "max_marks": res.question_max_marks,
                    "validation_status": res.validation_status,
                    "review_flags": res.review_flags,
                    "evidence_failures": res.evidence_failures,
                    "proposal": res.parsed.model_dump(),
                }
            )

        print(f"\n=== Grand Total (UNAPPROVED AI PROPOSAL): {grand_total} / {grand_max} ===")
        csv_text = export_exam_csv(db, exam.id).decode("utf-8")
        print("=== CSV Export ===")
        print(csv_text)

        report_out = ROOT / "data" / "opencv_test_output" / "cbse_e2e_report.json"
        report_out.write_text(
            json.dumps(
                {
                    "job_id": job.id,
                    "ocr_summary": ocr_summary,
                    "mapping_stats": map_stats,
                    "lines": [
                        {
                            "order": ln.line_order,
                            "bbox": json.loads(ln.bbox_json),
                            "text": ln.text,
                            "question": q_by_id.get(ln.question_id) if ln.question_id else None,
                            "mapping_status": ln.mapping_status,
                        }
                        for ln in sorted(line_rows, key=lambda x: x.line_order)
                    ],
                    "grading": grading_reports,
                    "grand_total": grand_total,
                    "grand_max": grand_max,
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        print(f"Saved report to {report_out}")
    finally:
        db.close()
        settings.storage_dir = orig_storage


if __name__ == "__main__":
    main()
