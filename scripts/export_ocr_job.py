"""CLI helper to export a Kaggle OCR batch ZIP from the local EvalAI database."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.db.models import AnswerSheet, Line, Page
from app.db.session import SessionLocal, init_db
from app.services.ocr_service import export_kaggle_ocr_batch


def main() -> None:
    parser = argparse.ArgumentParser(description="Export pending OCR lines as a Kaggle batch ZIP.")
    parser.add_argument("--exam-id", required=True, help="Target exam ID")
    args = parser.parse_args()

    init_db()
    with SessionLocal() as db:
        sheets = db.query(AnswerSheet).filter(AnswerSheet.exam_id == args.exam_id).all()
        sheet_ids = [s.id for s in sheets]
        pages = db.query(Page).filter(Page.sheet_id.in_(sheet_ids)).all() if sheet_ids else []
        page_ids = [p.id for p in pages]
        lines = (
            db.query(Line)
            .filter(Line.page_id.in_(page_ids), Line.ocr_status == "pending_kaggle_batch")
            .all()
            if page_ids
            else []
        )
        if not lines:
            print("No pending lines found for export.")
            sys.exit(1)

        job = export_kaggle_ocr_batch(db, exam_id=args.exam_id, lines=lines)
        print(f"Exported job_id={job.id}")
        print(f"package_path={job.package_path}")
        print(f"sha256={job.package_sha256}")
        print(f"line_count={len(lines)}")


if __name__ == "__main__":
    main()
