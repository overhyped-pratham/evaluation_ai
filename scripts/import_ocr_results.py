"""CLI helper to validate and import Kaggle ocr_results.json into EvalAI."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.db.session import SessionLocal, init_db
from app.services.ocr_service import import_kaggle_ocr_results


def main() -> None:
    parser = argparse.ArgumentParser(description="Import Kaggle TrOCR ocr_results.json idempotently.")
    parser.add_argument("--job-id", required=True, help="Expected OCR job ID")
    parser.add_argument("--input", required=True, type=Path, help="Path to ocr_results.json")
    args = parser.parse_args()

    raw_bytes = args.input.read_bytes()
    init_db()
    with SessionLocal() as db:
        summary = import_kaggle_ocr_results(db, job_id=args.job_id, raw_json_bytes=raw_bytes)
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
