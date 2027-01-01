"""Run EvalAI's OpenCV preprocessing and line detection pipeline on any PDF or image exam copy."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.services.document_service import split_document_to_pages
from app.services.ocr_service import detect_and_crop_lines
from app.services.preprocessing_service import preprocess_page


def main() -> None:
    parser = argparse.ArgumentParser(description="Test OpenCV preprocessing + line detection on an exam copy.")
    parser.add_argument("--input", required=True, type=Path, help="Path to PDF or image (.png/.jpg/.jpeg/.webp)")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "data" / "opencv_test_output",
        help="Where to write processed pages and cropped lines",
    )
    args = parser.parse_args()

    if not args.input.exists():
        print(f"Error: file not found: {args.input}")
        sys.exit(1)

    out_dir = args.output_dir
    pages_dir = out_dir / "pages"
    raw_pages = split_document_to_pages(args.input, pages_dir)

    report = {"input": str(args.input), "page_count": len(raw_pages), "pages": []}
    for idx, raw_path in enumerate(raw_pages, start=1):
        processed_path = out_dir / f"page_{idx:03d}_processed.png"
        prep = preprocess_page(raw_path, processed_path)

        crops_dir = out_dir / f"page_{idx:03d}_lines"
        lines = detect_and_crop_lines(prep.processed_path, crops_dir, f"p{idx:02d}")

        page_info = {
            "page_number": idx,
            "processed_image": str(prep.processed_path),
            "skew_angle_deg": prep.skew_angle_deg,
            "blur_variance": prep.blur_variance,
            "contrast_stddev": prep.contrast_stddev,
            "ink_ratio": prep.ink_ratio,
            "quality_score": prep.quality_score,
            "is_poor_quality": prep.is_poor_quality,
            "quality_flags": prep.quality_flags,
            "lines_detected": len(lines),
            "line_crops": [
                {
                    "order": ln.line_order,
                    "bbox": list(ln.bbox),
                    "ink_ratio": ln.ink_ratio,
                    "crop_path": str(ln.crop_path),
                }
                for ln in lines
            ],
        }
        report["pages"].append(page_info)

    report_path = out_dir / "opencv_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"\nSaved visual outputs and report to: {out_dir}")


if __name__ == "__main__":
    main()
