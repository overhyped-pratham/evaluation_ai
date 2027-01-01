"""Reproducible grading evaluation script reporting MAE and off-topic detection (§15, A11).

Input JSONL format (one sample per line):
{
  "language": "en",
  "answer_type": "text",
  "teacher_mark": 7.0,
  "proposed_mark": 6.5,
  "max_mark": 10.0,
  "is_off_topic_gold": false,
  "flagged_off_topic": false
}
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path


def evaluate(samples: list[dict]) -> dict:
    groups: dict[str, dict] = defaultdict(
        lambda: {"count": 0, "abs_err_sum": 0.0, "off_topic_total": 0, "off_topic_caught": 0}
    )
    for row in samples:
        key = f"{row.get('language', 'unknown')}:{row.get('answer_type', 'text')}"
        g = groups[key]
        g["count"] += 1
        g["abs_err_sum"] += abs(float(row["proposed_mark"]) - float(row["teacher_mark"]))
        if row.get("is_off_topic_gold"):
            g["off_topic_total"] += 1
            if row.get("flagged_off_topic"):
                g["off_topic_caught"] += 1

    report = {}
    for key, g in sorted(groups.items()):
        report[key] = {
            "sample_count": g["count"],
            "mae": round(g["abs_err_sum"] / max(g["count"], 1), 4),
            "off_topic_total": g["off_topic_total"],
            "off_topic_detection_rate": (
                round(g["off_topic_caught"] / g["off_topic_total"], 4)
                if g["off_topic_total"] > 0
                else None
            ),
        }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute grading MAE and off-topic detection split by group.")
    parser.add_argument("--input", required=True, type=Path, help="JSONL evaluation file")
    parser.add_argument("--model-id", default="openai/gpt-oss-120b")
    parser.add_argument("--prompt-version", default="1.0")
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON output path")
    args = parser.parse_args()

    samples = [json.loads(line) for line in args.input.read_text(encoding="utf-8").splitlines() if line.strip()]
    payload = {
        "dataset": str(args.input),
        "model_id": args.model_id,
        "prompt_version": args.prompt_version,
        "metrics_by_group": evaluate(samples),
    }
    out_text = json.dumps(payload, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(out_text, encoding="utf-8")
    print(out_text)


if __name__ == "__main__":
    main()
