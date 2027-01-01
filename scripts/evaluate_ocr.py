"""Reproducible OCR evaluation script reporting CER and WER separately per language (§15, A11).

Input JSONL format (one sample per line):
{"language": "en", "answer_type": "text", "reference": "Ohm's law states...", "hypothesis": "..."}
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path


def _levenshtein(a: list[str] | str, b: list[str] | str) -> int:
    m, n = len(a), len(b)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, n + 1):
            temp = dp[j]
            cost = 0 if a[i - 1] == b[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = temp
    return dp[n]


def evaluate(samples: list[dict]) -> dict:
    groups: dict[str, dict] = defaultdict(lambda: {"count": 0, "char_edits": 0, "char_len": 0, "word_edits": 0, "word_len": 0})
    for row in samples:
        key = f"{row.get('language', 'unknown')}:{row.get('answer_type', 'text')}"
        ref = str(row["reference"]).strip()
        hyp = str(row["hypothesis"]).strip()
        g = groups[key]
        g["count"] += 1
        g["char_edits"] += _levenshtein(ref, hyp)
        g["char_len"] += max(len(ref), 1)
        ref_w, hyp_w = ref.split(), hyp.split()
        g["word_edits"] += _levenshtein(ref_w, hyp_w)
        g["word_len"] += max(len(ref_w), 1)

    report = {}
    for key, g in sorted(groups.items()):
        report[key] = {
            "sample_count": g["count"],
            "cer": round(g["char_edits"] / max(g["char_len"], 1), 4),
            "wer": round(g["word_edits"] / max(g["word_len"], 1), 4),
        }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute CER/WER split by language and answer type.")
    parser.add_argument("--input", required=True, type=Path, help="JSONL file of reference/hypothesis pairs")
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON output path")
    args = parser.parse_args()

    samples = [json.loads(line) for line in args.input.read_text(encoding="utf-8").splitlines() if line.strip()]
    metrics = {"dataset": str(args.input), "metrics_by_group": evaluate(samples)}
    out_text = json.dumps(metrics, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(out_text, encoding="utf-8")
    print(out_text)


if __name__ == "__main__":
    main()
