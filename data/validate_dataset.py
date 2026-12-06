"""
Checks every (resume, ground truth) pair listed in data/manifest.csv:
  1. the ground-truth JSON passes the Pydantic schema
  2. every grounded value (name, email, phone, companies, skills ...) is in the resume text
Uses the exact same loader and validator as the pipeline, so if this passes,
a perfect LLM output would score 100% valid.

Run this after adding your real resumes and hand-written ground truth:
    python data/validate_dataset.py
"""

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))

from src.extractor import load_resume_text  # noqa: E402
from src.validator import format_issues_for_llm, validate_output  # noqa: E402


def load_manifest(path: Path = ROOT / "manifest.csv") -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def check_pair(row: dict):
    text = load_resume_text(ROOT / row["file"])
    gt_raw = (ROOT / "ground_truth" / f"{row['id']}.json").read_text(encoding="utf-8")
    return validate_output(gt_raw, source_text=text), text


def main() -> int:
    rows = load_manifest()
    bad = 0
    for row in rows:
        try:
            result, _ = check_pair(row)
        except Exception as exc:
            bad += 1
            print(f"[ERROR] {row['id']}: {exc}")
            continue
        if not result.is_valid:
            bad += 1
            print(f"[FAIL] {row['id']} ({row['style']})\n" + format_issues_for_llm(result.issues))
    print(f"\n{len(rows) - bad}/{len(rows)} pairs consistent")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
