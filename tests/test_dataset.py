"""
Dataset integrity. If any of these fail, benchmark numbers can't be trusted.
Covers real resumes too once you add them to data/manifest.csv.
"""

import csv
import hashlib
import importlib.util
import json
from collections import Counter
from pathlib import Path

import pytest

DATA = Path(__file__).resolve().parent.parent / "data"
ROWS = list(csv.DictReader((DATA / "manifest.csv").open(encoding="utf-8")))


def _load(name):
    spec = importlib.util.spec_from_file_location(name, DATA / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


validate_dataset = _load("validate_dataset")


def test_fifty_synthetic_five_per_style():
    synthetic = [r for r in ROWS if r["source"] == "synthetic"]
    assert len(synthetic) == 50
    assert set(Counter(r["style"] for r in synthetic).values()) == {5}


def test_ids_are_unique():
    ids = [r["id"] for r in ROWS]
    assert len(ids) == len(set(ids))


@pytest.mark.parametrize("row", ROWS, ids=[r["id"] for r in ROWS])
def test_ground_truth_matches_resume(row):
    result, _ = validate_dataset.check_pair(row)
    assert result.is_valid, [(i.type.value, i.loc, i.value) for i in result.issues]


def test_percentage_style_has_no_cgpa():
    for row in (r for r in ROWS if r["style"] == "percentage"):
        gt = json.loads((DATA / "ground_truth" / f"{row['id']}.json").read_text(encoding="utf-8"))
        assert all(e["cgpa"] is None for e in gt["education"])


def test_two_column_pdfs_really_interleave():
    """The point of this style: pdfplumber merges both columns, so 'EXPERIENCE' shares a line with left-column text."""
    from src.extractor import load_resume_text
    row = next(r for r in ROWS if r["style"] == "two_column")
    lines = load_resume_text(DATA / row["file"]).splitlines()
    assert any("EXPERIENCE" in line and not line.startswith("EXPERIENCE") for line in lines)


def test_generator_is_deterministic():
    """Regenerating must produce byte-identical files (seeded RNG)."""
    def digest():
        h = hashlib.sha256()
        for path in sorted((DATA / "ground_truth").glob("syn_*.json")) + sorted((DATA / "raw").glob("syn_*.txt")):
            h.update(path.read_bytes())
        return h.hexdigest()

    before = digest()
    _load("generate_synthetic").main()
    assert digest() == before
