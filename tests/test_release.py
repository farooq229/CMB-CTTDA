"""Check aggregate table structure and links using only the standard library."""
import csv
from itertools import product
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]


def test_reported_conditions():
    with (ROOT / "docs" / "accuracy.csv").open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    expected = set(product(("PU", "MCC5", "MCC5-order"), ("5", "10", "20")))
    assert len(rows) == len(expected)
    assert {(row["dataset"], row["k"]) for row in rows} == expected
    for row in rows:
        for mode in ("fs", "op_mz", "op_cc", "drift_mz", "drift_cc"):
            assert 0 <= float(row[mode + "_mean"]) <= 100
            assert float(row[mode + "_sd"]) >= 0


def test_local_documentation_links():
    for folder in ("", "docs", "figures", "cmb/paper"):
        for doc in (ROOT / folder).glob("*.md"):
            for link in re.findall(r"\]\(([^)]+)\)", doc.read_text(encoding="utf-8")):
                if not link.startswith(("https://", "http://", "#", "mailto:")):
                    assert (doc.parent / link.split("#")[0]).is_file(), (doc, link)
