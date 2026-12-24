"""The published numbers must match the saved files. Skipped until an evaluation has been run."""
import csv
import json
from pathlib import Path

import pytest

from vqa.report import END, START, analysis_markdown, results_markdown

ROOT = Path(__file__).parent.parent
METRICS = ROOT / "results" / "metrics.json"
pytestmark = pytest.mark.skipif(not METRICS.exists(), reason="no saved evaluation yet")


def test_readme_matches_metrics():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    published = readme.split(START)[1].split(END)[0].strip()
    metrics = json.loads(METRICS.read_text(encoding="utf-8"))
    analysis = json.loads((METRICS.parent / "analysis.json").read_text(encoding="utf-8"))
    assert published == f"{results_markdown(metrics)}\n\n{analysis_markdown(analysis)}"


def test_metrics_match_saved_predictions():
    for name, m in json.loads(METRICS.read_text(encoding="utf-8"))["models"].items():
        with open(ROOT / "results" / f"predictions_{name}.csv", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        correct = sum(r["prediction"] == r["answer"] for r in rows)
        assert (len(rows), correct) == (m["n"], m["correct"])
        assert m["accuracy"] == correct / len(rows)
