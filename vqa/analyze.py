"""Extra comparisons computed from the saved predictions; no model is run.

    python -m vqa.analyze

Writes results/analysis.json with paired differences between models and a question-only baseline: the
most common training answer among questions starting with the same two words (then the same first
word, then any question). It never looks at the image.
"""
import argparse
import csv
import json
from itertools import combinations
from pathlib import Path

from .data import clean_text, load_samples, majority_answer, select_split
from .evaluate import mean_with_ci, score, write_predictions


def question_only_predictions(train, test):
    groups = {}
    for s in train:
        words = clean_text(s["question"]).split()
        for n in (0, 1, 2):
            groups.setdefault(tuple(words[:n]), []).append(s)
    best = {prefix: majority_answer(part) for prefix, part in groups.items()}
    predictions = []
    for s in test:
        words = clean_text(s["question"]).split()
        predictions.append(next(best[p] for n in (2, 1, 0) if (p := tuple(words[:n])) in best))
    return predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/gqa_subset/samples.json")
    parser.add_argument("--split", default="splits/split.json")
    parser.add_argument("--results", default="results")
    args = parser.parse_args()
    results = Path(args.results)
    parts = select_split(load_samples(args.data), args.split)
    train, test = parts["train"], parts["test"]

    predictions = question_only_predictions(train, test)
    write_predictions(results / "predictions_question_only.csv", test, predictions)
    correct = {}
    metrics = json.loads((results / "metrics.json").read_text(encoding="utf-8"))
    for name in ["question_only", *(m for m in metrics["models"] if m != "majority")]:
        with open(results / f"predictions_{name}.csv", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        expected = [(s["question_id"], clean_text(s["answer"])) for s in test]
        if [(r["question_id"], r["answer"]) for r in rows] != expected:
            raise ValueError(f"predictions_{name}.csv does not match the test split")
        correct[name] = [int(r["prediction"] == r["answer"]) for r in rows]
    differences = {}
    for a, b in combinations(correct, 2):
        gain, interval = mean_with_ci([y - x for x, y in zip(correct[a], correct[b])],
                                      [s["image_id"] for s in test])
        differences[f"{b} minus {a}"] = {"difference": gain, "ci95": interval}
    analysis = {"question_only": score(test, predictions, majority_answer(train)),
                "paired_differences": differences}
    (results / "analysis.json").write_text(json.dumps(analysis, indent=2), encoding="utf-8")
    print(json.dumps(analysis, indent=2))


if __name__ == "__main__":
    main()
