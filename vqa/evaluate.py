"""Evaluate trained checkpoints on the held-out test split.

    python -m vqa.evaluate

Writes results/predictions_<model>.csv and results/metrics.json. Every table and chart is
generated from these files by vqa.report.
"""
import argparse
import csv
import json
import math
import os
import platform
import statistics
import time
from collections import defaultdict
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .data import (UNKNOWN_ANSWER, VQADataset, Vocabulary, clean_text, load_samples,
                   majority_answer, select_split, verify_images)
from .models import MODEL_NAMES, create_model, trainable_parameters


def load_checkpoint(path, device="cpu", pretrained=True):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    vocabulary = Vocabulary(**checkpoint["vocabulary"])
    model = create_model(checkpoint["model"], vocabulary, pretrained=pretrained)
    model.load_state_dict(checkpoint["state"])
    return model.to(device).eval(), vocabulary, checkpoint


@torch.no_grad()
def predict(model, samples, vocabulary, device="cpu", batch_size=32, workers=0):
    """Return the predicted answer string for every sample, in order."""
    model.eval()
    loader = DataLoader(VQADataset(samples, vocabulary, model.transform),
                        batch_size=batch_size, num_workers=workers)
    predictions = []
    for images, questions, _, _ in loader:
        best = model(images.to(device), questions).argmax(1).tolist()
        predictions += [vocabulary.answers[i] for i in best]
    return predictions


def mean_with_ci(values, clusters):
    """Mean and 95% interval; standard error clustered by image.

    Questions about one image are not independent, so residuals are summed per image.
    """
    n, mean = len(values), sum(values) / len(values)
    residuals = defaultdict(float)
    for value, cluster in zip(values, clusters):
        residuals[cluster] += value - mean
    k = len(residuals)
    if k < 2:
        return mean, [None, None]
    se = math.sqrt(k / (k - 1) * sum(r * r for r in residuals.values())) / n
    return mean, [mean - 1.96 * se, mean + 1.96 * se]


def score(samples, predictions, majority):
    """Accuracy overall, by question type, and against the majority-answer baseline."""
    truth = [clean_text(s["answer"]) for s in samples]
    images = [s["image_id"] for s in samples]
    correct = [int(p == t) for p, t in zip(predictions, truth)]
    accuracy, interval = mean_with_ci(correct, images)
    by_type = defaultdict(list)
    for s, c in zip(samples, correct):
        by_type[s.get("question_type", "unknown")].append(c)
    gain, gain_interval = mean_with_ci([c - int(majority == t) for c, t in zip(correct, truth)],
                                       images)
    return {"accuracy": accuracy, "ci95": interval, "correct": sum(correct), "n": len(correct),
            "gain_over_majority": gain, "gain_ci95": gain_interval,
            "by_question_type": {t: {"accuracy": sum(v) / len(v), "n": len(v)}
                                 for t, v in sorted(by_type.items())}}


@torch.no_grad()
def measure_latency(model, samples, vocabulary, device, warmup=10, runs=100):
    """Seconds per question at batch size 1: tokenisation plus forward pass, no image decoding."""
    model.eval()
    dataset = VQADataset(samples, vocabulary, model.transform)
    items = [dataset[i % len(dataset)] for i in range(warmup + runs)]
    times = []
    for image, question, _, _ in items:
        batch = image.unsqueeze(0).to(device)
        if device == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        model(batch, [question])
        if device == "cuda":
            torch.cuda.synchronize()
        times.append(time.perf_counter() - start)
    times = sorted(times[warmup:])
    return {"median_ms": statistics.median(times) * 1000,
            "p95_ms": times[math.ceil(0.95 * len(times)) - 1] * 1000,
            "batch_size": 1, "warmup_runs": warmup, "timed_runs": runs}


def write_predictions(path, samples, predictions):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["question_id", "image_id", "question_type", "question", "answer",
                         "prediction", "correct"])
        for s, p in zip(samples, predictions):
            answer = clean_text(s["answer"])
            writer.writerow([s["question_id"], s["image_id"], s.get("question_type", "unknown"),
                             s["question"], answer, p, int(p == answer)])


def hardware(device):
    return {"device": device, "cpu": os.environ.get("CPU_NAME") or platform.processor(),
            "gpu": torch.cuda.get_device_name() if device == "cuda" else None,
            "threads": torch.get_num_threads(), "torch": torch.__version__}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", default=list(MODEL_NAMES), choices=MODEL_NAMES)
    parser.add_argument("--data", default="data/gqa_subset/samples.json")
    parser.add_argument("--split", default="splits/split.json")
    parser.add_argument("--runs", default="runs")
    parser.add_argument("--results", default="results")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    parts = select_split(load_samples(args.data), args.split)
    train, test = parts["train"], parts["test"]
    n_images = verify_images(test)
    print(f"All {n_images} test images open correctly")
    vocabulary = Vocabulary.from_samples(train)
    majority = majority_answer(train)
    out = Path(args.results)
    out.mkdir(parents=True, exist_ok=True)

    unseen = sum(vocabulary.encode_answer(s["answer"]) == UNKNOWN_ANSWER for s in test)
    metrics = {"test_questions": len(test), "test_images": n_images,
               "answer_classes": len(vocabulary.answers),
               "test_answers_not_in_training": unseen,
               "majority_answer": majority, "hardware": hardware(device), "models": {}}
    constant = [majority] * len(test)
    write_predictions(out / "predictions_majority.csv", test, constant)
    metrics["models"]["majority"] = score(test, constant, majority)
    for name in args.models:
        model, model_vocabulary, checkpoint = load_checkpoint(Path(args.runs) / name / "best.pt",
                                                              device)
        if model_vocabulary.answers != vocabulary.answers:
            raise ValueError(f"The {name} checkpoint was trained on a different split")
        predictions = predict(model, test, vocabulary, device)
        write_predictions(out / f"predictions_{name}.csv", test, predictions)
        metrics["models"][name] = {
            **score(test, predictions, majority),
            "trainable_parameters": trainable_parameters(model),
            "best_epoch": checkpoint["best_epoch"],
            "latency": measure_latency(model, test, vocabulary, device)}
        print(f"{name}: {metrics['models'][name]['accuracy']:.4f} on {len(test)} questions")
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
