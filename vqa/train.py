"""Train one model. The best epoch is chosen on the validation split; test is never read.

    python -m vqa.train --model clip
"""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from .data import (UNKNOWN_ANSWER, VQADataset, Vocabulary, load_samples, majority_answer,
                   select_split, verify_images)
from .models import MODEL_NAMES, create_model, trainable_parameters


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def cache_clip_features(model, samples, vocabulary, device, workers):
    """Encode a split once with the frozen CLIP encoders."""
    loader = DataLoader(VQADataset(samples, vocabulary, model.transform), batch_size=64,
                        num_workers=workers)
    images, texts, labels = [], [], []
    model.eval()
    for batch_images, questions, targets, _ in loader:
        image, text = model.encode(batch_images.to(device), questions)
        images.append(image.cpu())
        texts.append(text.cpu())
        labels.append(targets)
    return TensorDataset(torch.cat(images), torch.cat(texts), torch.cat(labels))


def run_epoch(model, loader, device, cached, optimizer=None):
    """One pass. Returns (mean loss over known answers, accuracy over all samples)."""
    training = optimizer is not None
    model.train(training)
    criterion = nn.CrossEntropyLoss(ignore_index=UNKNOWN_ANSWER, reduction="sum")
    loss_sum, known, correct, total = 0.0, 0, 0, 0
    with torch.set_grad_enabled(training):
        for batch in loader:
            if cached:
                image, text, targets = (t.to(device) for t in batch)
                logits = model.fuse(image, text)
            else:
                images, questions, targets, _ = batch
                targets = targets.to(device)
                logits = model(images.to(device), questions)
            n_known = int((targets != UNKNOWN_ANSWER).sum())
            loss = criterion(logits, targets)
            if training:
                optimizer.zero_grad()
                (loss / n_known).backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
            loss_sum += loss.item()
            known += n_known
            correct += int((logits.argmax(1) == targets).sum())
            total += len(targets)
    return loss_sum / max(known, 1), correct / total


def fit(model, name, parts, vocabulary, args, device):
    """Train, keep the best validation epoch, and return the history."""
    cached = name == "clip"
    make = ((lambda part: cache_clip_features(model, part, vocabulary, device, args.workers))
            if cached else (lambda part: VQADataset(part, vocabulary, model.transform)))
    workers = 0 if cached else args.workers
    options = dict(batch_size=args.batch_size, num_workers=workers, persistent_workers=workers > 0)
    # drop_last: BatchNorm cannot train on a final batch of one sample
    train = DataLoader(make(parts["train"]), shuffle=True, drop_last=True,
                       generator=torch.Generator().manual_seed(args.seed), **options)
    val = DataLoader(make(parts["val"]), **options)
    optimizer = torch.optim.Adam((p for p in model.parameters() if p.requires_grad), lr=args.lr)

    history, best, best_state = [], None, None
    for epoch in range(1, args.epochs + 1):
        start = time.perf_counter()
        train_loss, train_acc = run_epoch(model, train, device, cached, optimizer)
        val_loss, val_acc = run_epoch(model, val, device, cached)
        history.append({"epoch": epoch, "train_loss": train_loss, "train_accuracy": train_acc,
                        "val_loss": val_loss, "val_accuracy": val_acc,
                        "seconds": time.perf_counter() - start})
        print(f"{name} epoch {epoch}/{args.epochs}: train loss {train_loss:.3f} acc {train_acc:.3f}"
              f" | val loss {val_loss:.3f} acc {val_acc:.3f} | {history[-1]['seconds']:.0f}s",
              flush=True)
        key = (val_acc, -val_loss)
        if best is None or key > best[0]:
            best = (key, epoch)
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    return history, best[1], best_state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=MODEL_NAMES)
    parser.add_argument("--data", default="data/gqa_subset/samples.json")
    parser.add_argument("--split", default="splits/split.json")
    parser.add_argument("--runs", default="runs")
    parser.add_argument("--results", default="results")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()

    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    parts = select_split(load_samples(args.data), args.split)
    parts = {"train": parts["train"], "val": parts["val"]}
    print(f"All {verify_images(parts['train'] + parts['val'])} train/val images open correctly")
    vocabulary = Vocabulary.from_samples(parts["train"])
    print(f"{len(parts['train'])} train and {len(parts['val'])} val questions, "
          f"{vocabulary.size} words, {len(vocabulary.answers)} answers, "
          f"majority answer {majority_answer(parts['train'])!r}, device {device}")

    model = create_model(args.model, vocabulary).to(device)
    print(f"{args.model}: {trainable_parameters(model):,} trainable parameters")
    history, best_epoch, state = fit(model, args.model, parts, vocabulary, args, device)

    run_dir = Path(args.runs) / args.model
    run_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"model": args.model, "state": state, "vocabulary": vocabulary.to_dict(),
                "best_epoch": best_epoch}, run_dir / "best.pt")
    Path(args.results).mkdir(parents=True, exist_ok=True)
    record = {"model": args.model, "best_epoch": best_epoch, "device": device,
              "epochs": args.epochs, "batch_size": args.batch_size, "learning_rate": args.lr,
              "seed": args.seed, "history": history}
    (Path(args.results) / f"history_{args.model}.json").write_text(json.dumps(record, indent=2))
    print(f"Best epoch {best_epoch}; checkpoint saved to {run_dir / 'best.pt'}")


if __name__ == "__main__":
    main()
