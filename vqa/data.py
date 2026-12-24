"""Dataset loading, splitting and vocabularies.

Nothing here hides a failure: a missing dataset file, a missing field or an image that
does not open raises an exception.
"""
import json
import random
from collections import Counter
from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset

PAD, UNK = 0, 1
UNKNOWN_ANSWER = -1  # label of an answer that is not in the training vocabulary
REQUIRED_FIELDS = ("question_id", "image_id", "image_path", "question", "answer")


def clean_text(text):
    """Lowercase and strip '?' and '.', as the original notebook did."""
    return str(text).lower().replace("?", "").replace(".", "").strip()


def load_samples(json_path):
    """Read the sample list. Relative image paths are resolved against the JSON's folder."""
    json_path = Path(json_path)
    with open(json_path, encoding="utf-8") as f:
        samples = json.load(f)
    if not samples:
        raise ValueError(f"{json_path} contains no samples")
    for i, sample in enumerate(samples):
        missing = [k for k in REQUIRED_FIELDS if k not in sample]
        if missing:
            raise ValueError(f"{json_path}: sample {i} has no field(s) {missing}")
        sample["image_path"] = str(json_path.parent / sample["image_path"])
    return samples


def load_image(path):
    """Open an image fully. Any failure is raised, never replaced by a placeholder."""
    with Image.open(path) as image:
        return image.convert("RGB")


def verify_images(samples):
    """Decode every distinct image once and return how many there are."""
    paths = sorted({s["image_path"] for s in samples})
    failures = []
    for path in paths:
        try:
            load_image(path)
        except Exception as error:
            failures.append(f"{path}: {error}")
    if failures:
        shown = "\n  ".join(failures[:10])
        raise RuntimeError(f"{len(failures)} of {len(paths)} images failed to open:\n  {shown}")
    return len(paths)


def split_by_image(samples, seed, val_fraction, test_fraction):
    """Assign whole images to train/val/test. Returns {split: [question ids]}."""
    images = sorted({s["image_id"] for s in samples})
    random.Random(seed).shuffle(images)
    n_val, n_test = round(len(images) * val_fraction), round(len(images) * test_fraction)
    if min(n_val, n_test, len(images) - n_val - n_test) < 1:
        raise ValueError(f"{len(images)} images are too few for this split")
    where = {im: "test" if i < n_test else "val" if i < n_test + n_val else "train"
             for i, im in enumerate(images)}
    split = {"train": [], "val": [], "test": []}
    for s in samples:
        split[where[s["image_id"]]].append(s["question_id"])
    return split


def select_split(samples, split_file):
    """Return {split: [samples]} for a saved split file, checking that it matches the data."""
    with open(split_file, encoding="utf-8") as f:
        ids = json.load(f)["question_ids"]
    by_id = {s["question_id"]: s for s in samples}
    missing = [q for part in ids.values() for q in part if q not in by_id]
    if missing:
        raise ValueError(f"{len(missing)} question ids in {split_file} are not in the dataset")
    parts = {name: [by_id[q] for q in part] for name, part in ids.items()}
    check_no_image_overlap(parts)
    return parts


def check_no_image_overlap(parts):
    images = {name: {s["image_id"] for s in part} for name, part in parts.items()}
    names = sorted(images)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            shared = images[a] & images[b]
            if shared:
                raise ValueError(f"{len(shared)} images are in both {a} and {b}")


class Vocabulary:
    """Question words and answer classes, built from the training split only."""

    def __init__(self, words, answers):
        self.words, self.answers = list(words), list(answers)
        self.word_index = {w: i + 2 for i, w in enumerate(self.words)}
        self.answer_index = {a: i for i, a in enumerate(self.answers)}

    @classmethod
    def from_samples(cls, train_samples):
        words = sorted({w for s in train_samples for w in clean_text(s["question"]).split()})
        answers = sorted({clean_text(s["answer"]) for s in train_samples})
        return cls(words, answers)

    @property
    def size(self):
        return len(self.words) + 2

    def encode_question(self, text, max_length=20):
        ids = [self.word_index.get(w, UNK) for w in clean_text(text).split()[:max_length]]
        return ids + [PAD] * (max_length - len(ids))

    def encode_answer(self, text):
        return self.answer_index.get(clean_text(text), UNKNOWN_ANSWER)

    def to_dict(self):
        return {"words": self.words, "answers": self.answers}


def majority_answer(train_samples):
    """Most common training answer (alphabetical order breaks ties)."""
    counts = Counter(clean_text(s["answer"]) for s in train_samples)
    return min(counts, key=lambda a: (-counts[a], a))


class VQADataset(Dataset):
    """Yields (image tensor, question text, answer label, position in `samples`)."""

    def __init__(self, samples, vocabulary, transform):
        self.samples, self.vocabulary, self.transform = samples, vocabulary, transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        s = self.samples[i]
        return (self.transform(load_image(s["image_path"])), s["question"],
                self.vocabulary.encode_answer(s["answer"]), i)
