import json

import pytest
import torch
from PIL import Image

from vqa.data import (UNKNOWN_ANSWER, VQADataset, Vocabulary, check_no_image_overlap, load_samples,
                      majority_answer, select_split, split_by_image, verify_images)
from vqa.evaluate import load_checkpoint, mean_with_ci, predict, score
from vqa.models import MODEL_NAMES, create_model


@pytest.fixture
def dataset(tmp_path):
    """20 small solid-colour images with two questions each."""
    (tmp_path / "images").mkdir()
    rows = []
    for i in range(20):
        Image.new("RGB", (64, 48), (i * 12, 100, 255 - i * 12)).save(tmp_path / f"images/{i}.jpg")
        for j, (question, answer) in enumerate([("Is it red?", "yes" if i % 2 else "no"),
                                                ("What is this?", f"Thing {i % 3}.")]):
            rows.append({"question_id": f"{i}-{j}", "image_id": str(i),
                         "image_path": f"images/{i}.jpg", "question": question, "answer": answer})
    path = tmp_path / "samples.json"
    path.write_text(json.dumps(rows))
    return path


def test_missing_image_raises(dataset):
    samples = load_samples(dataset)
    assert verify_images(samples) == 20
    (dataset.parent / "images/3.jpg").unlink()
    with pytest.raises(RuntimeError, match="1 of 20 images failed"):
        verify_images(samples)
    vocabulary = Vocabulary.from_samples(samples)
    broken = [s for s in samples if s["image_id"] == "3"]
    with pytest.raises(FileNotFoundError):
        VQADataset(broken, vocabulary, lambda image: image)[0]


def test_corrupt_image_raises(dataset):
    (dataset.parent / "images/3.jpg").write_bytes(b"not an image")
    with pytest.raises(RuntimeError, match="1 of 20 images failed"):
        verify_images(load_samples(dataset))


def test_missing_or_empty_dataset_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_samples(tmp_path / "nothing.json")
    (tmp_path / "empty.json").write_text("[]")
    with pytest.raises(ValueError, match="no samples"):
        load_samples(tmp_path / "empty.json")


def test_splits_share_no_images_and_are_reproducible(dataset, tmp_path):
    samples = load_samples(dataset)
    split = split_by_image(samples, 42, 0.1, 0.2)
    assert split == split_by_image(samples, 42, 0.1, 0.2)
    assert sorted(sum(split.values(), [])) == sorted(s["question_id"] for s in samples)
    (tmp_path / "split.json").write_text(json.dumps({"question_ids": split}))
    parts = select_split(samples, tmp_path / "split.json")
    images = {name: {s["image_id"] for s in part} for name, part in parts.items()}
    assert [len(images[n]) for n in ("train", "val", "test")] == [14, 2, 4]
    assert not images["train"] & images["test"] and not images["val"] & images["test"]
    assert not images["train"] & images["val"]
    with pytest.raises(ValueError, match="in both"):
        check_no_image_overlap({"train": samples, "test": samples[:1]})


def test_vocabulary_uses_training_answers_only(dataset):
    samples = load_samples(dataset)
    vocabulary = Vocabulary.from_samples(samples)
    # capitals and full stops must not turn an answer into another class
    assert vocabulary.answers[vocabulary.encode_answer("Thing 1.")] == "thing 1"
    assert vocabulary.encode_answer("never seen") == UNKNOWN_ANSWER
    assert majority_answer(samples) == "no"


def test_unseen_answer_counts_as_wrong():
    samples = [{"image_id": "1", "answer": "giraffe"}, {"image_id": "2", "answer": "yes"}]
    result = score(samples, ["yes", "yes"], "yes")
    assert (result["accuracy"], result["n"], result["gain_over_majority"]) == (0.5, 2, 0)


def test_confidence_interval_widens_when_questions_share_an_image():
    values = [1, 1, 0, 0] * 25
    _, independent = mean_with_ci(values, range(100))
    _, clustered = mean_with_ci(values, [i // 2 for i in range(100)])
    assert independent[1] - independent[0] == pytest.approx(2 * 1.96 * 0.0502519, abs=1e-5)
    assert clustered[1] - clustered[0] > independent[1] - independent[0]


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_same_checkpoint_gives_same_accuracy_twice(name, dataset, tmp_path):
    """Random weights (no download); checks saving, loading, eval mode and determinism."""
    samples = load_samples(dataset)
    vocabulary = Vocabulary.from_samples(samples)
    torch.manual_seed(0)
    model = create_model(name, vocabulary, pretrained=False)
    path = tmp_path / "best.pt"
    torch.save({"model": name, "state": model.state_dict(), "best_epoch": 1,
                "vocabulary": vocabulary.to_dict()}, path)
    runs = []
    for _ in range(2):
        loaded, loaded_vocabulary, _ = load_checkpoint(path, pretrained=False)
        assert not loaded.training
        predictions = predict(loaded, samples, loaded_vocabulary)
        runs.append((predictions, score(samples, predictions, "no")["accuracy"]))
    assert runs[0] == runs[1]
    assert len(runs[0][0]) == len(samples)
