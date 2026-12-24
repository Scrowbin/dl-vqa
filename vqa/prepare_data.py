"""Download one shard of GQA's balanced validation split and build the subset and its split.

    python -m vqa.prepare_data

Downloads about 509 MB: 483 MB of images and 26 MB of questions. If splits/split.json already
exists it is checked and kept, so everyone evaluates on the same questions.
"""
import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

from .data import load_samples, select_split, split_by_image, verify_images

REPO = "lmms-lab-encoder/GQA"  # parquet mirror of the official GQA release
REVISION = "a6e72d6e1b912da88af8b2f9eba05d5ea8ec2dd8"
IMAGES = "val_balanced_images/val-00000-of-00003.parquet"
QUESTIONS = "val_balanced_instructions/val-00000-of-00001.parquet"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="data/gqa_subset")
    parser.add_argument("--split", default="splits/split.json")
    parser.add_argument("--questions-per-image", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out = Path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    images_file, questions_file = (hf_hub_download(REPO, name, repo_type="dataset",
                                                   revision=REVISION)
                                   for name in (IMAGES, QUESTIONS))
    image_ids = set()
    for batch in pq.ParquetFile(images_file).iter_batches(batch_size=64):
        for row in batch.to_pylist():
            (out / "images" / f"{row['id']}.jpg").write_bytes(row["image"]["bytes"])
            image_ids.add(row["id"])

    by_image = defaultdict(list)
    columns = ["id", "imageId", "question", "answer", "types"]
    for row in pq.read_table(questions_file, columns=columns).to_pylist():
        if row["imageId"] in image_ids:
            by_image[row["imageId"]].append(row)
    rng, samples = random.Random(args.seed), []
    for image_id in sorted(by_image):
        rows = sorted(by_image[image_id], key=lambda r: r["id"])
        for row in rng.sample(rows, min(args.questions_per_image, len(rows))):
            samples.append({"question_id": row["id"], "image_id": image_id,
                            "image_path": f"images/{image_id}.jpg", "question": row["question"],
                            "answer": row["answer"], "question_type": row["types"]["structural"]})
    (out / "samples.json").write_text(json.dumps(samples), encoding="utf-8")

    samples = load_samples(out / "samples.json")
    print(f"All {verify_images(samples)} images open correctly; {len(samples)} questions")
    split_file = Path(args.split)
    if not split_file.exists():
        split_file.parent.mkdir(parents=True, exist_ok=True)
        split_file.write_text(json.dumps({
            "source": f"{REPO}@{REVISION}", "files": [IMAGES, QUESTIONS], "seed": args.seed,
            "questions_per_image": args.questions_per_image,
            "question_ids": split_by_image(samples, args.seed, 0.1, 0.2)}, indent=1))
    for name, part in select_split(samples, split_file).items():
        print(f"{name}: {len(part)} questions, {len({s['image_id'] for s in part})} images")


if __name__ == "__main__":
    main()
