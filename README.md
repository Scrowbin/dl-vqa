# Visual question answering on a GQA subset

Three PyTorch models answer questions about images, compared on a held-out test set against always
giving the most common answer.

> **Correction.** An earlier version of this project, including the original report and slides, contained
> placeholder evaluation numbers that were randomly generated. They were not real results. This version
> replaces them with measured results on a held-out test set.

## Results

<!-- RESULTS:START -->
Test split: 1,363 questions about 682 images. The models choose among 605 answers seen in training. 93 test questions have an answer that never appears in training; they count as wrong.

| Model | Test accuracy | 95% CI | Gain over majority, points (95% CI) | Trainable parameters | Latency, median (p95) |
|---|---|---|---|---|---|
| Majority answer | 18.0% (246/1363) | 16.0% to 20.1% | – | – | – |
| ResNet50 + LSTM | 29.9% (407/1363) | 27.4% to 32.3% | +11.8 (+8.9 to +14.8) | 20.89 M | 7 ms (7 ms) |
| ResNet50 + BERT | 30.6% (417/1363) | 28.1% to 33.1% | +12.5 (+10.2 to +14.9) | 85.91 M | 18 ms (26 ms) |
| Frozen CLIP + gated fusion | 29.0% (395/1363) | 26.5% to 31.5% | +10.9 (+8.2 to +13.6) | 1.14 M | 19 ms (25 ms) |

Accuracy by question type:

| Model | choose (n=164) | compare (n=41) | logical (n=159) | query (n=701) | verify (n=298) |
|---|---|---|---|---|---|
| Majority answer | 0.0% | 43.9% | 42.8% | 0.0% | 53.7% |
| ResNet50 + LSTM | 32.3% | 43.9% | 57.9% | 12.7% | 52.0% |
| ResNet50 + BERT | 26.8% | 41.5% | 45.9% | 17.1% | 54.7% |
| Frozen CLIP + gated fusion | 22.0% | 39.0% | 60.4% | 13.1% | 52.0% |

The majority baseline always answers "no". Intervals are clustered by image. Latency covers tokenisation and the forward pass, not image decoding, at batch size 1: 100 timed runs after 10 warm-up runs on Tesla T4.

**Question-only baseline: 25.5%** (347/1363, 95% CI 23.1% to 27.8%). It answers from the question's first two words, using the most common training answer, and never sees the image.

| Paired comparison | Difference in accuracy, points (95% CI) |
|---|---|
| ResNet50 + LSTM minus Question-only | +4.4 (+1.6 to +7.2) |
| ResNet50 + BERT minus Question-only | +5.1 (+2.2 to +8.0) |
| Frozen CLIP + gated fusion minus Question-only | +3.5 (+0.8 to +6.2) |
| ResNet50 + BERT minus ResNet50 + LSTM | +0.7 (-2.1 to +3.5) |
| Frozen CLIP + gated fusion minus ResNet50 + LSTM | -0.9 (-3.6 to +1.9) |
| Frozen CLIP + gated fusion minus ResNet50 + BERT | -1.6 (-4.4 to +1.2) |
<!-- RESULTS:END -->

![Test accuracy with 95% confidence intervals](results/accuracy.png)

**What this shows**

- All three models beat the majority answer, but only by a few points over guessing from the wording of the
  question. Most of what they learned appears to be language patterns rather than visual understanding.
- The three models cannot be told apart: every interval for the difference between two models includes 0.
- On yes/no `verify` questions, all three score about the same as always answering "no".
- Training accuracy keeps rising while validation accuracy flattens, so the trained image and text encoders
  overfit this small dataset (see `results/training_curves.png`).

The question-only baseline was added after the test results were known. It has no tuned settings.

## Data and splits

The data is one shard of the balanced validation split of [GQA](https://cs.stanford.edu/people/dorarad/gqa/)
(Hudson and Manning, 2019), downloaded from a pinned revision of a
[Hugging Face mirror](https://huggingface.co/datasets/lmms-lab-encoder/GQA). GQA's images come from
[Visual Genome](https://homes.cs.washington.edu/~ranjay/visualgenome/), licensed under CC BY 4.0. The
dataset is not included in this repository.

- Up to two questions are sampled per image with a fixed seed.
- Images are split 70/10/20 into train, validation and test. No image appears in two splits.
- `splits/split.json` stores the question IDs and the seed.
- Question and answer vocabularies come from the training split only.
- Every image is decoded before training. One that fails to open stops the run.

## Models

| Name | Image encoder | Question encoder | Fusion |
|---|---|---|---|
| `baseline` | ResNet50, last 50 parameter tensors trained | Embedding + LSTM | Concatenation + MLP |
| `bert` | ResNet50, last 50 parameter tensors trained | BERT base, first 6 layers frozen | Concatenation + MLP |
| `clip` | CLIP ViT-B/32, frozen | CLIP text encoder, frozen | Gated fusion + MLP |

All use Adam, learning rate 1e-4, batch size 8 and 15 epochs, as in the original project. The epoch with the
best validation accuracy is kept, and the test split is used once, at the end.

Defects fixed from the original version:

- BERT received word IDs from the project's own vocabulary instead of BERT's tokenizer, so it did not see
  the actual questions.
- CLIP was built with standard GELU, but its weights were trained with QuickGELU.
- An answer containing capitals or full stops was silently relabelled as class 0.
- An image that failed to load was silently replaced with random noise.
- There was no held-out data.

## Reproduce

The published results come from a Colab Tesla T4, where training took about 31 minutes. The data command downloads about 509 MB of data; training also downloads the
pretrained ResNet50, BERT and CLIP weights.

```bash
pip install -r requirements.txt
python -m vqa.prepare_data
python -m vqa.train --model baseline
python -m vqa.train --model bert
python -m vqa.train --model clip
python -m vqa.evaluate
python -m vqa.analyze
python -m vqa.report
pytest
```

`vqa.evaluate` writes `results/metrics.json` and one CSV of predictions per model. `vqa.analyze`
adds the question-only baseline and paired differences. `vqa.report` generates the tables above and all charts from those files. `VQA.ipynb` walks through the results.

## Limitations

- The subset is a small part of GQA, so the scores are not comparable with published GQA results.
- Answers are chosen from those seen in training. The models cannot produce any other answer.
- Each model is trained with one seed, so small differences between models may be noise.
- Whether each model uses the image was not tested directly, for example by swapping images between questions.
- The baseline's LSTM also reads padding tokens, as in the original design.

## License and credits

Code: Apache-2.0 (see `LICENSE`). This began as a group course project.
