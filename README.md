# Visual question answering on a GQA subset

Three PyTorch models answer questions about images, compared on a held-out test set against always
giving the most common answer.

> **Correction.** An earlier version of this project, including the original report and slides, contained
> placeholder evaluation numbers that were randomly generated. They were not real results. This version
> replaces them with measured results on a held-out test set.

## Results

<!-- RESULTS:START -->
**Not run yet.** No results are reported until the evaluation has been run and its output saved in `results/`.
<!-- RESULTS:END -->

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

Tested with Python 3.11. The first command downloads about 509 MB of data; training also downloads the
pretrained ResNet50, BERT and CLIP weights.

```bash
pip install -r requirements.txt
python -m vqa.prepare_data
python -m vqa.train --model baseline
python -m vqa.train --model bert
python -m vqa.train --model clip
python -m vqa.evaluate
python -m vqa.report
pytest
```

`vqa.evaluate` writes `results/metrics.json` and one CSV of predictions per model. `vqa.report` generates the
tables above and all charts from those files. `VQA.ipynb` walks through the results.

## Limitations

- The subset is a small part of GQA, so the scores are not comparable with published GQA results.
- Answers are chosen from those seen in training. The models cannot produce any other answer.
- Each model is trained with one seed, so small differences between models may be noise.
- The baseline's LSTM also reads padding tokens, as in the original design.

## License and credits

Code: Apache-2.0 (see `LICENSE`). This began as a group course project.
