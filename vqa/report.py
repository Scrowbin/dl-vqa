"""Generate every table and chart from the saved result files.

    python -m vqa.report

Reads results/metrics.json, analysis.json and history_<model>.json. Writes results/*.png and the block
between the RESULTS markers in README.md.
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

START, END = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"
LABELS = {"majority": "Majority answer", "baseline": "ResNet50 + LSTM", "bert": "ResNet50 + BERT",
          "clip": "Frozen CLIP + gated fusion"}
COLOR = "#2a6fbb"


def percent(value):
    return f"{100 * value:.1f}%"


def analysis_markdown(analysis):
    def points(d):
        low, high = d["ci95"]
        return f"{100 * d['difference']:+.1f} ({100 * low:+.1f} to {100 * high:+.1f})"

    q = analysis["question_only"]
    lines = [f"**Question-only baseline: {percent(q['accuracy'])}** ({q['correct']}/{q['n']}, 95% CI "
             f"{percent(q['ci95'][0])} to {percent(q['ci95'][1])}). It answers from the question's "
             "first two words, using the most common training answer, and never sees the image.", "",
             "| Paired comparison | Difference in accuracy, points (95% CI) |", "|---|---|"]
    names = {**LABELS, "question_only": "Question-only"}
    for pair, d in analysis["paired_differences"].items():
        a, b = pair.split(" minus ")
        lines.append(f"| {names[a]} minus {names[b]} | {points(d)} |")
    return "\n".join(lines)


def results_markdown(metrics):
    lines = [f"Test split: {metrics['test_questions']:,} questions about {metrics['test_images']:,} "
             f"images. The models choose among {metrics['answer_classes']:,} answers seen in training. "
             f"{metrics['test_answers_not_in_training']} test questions have an answer that never "
             "appears in training; they count as wrong.", "",
             "| Model | Test accuracy | 95% CI | Gain over majority, points (95% CI) "
             "| Trainable parameters | Latency, median (p95) |",
             "|---|---|---|---|---|---|"]
    for name, m in metrics["models"].items():
        low, high = m["ci95"]
        gain = params = latency = "–"
        if name != "majority":
            g_low, g_high = m["gain_ci95"]
            gain = f"{100 * m['gain_over_majority']:+.1f} ({100 * g_low:+.1f} to {100 * g_high:+.1f})"
            params = f"{m['trainable_parameters'] / 1e6:.2f} M"
            latency = f"{m['latency']['median_ms']:.0f} ms ({m['latency']['p95_ms']:.0f} ms)"
        lines.append(f"| {LABELS[name]} | {percent(m['accuracy'])} ({m['correct']}/{m['n']}) "
                     f"| {percent(low)} to {percent(high)} | {gain} | {params} | {latency} |")
    types = metrics["models"]["majority"]["by_question_type"]
    lines += ["", "Accuracy by question type:", "",
              "| Model | " + " | ".join(f"{t} (n={v['n']})" for t, v in types.items()) + " |",
              "|---" * (len(types) + 1) + "|"]
    for name, m in metrics["models"].items():
        cells = [percent(m["by_question_type"][t]["accuracy"]) for t in types]
        lines.append(f"| {LABELS[name]} | " + " | ".join(cells) + " |")
    timed = [m["latency"] for m in metrics["models"].values() if "latency" in m]
    if timed:
        hw = metrics["hardware"]
        device = hw["gpu"] or f"{hw['cpu']} ({hw['threads']} threads)"
        lines += ["", f"The majority baseline always answers \"{metrics['majority_answer']}\". Intervals "
                  "are clustered by image. Latency covers tokenisation and the forward pass, not image "
                  f"decoding, at batch size {timed[0]['batch_size']}: {timed[0]['timed_runs']} timed "
                  f"runs after {timed[0]['warmup_runs']} warm-up runs on {device}."]
    return "\n".join(lines)


def update_readme(path, block):
    text = path.read_text(encoding="utf-8")
    before, rest = text.split(START)
    _, after = rest.split(END)
    path.write_text(f"{before}{START}\n{block}\n{END}{after}", encoding="utf-8")


def plot_accuracy(metrics, path):
    names = list(metrics["models"])
    values = [100 * metrics["models"][n]["accuracy"] for n in names]
    low = [v - 100 * metrics["models"][n]["ci95"][0] for v, n in zip(values, names)]
    high = [100 * metrics["models"][n]["ci95"][1] - v for v, n in zip(values, names)]
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.barh([LABELS[n] for n in names], values, xerr=[low, high], color=COLOR, height=0.6,
            error_kw={"ecolor": "#333333", "capsize": 3})
    for y, (v, h) in enumerate(zip(values, high)):
        ax.text(v + h + 1, y, f"{v:.1f}%", va="center")
    ax.invert_yaxis()
    ax.set_xlim(0, max(v + h for v, h in zip(values, high)) * 1.2)
    ax.set_xlabel(f"Test accuracy, % (n = {metrics['test_questions']}, bars show 95% CI)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_history(histories, path):
    fig, axes = plt.subplots(1, len(histories), figsize=(4 * len(histories), 3), sharey=True,
                             squeeze=False)
    for ax, h in zip(axes[0], histories):
        epochs = [e["epoch"] for e in h["history"]]
        ax.plot(epochs, [100 * e["train_accuracy"] for e in h["history"]], "--", color="#888888",
                label="train")
        ax.plot(epochs, [100 * e["val_accuracy"] for e in h["history"]], color=COLOR,
                label="validation")
        ax.axvline(h["best_epoch"], color="#333333", linewidth=0.8, linestyle=":")
        ax.set_title(LABELS[h["model"]])
        ax.set_xlabel("Epoch (dotted: selected)")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0][0].set_ylabel("Accuracy, %")
    axes[0][0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", default="results")
    parser.add_argument("--readme", default="README.md")
    args = parser.parse_args()
    results = Path(args.results)
    metrics = json.loads((results / "metrics.json").read_text(encoding="utf-8"))
    histories = [json.loads((results / f"history_{n}.json").read_text(encoding="utf-8"))
                 for n in metrics["models"] if n != "majority"]
    analysis = json.loads((results / "analysis.json").read_text(encoding="utf-8"))
    update_readme(Path(args.readme), f"{results_markdown(metrics)}\n\n{analysis_markdown(analysis)}")
    plot_accuracy(metrics, results / "accuracy.png")
    if histories:
        plot_history(histories, results / "training_curves.png")
    print("README results and charts updated")


if __name__ == "__main__":
    main()
