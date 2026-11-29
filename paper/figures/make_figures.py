"""Build paper figures from saved Kaggle outputs in the main checkout."""

import json
from math import sqrt
from pathlib import Path
from statistics import NormalDist, mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

KAGGLE = Path("C:/Projects/My git Resolve/kaggle")
OUTPUT = Path(__file__).resolve().parent
BLUE = "#0072B2"
VERMILION = "#D55E00"


def read_json(path, sources):
    sources.add(path)
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path, sources):
    sources.add(path)
    with path.open(encoding="utf-8") as file:
        yield from (json.loads(line) for line in file if line.strip())


def context_key(row):
    return row["qid"], tuple(sorted(row["ids"]))


def load_packing(directory, sources):
    answers = {}
    for path in sorted(directory.glob("answers_[0-9]*.jsonl")):
        for row in read_jsonl(path, sources):
            key = context_key(row)
            verdict = row["correct"]
            if key in answers and answers[key] != verdict:
                raise ValueError(f"Conflicting judgments for {row['qid']} in {directory}")
            answers[key] = verdict

    arms = {}
    for row in read_jsonl(directory / "contexts.jsonl", sources):
        arm = arms.setdefault(f"{row['adapter']}|{row['budget']}", {})
        qid = row["qid"]
        if qid in arm:
            raise ValueError(f"Duplicate context for {qid} in {directory}")
        arm[qid] = (len(row["ids"]), row["recalled_all"], answers[context_key(row)])
    return arms


def save(fig, name):
    fig.savefig(OUTPUT / f"{name}.pdf")
    fig.savefig(OUTPUT / f"{name}.png", dpi=300)
    plt.close(fig)


def fig1(arms, summary):
    labels = ["top5", "top10", "top20", "full8k"]
    keys = [f"top{k} recent=0|8000" for k in (5, 10, 20)] + ["full recent=0|8000"]
    messages, accuracy, recall = [], [], []
    print("\nFig1 | Arm | n | Mean packed messages | Accuracy (%) | All-evidence recall (%)")
    for label, key in zip(labels, keys):
        counts, recalled, correct = zip(*arms[key].values())
        n = len(counts)
        acc, rec = 100 * mean(correct), 100 * mean(recalled)
        expected = summary[key]
        if (n, round(acc, 1), round(rec, 1)) != (
            expected["n"], expected["acc"], expected["recall_all"]
        ):
            raise ValueError(f"Saved outputs disagree with the summary for {key}")
        messages.append(mean(counts))
        accuracy.append(acc)
        recall.append(rec)
        print(f"     | {label} | {n} | {messages[-1]:.2f} | {acc:.2f} | {rec:.2f}")

    fig, ax = plt.subplots(figsize=(3.3, 2.3), layout="constrained")
    ax.plot(messages, accuracy, "o-", color=BLUE, label="Accuracy")
    ax.plot(messages, recall, "s--", color=VERMILION, label="All-evidence recall")
    for label, x, y in zip(labels, messages, accuracy):
        offset = 6 if label == "top20" else -7
        ax.annotate(label, (x, y), xytext=(0, offset), textcoords="offset points",
                    ha="center", va="bottom" if offset > 0 else "top")
    ax.set(xlabel="Mean packed messages", ylabel="Questions (%)")
    ax.margins(x=0.14, y=0.26)
    ax.xaxis.set_major_locator(MaxNLocator(5, integer=True))
    ax.legend(loc="upper left")
    save(fig, "fig1_precision_packing")


def wilson_interval(correct, n):
    z = NormalDist().inv_cdf(0.975)
    p = correct / n
    denominator = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denominator
    radius = z * sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denominator
    return 100 * (center - radius), 100 * (center + radius)


def fig2(top5, full):
    if top5.keys() != full.keys():
        raise ValueError("The top5 and full8k question sets differ")
    subset = [qid for qid in top5 if top5[qid][1] and full[qid][1]]
    n = len(subset)
    fig, ax = plt.subplots(figsize=(3.3, 2.3), layout="constrained")
    print("\nFig2 | Arm | n | Correct | Accuracy (%) | Wilson 95% CI (%)")
    for label, arm, color, marker in [
        ("top5", top5, BLUE, "o"), ("full8k", full, VERMILION, "s")
    ]:
        correct = sum(arm[qid][2] for qid in subset)
        acc = 100 * correct / n
        lo, hi = wilson_interval(correct, n)
        ax.errorbar(label, acc, yerr=[[acc - lo], [hi - acc]], fmt=marker,
                    color=color, capsize=4)
        print(f"     | {label} | {n} | {correct} | {acc:.2f} | [{lo:.2f}, {hi:.2f}]")
    ax.set(xlabel=f"Both contexts hold all evidence (n = {n})",
           ylabel="Accuracy (%)", title="Wilson 95% intervals", xlim=(-0.4, 1.4))
    ax.yaxis.set_major_locator(MaxNLocator(5))
    save(fig, "fig2_both_hold_evidence")


def fig3(sources):
    series = []
    for folder, key, label, budgets, style, color in [
        ("answer-accuracy", "recent+hybrid", "Recent + hybrid", (4000, 16000), "o-", BLUE),
        ("reranker", "hybrid+rerank N=100", "Rerank (N=100)", (4000, 8000), "s--", VERMILION),
    ]:
        path = KAGGLE / folder / "answer_accuracy_summary.json"
        summary = read_json(path, sources) if path.is_file() else {}
        points = []
        for budget in budgets:
            row = summary.get(f"{key}|{budget}", {})
            if {"acc", "recall_all"} <= row.keys():
                points.append((budget, row["recall_all"], row["acc"]))
        if points:
            series.append((label, style, color, points))

    if not series:
        print("\nFig3 skipped: no requested budget rows with accuracy and recall.")
        return
    fig, ax = plt.subplots(figsize=(3.3, 2.3), layout="constrained")
    print("\nFig3 | Method | Budget (tokens) | All-evidence recall (%) | Accuracy (%)")
    for label, style, color, points in series:
        _, recall, accuracy = zip(*points)
        ax.plot(recall, accuracy, style, color=color, label=label)
        for budget, rec, acc in points:
            ax.annotate(f"{budget // 1000}k", (rec, acc), xytext=(0, 5),
                        textcoords="offset points", ha="center")
            print(f"     | {label} | {budget} | {rec:.1f} | {acc:.1f}")
    ax.set(xlabel="All-evidence recall (%)", ylabel="Accuracy (%)")
    ax.margins(x=0.13, y=0.23)
    ax.legend(loc="upper left")
    save(fig, "fig3_recall_vs_accuracy")


def fig4(sources):
    """Accuracy by cap for each reader size (4B values come from the precision-packing summaries)."""
    small = {"0.6B": "summary_0p6b.json", "1.7B": "summary_1p7b.json"}
    paths = {k: KAGGLE / "reader-size" / v for k, v in small.items()}
    packing = KAGGLE / "precision-packing"
    four = [packing / "adaptive_summary_top5.json", packing / "precision_packing_summary.json",
            packing / "out-matched" / "contexts.jsonl"]
    if not all(p.is_file() for p in [*paths.values(), *four]):
        print("\nFig4 skipped: reader-size or 4B summaries missing.")
        return
    caps = [("top3", "top 3"), ("top5", "top 5"), ("cut6", "cut d=6"), ("top10", "top 10"),
            ("top20", "top 20"), ("full", "full")]
    curves = {}
    for reader, path in paths.items():
        d = read_json(path, sources)
        curves[reader] = [d[f"{c} recent=0|8000"]["acc"] for c, _ in caps]
    ad = read_json(four[0], sources)
    main_run = read_json(four[1], sources)
    full_arm = load_packing(packing / "out-matched", sources)["full recent=0|8000"]  # (n_msgs, all_ev, correct)
    full_acc = round(100 * sum(correct for _, _, correct in full_arm.values()) / len(full_arm), 1)
    curves["4B"] = [ad["top3 recent=0|8000"]["acc"], ad["top5 recent=0|8000"]["acc"],
                    ad["cut6 recent=0|8000"]["acc"], main_run["top10 recent=0|8000"]["acc"],
                    main_run["top20 recent=0|8000"]["acc"], full_acc]
    fig, ax = plt.subplots(figsize=(3.3, 2.4))
    for (reader, ys), colour, marker in zip(curves.items(), ("#0072B2", "#D55E00", "#009E73"), ("o", "s", "^")):
        ax.plot(range(len(caps)), ys, marker=marker, color=colour, label=reader)
        print(f"Fig4 {reader}: " + ", ".join(f"{c} {y}" for (c, _), y in zip(caps, ys)))
    ax.set_xticks(range(len(caps)), [label for _, label in caps], rotation=30, ha="right")
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(30, 75)
    ax.legend(title="Reader", frameon=False, fontsize=7, ncol=3)
    ax.grid(alpha=0.25)
    save(fig, "fig4_reader_size")


def main():
    plt.rcParams.update({
        "font.size": 8,
        "lines.linewidth": 1.2,
        "lines.markersize": 4,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "legend.frameon": False,
        "pdf.fonttype": 42,
    })
    sources = set()
    packing = KAGGLE / "precision-packing"
    summary = read_json(packing / "precision_packing_summary.json", sources)
    arms = load_packing(packing / "out", sources)
    arms.update(load_packing(packing / "out-matched", sources))
    fig1(arms, summary)
    fig2(arms["top5 recent=0|8000"], arms["full recent=0|8000"])
    fig3(sources)
    fig4(sources)
    print("\nSaved inputs read (relative to the main checkout's kaggle directory)")
    for path in sorted(sources):
        print(f"  {path.relative_to(KAGGLE).as_posix()}")


if __name__ == "__main__":
    main()
