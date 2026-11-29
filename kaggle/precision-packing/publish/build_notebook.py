"""Package the public Kaggle dataset and CPU notebook.

Run with --run to execute the generated notebook against the packaged data.
"""
import argparse
import json
import shutil
from pathlib import Path

import nbformat as nbf

HERE = Path(__file__).resolve().parent
SOURCE = Path("C:/Projects/My git Resolve/kaggle/precision-packing")
DATASET_ID = "deepanjalshukla95/lme-precision-packing-results"
REPO_URL = "https://github.com/Deepanjal-s/memory-recall-bench"
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

CELLS = [
    md(f"""# Can fewer passages improve answer accuracy?

Can a reader answer memory questions more accurately when it sees only the highest-ranked
hits? Top 5, 10, and 20 keep that many hits plus paired replies. Full 8k packs from the
entire ranking. These four arms share an 8k token cap and omit the recent-message window.
The 4k control reserves half its budget for recent messages.

**Setup.** Qwen3-4B-Instruct-2507 serves as reader and judge. MiniLM-L-6 re-ranks keyword
hits with a user-turn prior. The experiment covers 479 LongMemEval_s questions with evidence.
This CPU notebook analyzes saved contexts and judge verdicts.

[memory-recall-bench]({REPO_URL})"""),
    code("""import json
import math
import os
from pathlib import Path
from statistics import mean, median

import matplotlib.pyplot as plt


def results_directory():
    if "RESULTS_DIR" in os.environ:
        return Path(os.environ["RESULTS_DIR"])
    candidates = [
        Path("../data"),
        Path("data"),
        Path("kaggle/precision-packing/publish/data"),
        *sorted(Path("/kaggle/input").glob("**/lme-precision-packing-results")),
    ]
    for directory in candidates:
        if (directory / "main_contexts.jsonl").is_file():
            return directory
    raise FileNotFoundError("Locate the attached Kaggle dataset or set RESULTS_DIR to publish/data.")


DATA = results_directory()


def read_jsonl(path):
    with path.open(encoding="utf-8") as lines:
        for line in lines:
            if line.strip():
                yield json.loads(line)


def context_key(row):
    return row["qid"], tuple(sorted(row["ids"]))


def load_run(prefix):
    verdicts = {
        context_key(row): row["correct"]
        for path in sorted(DATA.glob(f"{prefix}_answers_*.jsonl"))
        for row in read_jsonl(path)
    }
    arms = {}
    for row in read_jsonl(DATA / f"{prefix}_contexts.jsonl"):
        row["correct"] = verdicts[context_key(row)]
        questions = arms.setdefault((row["adapter"], row["budget"]), {})
        if row["qid"] in questions:
            raise ValueError(f"Duplicate question in {prefix} contexts: {row['qid']}")
        questions[row["qid"]] = row
    return arms


main = load_run("main")
matched = load_run("matched")
FULL = "Full 8k"
arms = {
    "Top 5": main[("top5 recent=0", 8000)],
    "Top 10": main[("top10 recent=0", 8000)],
    "Top 20": main[("top20 recent=0", 8000)],
    FULL: matched[("full recent=0", 8000)],
    "Control 4k": main[("control recent=0.5", 4000)],
}
baseline = arms[FULL]
if not baseline or any(rows.keys() != baseline.keys() for rows in arms.values()):
    raise ValueError("All arms must contain the same nonempty set of questions.")
print(f"{len(baseline)} paired questions")"""),
    md("""## Accuracy, recall, and context size

All-evidence recall is the fraction of questions for which every evidence session contributed
at least one message. Mean messages counts all packed messages, including paired replies."""),
    code("""def percent(rows, field, questions):
    return 100 * mean(rows[qid][field] for qid in questions)


metrics = {}
print(f"{'Arm':<12} {'Accuracy (%)':>13} {'Recall (%)':>12} {'Mean messages':>15}")
for label, rows in arms.items():
    accuracy = percent(rows, "correct", rows)
    recall = percent(rows, "recalled_all", rows)
    messages = mean(len(row["ids"]) for row in rows.values())
    metrics[label] = accuracy, recall, messages
    print(f"{label:<12} {accuracy:13.1f} {recall:12.1f} {messages:15.1f}")"""),
    md("""## Paired accuracy versus full 8k

A win means the listed arm alone answered correctly. A loss means full 8k alone answered
correctly. The exact two-sided sign test uses only these discordant pairs. The exploratory Top 5
versus Full 8k comparison has an unadjusted p-value of 0.040 and is not significant after correction
for the four comparisons against Full 8k."""),
    code("""def sign_test(rows, reference, questions):
    wins = sum(rows[q]["correct"] and not reference[q]["correct"] for q in questions)
    losses = sum(reference[q]["correct"] and not rows[q]["correct"] for q in questions)
    n = wins + losses
    tail = sum(math.comb(n, i) for i in range(min(wins, losses) + 1)) / 2**n
    return wins, losses, min(1.0, 2 * tail)


print(f"{'Arm vs full 8k':<16} {'Wins':>5} {'Losses':>7} {'p':>8}")
for label, rows in arms.items():
    if label != FULL:
        wins, losses, p = sign_test(rows, baseline, baseline)
        print(f"{label:<16} {wins:5d} {losses:7d} {p:8.3f}")"""),
    md("""## When both contexts hold all the evidence

Split the top-5 and full-8k comparison by whether both arms retrieved all evidence."""),
    code("""top5 = arms["Top 5"]
both = [q for q in baseline if top5[q]["recalled_all"] and baseline[q]["recalled_all"]]
other = sorted(baseline.keys() - set(both))
print(f"{'Evidence in both contexts':<26} {'N':>4} {'Top 5 (%)':>10} {'Full 8k (%)':>12} "
      f"{'Wins':>5} {'Losses':>7} {'p':>8}")
for label, questions in [("All evidence", both), ("Missing in either arm", other)]:
    wins, losses, p = sign_test(top5, baseline, questions)
    top_accuracy = percent(top5, "correct", questions)
    full_accuracy = percent(baseline, "correct", questions)
    print(f"{label:<26} {len(questions):4d} {top_accuracy:10.1f} {full_accuracy:12.1f} "
          f"{wins:5d} {losses:7d} {p:8.3f}")"""),
    md("""**Caveats.** The experiment uses one 4B reader. The paired tables report
unadjusted p-values. The both-contexts evidence split is post-hoc."""),
    md("""## Adaptive cut

Among the top 30 re-ranked hits, keep those whose score is within d of the best score.
The score is the re-ranker logit plus the user-turn prior. Keep at least one and at
most 20 hits, then add their paired replies as usual. The experiment hard-coded d=4
and d=6 and tried no other values. All four arms use an 8k token cap and omit the
recent-message window.

The first paired comparison uses Top 5 from the adaptive run. The second uses
Full 8k from the matched run. Both use the exact two-sided sign test."""),
    code("""adaptive = load_run("adaptive")
adaptive_arms = {
    "Top 3": adaptive[("top3 recent=0", 8000)],
    "Top 5": adaptive[("top5 recent=0", 8000)],
    "Cut 4": adaptive[("cut4 recent=0", 8000)],
    "Cut 6": adaptive[("cut6 recent=0", 8000)],
}
if any(rows.keys() != baseline.keys() for rows in adaptive_arms.values()):
    raise ValueError("Adaptive and matched arms must contain the same questions.")

adaptive_metrics = {}
print(f"{'Adaptive arm':<12} {'Accuracy (%)':>13} {'Recall (%)':>12} "
      f"{'Mean messages':>15} {'Median messages':>16}")
for label, rows in adaptive_arms.items():
    accuracy = percent(rows, "correct", rows)
    recall = percent(rows, "recalled_all", rows)
    counts = [len(row["ids"]) for row in rows.values()]
    adaptive_metrics[label] = accuracy, recall, mean(counts)
    print(f"{label:<12} {accuracy:13.1f} {recall:12.1f} {mean(counts):15.1f} "
          f"{median(counts):16g}")"""),
    code("""for reference_label, reference in [
    ("Top 5 (adaptive run)", adaptive_arms["Top 5"]),
    ("Full 8k (matched run)", baseline),
]:
    print(f"Versus {reference_label}")
    print(f"{'Arm':<12} {'Wins':>5} {'Losses':>7} {'p':>8}")
    for label, rows in adaptive_arms.items():
        if rows is reference:
            continue
        wins, losses, p = sign_test(rows, reference, reference)
        print(f"{label:<12} {wins:5d} {losses:7d} {p:8.3f}")"""),
    md("""For Cut 6 versus Full 8k, an exploratory Bonferroni adjustment covers seven
comparisons against Full 8k. The family includes Top 3, 5, 10, and 20, Cut 4 and 6,
and the 4k control."""),
    code("""_, _, cut6_p = sign_test(adaptive_arms["Cut 6"], baseline, baseline)
adjusted_p = min(1.0, 7 * cut6_p)
print(f"Cut 6 vs Full 8k, raw p={cut6_p:.3f}, Bonferroni-adjusted p={adjusted_p:.3f}")"""),
    md("""The chart combines the original arm results with Top 3, Cut 4, and Cut 6
from the adaptive run."""),
    code("""chart_metrics = metrics | {
    label: adaptive_metrics[label] for label in ("Top 3", "Cut 4", "Cut 6")
}
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained", sharex=True)
for index, (ax, ylabel) in enumerate(zip(axes, ("Accuracy (%)", "All-evidence recall (%)"))):
    for label, values in chart_metrics.items():
        ax.scatter(values[2], values[index])
        offset = (5, 4)
        if label == "Top 5" or (label == "Cut 4" and index == 0):
            offset = (5, -11)
        ax.annotate(label, (values[2], values[index]), xytext=offset, textcoords="offset points")
    ax.margins(x=0.24, y=0.24)
    ax.set(xlabel="Mean packed messages", ylabel=ylabel)
    ax.grid(alpha=0.25)
if plt.get_backend().lower() == "agg":
    fig.canvas.draw()
else:
    plt.show()"""),
]


def write_json(path, payload):
    path.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")


def build():
    data = HERE / "data"
    data.mkdir(exist_ok=True)
    for prefix, directory in (
        ("main", SOURCE / "out"),
        ("matched", SOURCE / "out-matched"),
        ("adaptive", SOURCE / "out-adaptive"),
    ):
        answers = sorted(path for path in directory.glob("answers_*.jsonl")
                         if not path.name.startswith("answers_raw_"))
        if not answers:
            raise FileNotFoundError(f"No judged answer files in {directory}")
        for path in [directory / "contexts.jsonl", *answers]:
            shutil.copyfile(path, data / f"{prefix}_{path.name}")

    write_json(data / "dataset-metadata.json", {
        "id": DATASET_ID,
        "title": "LongMemEval precision packing results",
        "licenses": [{"name": "CC-BY-4.0"}],
        "description": (
            "Per-question packed message IDs, evidence recall flags, and judged answers "
            f"from {REPO_URL}. The main files cover the top-k arms and 4k control. "
            "The matched files cover the full 8k arm. "
            "The adaptive files cover top 3, top 5, cut 4, and cut 6."
        ),
    })

    out = HERE / "notebook"
    out.mkdir(exist_ok=True)
    name = "precision-packing.ipynb"
    notebook = nbf.v4.new_notebook(cells=CELLS, metadata={
        "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}
    })
    nbf.validate(notebook)
    nbf.write(notebook, out / name)
    write_json(out / "kernel-metadata.json", {
        "id": "deepanjalshukla95/fewer-better-passages-beat-more-context",
        "title": "Fewer, better passages beat more context",
        "code_file": name,
        "language": "python",
        "kernel_type": "notebook",
        "is_private": False,
        "enable_gpu": False,
        "enable_internet": False,
        "dataset_sources": [DATASET_ID],
        "competition_sources": [],
        "kernel_sources": [],
        "keywords": ["nlp", "retrieval"],
    })
    print("Wrote", out / name)
    return out / name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="Execute the generated notebook locally.")
    args = parser.parse_args()
    path = build()
    if args.run:
        import os

        import matplotlib

        matplotlib.use("Agg")
        os.environ["RESULTS_DIR"] = str(HERE / "data")
        namespace = {}
        for cell in nbf.read(path, as_version=4).cells:
            if cell.cell_type == "code":
                exec(cell.source, namespace)


if __name__ == "__main__":
    main()
