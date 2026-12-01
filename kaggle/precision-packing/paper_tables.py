"""Rebuild the paper tables from the saved reader and judge outputs."""

import argparse
import json
import math
import random
import re
import statistics
from pathlib import Path


SOURCE = Path("C:/Projects/My git Resolve/kaggle")
DESTINATION = Path(__file__).resolve().parent
RESAMPLES = 10_000
SEED = 0
FULL = "4B full 8k"
CAPS = ("top3", "top5", "top10", "top20", "cut6")
ARMS_4B = ("top3", "top5", "cut4", "cut6", "top10", "top20",
           "control 4k", "top5 + near", "top5 + random")
READERS = {"0.6B": "out-0p6b", "1.7B": "out-1p7b"}
FAMILIES = {
    "A": [(f"4B {arm}", FULL) for arm in ARMS_4B],
    "B": [(f"4B top5 + {arm}", "4B distractor-run top5") for arm in ("near", "random")],
    "C": [(f"{reader} {cap}", f"{reader} full 8k") for reader in READERS for cap in CAPS],
}
WINNER_NOTE = (
    "The best caps in the reader-size sweep were selected post hoc by observed accuracy "
    "on these same questions. The 4B winner was cut6, the 0.6B winner was cut6, "
    "and the 1.7B winner was top3."
)
METHOD_NOTE = (
    "Pairs use identical question IDs. Differences are arm minus baseline in percentage "
    "points (pp). Fixed and broken count wrong-to-right and right-to-wrong changes. "
    "The 95% percentile intervals use 10,000 paired bootstrap samples with seed 0 "
    "per comparison. Sign tests are exact and two-sided. Holm correction runs once "
    "within each lettered family, pooling both readers in Family C."
)
ARM_NOTE = (
    "Accuracy uses the saved correctness flags. Verdicts are parsed as yes or no, "
    "ignoring case, surrounding whitespace, and one optional terminal period. "
    "Identical prompts use matching question IDs and sorted message IDs, the saved "
    "kernel's prompt deduplication key. Each arm uses its own reader's full 8k reference. "
    "An em dash indicates unavailable saved token estimates. The three saved 4B top5 "
    "copies agree on prompt keys, correctness and verdict validity. Family A uses the "
    "adaptive copy and Family B uses the distractor copy."
)


def jsonl(path):
    with path.open(encoding="utf-8") as stream:
        yield from map(json.loads, stream)


def prompt_ids(row):
    return tuple(sorted(row["ids"]))


def load_run(directory):
    shard_paths = sorted(p for p in directory.glob("answers_*.jsonl")
                         if re.fullmatch(r"answers_\d+\.jsonl", p.name))
    count_file = directory / "worker_count.txt"
    count = int(count_file.read_text()) if count_file.is_file() else 2
    if count < 1 or set(shard_paths) != {
        directory / f"answers_{i}.jsonl" for i in range(count)
    }:
        raise ValueError(f"Missing or unexpected judged-answer shards in {directory}")

    judged = {}
    for shard in shard_paths:
        for row in jsonl(shard):
            key = (row["qid"], prompt_ids(row))
            if key in judged or type(row["correct"]) is not bool:
                raise ValueError(f"Duplicate or invalid judged row for {key[0]} in {shard}")
            judged[key] = row

    arms = {}
    for row in jsonl(directory / "contexts.jsonl"):
        qid, ids = row["qid"], prompt_ids(row)
        arm_key = (row["adapter"], row["budget"])
        arm = arms.setdefault(arm_key, {})
        if qid in arm or (qid, ids) not in judged:
            raise ValueError(f"Duplicate context or missing judgment for {qid} in {directory}")
        judge = judged[qid, ids]
        verdict = str(judge.get("verdict", "")).strip().lower()
        arm[qid] = {
            "ids": ids,
            "correct": judge["correct"],
            "invalid_verdict": verdict.removesuffix(".") not in {"yes", "no"},
            "estimated_tokens": row.get("estimated_tokens"),
        }
    return arms


def paired_qids(arm, base):
    if not arm or arm.keys() != base.keys():
        raise ValueError("Expected equal, nonempty paired question sets")
    return sorted(arm)


def accuracy(arm):
    return 100 * statistics.mean(row["correct"] for row in arm.values())


def arm_stats(arm, full):
    qids = paired_qids(arm, full)
    tokens = [row["estimated_tokens"] for row in arm.values()
              if row["estimated_tokens"] is not None]
    same = sum(arm[qid]["ids"] == full[qid]["ids"] for qid in qids)
    return {
        "n": len(qids),
        "accuracy_pct": accuracy(arm),
        "mean_messages": statistics.mean(len(row["ids"]) for row in arm.values()),
        "mean_estimated_tokens": statistics.mean(tokens) if tokens else None,
        "estimated_tokens_n": len(tokens),
        "invalid_verdicts": sum(row["invalid_verdict"] for row in arm.values()),
        "identical_prompt_n": same,
        "identical_prompt_pct": 100 * same / len(qids),
    }


def sign_p(fixed, broken):
    n = fixed + broken
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(fixed, broken) + 1)) / 2**n)


def bootstrap_ci(differences):
    rng = random.Random(SEED)
    n = len(differences)
    sums = sorted(sum(rng.choices(differences, k=n)) for _ in range(RESAMPLES))
    low, high = (sums[math.ceil(p * RESAMPLES) - 1] for p in (0.025, 0.975))
    return [100 * low / n, 100 * high / n]


def compare(arm, base):
    qids = paired_qids(arm, base)
    differences = [arm[qid]["correct"] - base[qid]["correct"] for qid in qids]
    fixed, broken = differences.count(1), differences.count(-1)
    return {
        "n": len(qids),
        "arm_accuracy_pct": accuracy(arm),
        "baseline_accuracy_pct": accuracy(base),
        "difference_pp": 100 * statistics.mean(differences),
        "ci95_pp": bootstrap_ci(differences),
        "fixed": fixed,
        "broken": broken,
        "sign_p": sign_p(fixed, broken),
    }


def adjust_holm(rows):
    running = 0.0
    for index, row in enumerate(sorted(rows, key=lambda row: row["sign_p"])):
        running = min(1.0, max(running, (len(rows) - index) * row["sign_p"]))
        row["holm_p"] = running


def rebuild(source):
    arms, provenance = {}, {}

    def add_run(run, specs):
        saved = load_run(source / run)
        if saved.keys() != specs.keys():
            raise ValueError(f"Unexpected arms in {run}: {saved.keys() ^ specs.keys()}")
        for (adapter, budget), label in specs.items():
            arms[label] = saved[adapter, budget]
            provenance[label] = {"run": run, "adapter": adapter, "budget": budget}

    add_run("precision-packing/out-matched", {("full recent=0", 8000): FULL})
    add_run("precision-packing/out-adaptive", {
        (f"{arm} recent=0", 8000): f"4B {arm}" for arm in ("top3", "top5", "cut4", "cut6")
    })
    add_run("precision-packing/out", {
        ("control recent=0.5", 4000): "4B control 4k",
        ("top5 recent=0", 8000): "4B original-run top5",
        ("top10 recent=0", 8000): "4B top10",
        ("top20 recent=0", 8000): "4B top20",
    })
    add_run("precision-packing/out-distractor", {
        ("top5 recent=0", 8000): "4B distractor-run top5",
        ("top5+near20 recent=0", 8000): "4B top5 + near",
        ("top5+rand20 recent=0", 8000): "4B top5 + random",
    })
    for reader, run in READERS.items():
        specs = {(f"{cap} recent=0", 8000): f"{reader} {cap}" for cap in CAPS}
        specs["full recent=0", 8000] = f"{reader} full 8k"
        add_run(f"reader-size/{run}", specs)

    for copy in ("4B original-run top5", "4B distractor-run top5"):
        if arms[copy] != arms["4B top5"]:
            raise ValueError(f"{copy} differs from the adaptive-run top5")

    summaries = {}
    for label, arm in arms.items():
        reader = label.split()[0]
        full = f"{reader} full 8k"
        summaries[label] = {
            **provenance[label], "full_reference": full, **arm_stats(arm, arms[full]),
        }

    comparisons = {}
    for family, pairs in FAMILIES.items():
        rows = [{"arm": arm, "baseline": base, **compare(arms[arm], arms[base])}
                for arm, base in pairs]
        adjust_holm(rows)
        comparisons[family] = rows

    return {
        "source_root": source.as_posix(),
        "methods": METHOD_NOTE,
        "arm_metrics": ARM_NOTE,
        "bootstrap": {"resamples": RESAMPLES, "seed": SEED, "confidence_level": 0.95},
        "winner_selection": {
            "post_hoc": True,
            "arms": ["4B cut6", "0.6B cut6", "1.7B top3"],
            "description": WINNER_NOTE,
        },
        "families": comparisons,
        "arms": summaries,
    }


def markdown(tables):
    lines = ["# Paper statistical tables", "", METHOD_NOTE, "", WINNER_NOTE]
    titles = {
        "A": "4B arms versus full 8k",
        "B": "Distractor arms versus top5",
        "C": "Caps versus each reader's full 8k",
    }
    for family, rows in tables["families"].items():
        lines.extend([
            "", f"## Family {family} — {titles[family]}", "",
            "| Arm | Baseline | n | Arm accuracy (%) | Baseline accuracy (%) | Δ (pp) | 95% CI (pp) | Fixed | Broken | Sign-test p | Holm p |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for row in rows:
            low, high = row["ci95_pp"]
            lines.append(
                f"| {row['arm']} | {row['baseline']} | {row['n']} | "
                f"{row['arm_accuracy_pct']:.1f} | {row['baseline_accuracy_pct']:.1f} | "
                f"{row['difference_pp']:+.2f} | [{low:+.2f}, {high:+.2f}] | "
                f"{row['fixed']} | {row['broken']} | {row['sign_p']:#.3g} | "
                f"{row['holm_p']:.3g} |"
            )
    lines.extend([
        "", "## Arm diagnostics", "", ARM_NOTE, "",
        "| Arm | n | Accuracy (%) | Mean messages | Mean estimated tokens | Invalid verdicts | Identical prompts vs full (%) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for label, row in tables["arms"].items():
        tokens = row["mean_estimated_tokens"]
        token_display = "—" if tokens is None else f"{tokens:.1f}"
        lines.append(
            f"| {label} | {row['n']} | {row['accuracy_pct']:.1f} | {row['mean_messages']:.1f} | "
            f"{token_display} | {row['invalid_verdicts']} | {row['identical_prompt_pct']:.1f} |"
        )
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=SOURCE)
    parser.add_argument("--output-dir", type=Path, default=DESTINATION)
    args = parser.parse_args()
    tables = rebuild(args.source_root.resolve())
    (args.output_dir / "paper_tables.json").write_text(
        json.dumps(tables, indent=2) + "\n", encoding="utf-8", newline="\n",
    )
    (args.output_dir / "paper_tables.md").write_text(
        markdown(tables), encoding="utf-8", newline="\n",
    )


if __name__ == "__main__":
    main()
