"""Describe paired errors using saved precision-packing runs and LongMemEval."""

import json
from collections import Counter
from pathlib import Path
from statistics import mean, median
from textwrap import shorten

from paper_tables import SOURCE, jsonl, load_run, paired_qids, prompt_ids


RUN_ROOT = SOURCE / "precision-packing"
DATASET = SOURCE / "longmemeval-full/data/longmemeval_s_cleaned.json"
OUTCOMES = ("fixed", "broken", "both_correct", "neither_correct")
RETENTION = ("both_all", "arm_only_all", "baseline_only_all", "neither_all")
OUTCOME_STATES = dict(zip(
    ((True, False), (False, True), (True, True), (False, False)), OUTCOMES
))
RETENTION_STATES = dict(zip(
    ((True, True), (True, False), (False, True), (False, False)), RETENTION
))
COMPARISONS = (
    ("cut6", "full 8k", 61, 31),
    ("top5 + random", "top5", 27, 48),
    ("top5 + near", "top5", 22, 52),
)
ARMS = {
    "cut6": ("out-adaptive", "cut6 recent=0"),
    "full 8k": ("out-matched", "full recent=0"),
    "top5": ("out-distractor", "top5 recent=0"),
    "top5 + random": ("out-distractor", "top5+rand20 recent=0"),
    "top5 + near": ("out-distractor", "top5+near20 recent=0"),
}
METHOD = (
    "Post hoc, descriptive analysis of saved 4B outputs. Fixed means the arm alone "
    "was correct and broken means the baseline alone was correct, using saved judge "
    "correctness flags. Each axis crosses two binary indicators, giving four states "
    "per axis. All evidence means at least one has_answer turn from every session "
    "with a marked turn. Position is the zero-based index of the first retained "
    "evidence message divided by the number of history messages, excluding headers "
    "and prompt text. Rendering orders sessions by date with haystack order as the "
    "tie-breaker and orders turns by numeric index. Deltas are arm minus baseline."
)
EXAMPLE_METHOD = (
    "Examples are illustrative post hoc selections. For each requested outcome, "
    "the first two question IDs with full evidence in both contexts are shown. "
    "Whitespace is collapsed and each text field is limited to 240 characters."
)


def load_arms():
    arms = {}
    for run in sorted({run for run, _ in ARMS.values()}):
        directory = RUN_ROOT / run
        saved = load_run(directory)
        worker_file = directory / "worker_count.txt"
        workers = int(worker_file.read_text()) if worker_file.is_file() else 2
        judged = {
            (row["qid"], prompt_ids(row)): row
            for worker in range(workers)
            for row in jsonl(directory / f"answers_{worker}.jsonl")
        }
        contexts = {
            (row["adapter"], row["budget"], row["qid"]): row
            for row in jsonl(directory / "contexts.jsonl")
        }
        for label, (arm_run, adapter) in ARMS.items():
            if arm_run == run:
                arms[label] = {
                    qid: {**contexts[adapter, 8000, qid], **judged[qid, row["ids"]]}
                    for qid, row in saved[adapter, 8000].items()
                }
    return arms


def messages(question):
    order, groups = {}, {}
    sessions = zip(question["haystack_session_ids"], question["haystack_dates"],
                   question["haystack_sessions"], strict=True)
    first_session = {}
    for session_index, (sid, date, turns) in enumerate(sessions):
        session_key = first_session.setdefault(sid, (date, session_index))
        for turn_index, turn in enumerate(turns):
            mid = f"{sid or f's{session_index}'}:{turn_index}"
            order[mid] = (*session_key, turn_index)
            if turn.get("has_answer"):
                groups.setdefault(str(sid or session_index), set()).add(mid)
    return order, groups.values()


def context_metrics(row, order, groups):
    ids = sorted(row["ids"], key=order.__getitem__)
    evidence = set().union(*groups)
    all_evidence = all(group.intersection(ids) for group in groups)
    index = next((i for i, mid in enumerate(ids) if mid in evidence), None)
    if all_evidence != row["recalled_all"] or (index is not None) != row["recalled"]:
        raise ValueError(f"Evidence flags differ from saved context for {row['qid']}")
    return {
        "all_evidence": all_evidence,
        "messages": len(ids),
        "first_evidence_index": index,
        "first_evidence_position": None if index is None else index / len(ids),
    }


def summarize(pairs):
    return {
        metric: {
            label: {"mean": mean(values), "median": median(values)} if values else None
            for label, values in (
                ("arm", [arm[metric] for arm, _ in pairs]),
                ("baseline", [base[metric] for _, base in pairs]),
                ("delta", [arm[metric] - base[metric] for arm, base in pairs]),
            )
        }
        for metric in ("first_evidence_position", "messages")
    }


def excerpt(value):
    return shorten(str(value), width=240, placeholder=" …")


def compare(spec, arms, questions):
    arm_label, base_label, expected_fixed, expected_broken = spec
    arm, base = arms[arm_label], arms[base_label]
    qids = paired_qids(arm, base)
    matrix = {outcome: dict.fromkeys(RETENTION, 0) for outcome in OUTCOMES}
    by_type = {}
    eligible = {"fixed": [], "broken": []}
    examples = []
    requested = {"fixed", "broken"} if arm_label == "cut6" else (
        {"broken"} if arm_label == "top5 + random" else set()
    )
    example_counts = Counter()
    for qid in qids:
        question, order, groups = questions[qid]
        a, b = arm[qid], base[qid]
        outcome = OUTCOME_STATES[a["correct"], b["correct"]]
        am, bm = (context_metrics(row, order, groups) for row in (a, b))
        retention = RETENTION_STATES[am["all_evidence"], bm["all_evidence"]]
        matrix[outcome][retention] += 1
        kind = question["question_type"]
        by_type.setdefault(kind, dict.fromkeys(OUTCOMES, 0))[outcome] += 1
        if retention == "both_all" and outcome in eligible:
            eligible[outcome].append((am, bm))
            if outcome in requested and example_counts[outcome] < 2:
                examples.append({
                    "qid": qid, "question_type": kind, "outcome": outcome,
                    "question": excerpt(question["question"]),
                    "gold": excerpt(question["answer"]),
                    "arm": {**am, "answer": excerpt(a["answer"]), "verdict": a["verdict"]},
                    "baseline": {**bm, "answer": excerpt(b["answer"]), "verdict": b["verdict"]},
                })
                example_counts[outcome] += 1

    totals = {outcome: sum(row.values()) for outcome, row in matrix.items()}
    if (len(qids), totals["fixed"], totals["broken"]) != (479, expected_fixed, expected_broken):
        raise ValueError(f"Unexpected paired counts for {arm_label}: {totals}")
    if any(example_counts[outcome] != 2 for outcome in requested):
        raise ValueError(f"Missing illustrative examples for {arm_label}")
    return {
        "arm": arm_label, "baseline": base_label, "n": len(qids),
        "outcomes": totals, "outcome_by_retention": matrix,
        "by_question_type": dict(sorted(by_type.items())),
        "position_and_length_when_both_all": {
            outcome: {"n": len(pairs), **summarize(pairs)}
            for outcome, pairs in eligible.items()
        },
        "examples": sorted(examples, key=lambda row: OUTCOMES.index(row["outcome"])),
    }


def table(headers, rows):
    return [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
        *("| " + " | ".join(map(str, row)) + " |" for row in rows),
    ]


def markdown(report):
    lines = ["# Paired error analysis", "", METHOD]
    outcome_labels = ["Fixed", "Broken", "Both correct", "Neither correct"]
    for result in report["comparisons"]:
        lines.extend([
            "", f"## {result['arm']} vs {result['baseline']}", "",
            f"{result['n']} paired questions.", "",
            *table(
                ["Paired outcome", "All in both", "All in arm only",
                 "All in baseline only", "All in neither", "Total"],
                [[label, *row.values(), sum(row.values())]
                 for label, row in zip(outcome_labels, result["outcome_by_retention"].values())],
            ),
            "", "### Position and length with all evidence in both contexts", "",
        ])
        rows = []
        for outcome, summary in result["position_and_length_when_both_all"].items():
            for metric, label in (("first_evidence_position", "First evidence index / messages"),
                                  ("messages", "Messages")):
                values = [
                    f"{item['mean']:.3f} / {item['median']:.3f}" if item else "—"
                    for item in summary[metric].values()
                ]
                rows.append([outcome.capitalize(), summary["n"], label, *values])
        lines.extend(table(
            ["Outcome", "n", "Metric", "Arm mean / median", "Baseline mean / median",
             "Paired delta mean / median"], rows,
        ))
        lines.extend(["", "### Breakdown by question type", "", *table(
            ["Question type", "n", *outcome_labels],
            [[kind, sum(counts.values()), *counts.values()]
             for kind, counts in result["by_question_type"].items()],
        )])

    lines.extend(["", "## Illustrative pairs", "", EXAMPLE_METHOD])
    for result in report["comparisons"]:
        for example in result["examples"]:
            lines.extend([
                "", f"### {example['outcome'].capitalize()} by {result['arm']} ({example['qid']})",
                "", f"- **Question.** {example['question']}",
                f"- **Gold.** {example['gold']}",
            ])
            for side in ("arm", "baseline"):
                row = example[side]
                lines.append(
                    f"- **{result[side]}.** {row['answer']} "
                    f"(judge: {row['verdict']!r}, {row['messages']} messages, "
                    f"first evidence: {row['first_evidence_index']}/{row['messages']} "
                    f"= {row['first_evidence_position']:.3f})"
                )
    return "\n".join(lines) + "\n"


def main():
    arms = load_arms()
    qids = set().union(*(arm.keys() for arm in arms.values()))
    questions = {}
    for question in json.loads(DATASET.read_text(encoding="utf-8")):
        qid = question["question_id"]
        if qid in qids:
            order, groups = messages(question)
            if not groups or qid in questions:
                raise ValueError(f"Missing evidence or duplicate dataset entry for {qid}")
            questions[qid] = question, order, groups
    report = {
        "post_hoc": True, "descriptive": True, "method": METHOD,
        "example_selection": EXAMPLE_METHOD, "dataset": DATASET.as_posix(),
        "run_root": RUN_ROOT.as_posix(),
        "arms": {label: {"run": run, "adapter": adapter, "budget": 8000}
                 for label, (run, adapter) in ARMS.items()},
        "comparisons": [compare(spec, arms, questions) for spec in COMPARISONS],
    }
    path = Path(__file__).resolve()
    path.with_suffix(".json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n",
    )
    path.with_suffix(".md").write_text(markdown(report), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
