"""Analyze the cap-vs-reader sweep using its prespecified paired comparisons."""

import argparse
import json
import math
import random
from pathlib import Path
from statistics import mean, quantiles


ARMS = ("top2", "top3", "top5", "cut6", "full")
SESSION_ARMS = ("sessions-top3", "sessions-full")
ALPHA = 0.05


def rows(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def context_key(row):
    return row["qid"], tuple(sorted(row["ids"]))


def load_run(directory, arms, expected_n=479):
    """Return arm -> qid -> (context, judged answer)."""
    count_file = directory / "worker_count.txt"
    if count_file.is_file():
        count = int(count_file.read_text(encoding="utf-8"))
        if count < 1:
            raise ValueError(f"{count_file}: worker count must be positive")
        answer_files = [directory / f"answers_{i}.jsonl" for i in range(count)]
    else:
        answer_files = sorted(
            path for path in directory.glob("answers_*.jsonl")
            if path.stem.removeprefix("answers_").isdigit()
        )
        if not answer_files:
            raise ValueError(f"{directory}: no judged answer files (answers_<worker>.jsonl)")
    answers = {}
    for path in answer_files:
        for answer in rows(path):
            key = context_key(answer)
            if key in answers and answers[key] != answer:
                raise ValueError(f"{path}: conflicting judged answers for {key[0]}")
            answers[key] = answer

    joined = {arm: {} for arm in arms}
    labels = {f"{arm} recent=0": arm for arm in arms}
    for context in rows(directory / "contexts.jsonl"):
        arm = labels.get(context["adapter"])
        if arm is None or context["budget"] != 8000:
            continue
        key = context_key(context)
        qid = key[0]
        if qid in joined[arm]:
            raise ValueError(f"{directory}: duplicate context for {arm}, qid {qid}")
        if key not in answers:
            raise ValueError(f"{directory}: missing judged answer for {arm}, qid {qid}")
        answer = answers[key]
        if answer["correct"] not in (0, 1):
            raise ValueError(f"{directory}: invalid correctness for {arm}, qid {qid}")
        joined[arm][qid] = context, answer

    for arm, questions in joined.items():
        if len(questions) != expected_n:
            raise ValueError(f"{directory}: {arm} joined {len(questions)} questions, expected {expected_n}")
    return joined


def check_cohort(runs):
    qids = set(runs["4b"]["full"])
    for reader, arms in runs.items():
        for arm, questions in arms.items():
            if questions.keys() != qids:
                missing = sorted(qids - questions.keys())
                extra = sorted(questions.keys() - qids)
                raise ValueError(f"{reader}/{arm}: cohort differs from 4b/full "
                                 f"(missing {len(missing)}: {missing[:5]}, extra {len(extra)}: {extra[:5]})")
    return sorted(qids)


def sign_test(differences):
    pos = sum(value > 0 for value in differences)
    neg = sum(value < 0 for value in differences)
    n = pos + neg
    tail = sum(math.comb(n, k) for k in range(min(pos, neg) + 1))
    return {
        "positive": pos, "negative": neg, "ties": len(differences) - n,
        "mean_difference_pp": 100 * mean(differences),
        "p": min(1.0, 2 * tail / 2**n),
    }


def holm(p_values):
    adjusted = [0.0] * len(p_values)
    running_max = 0.0
    for rank, index in enumerate(sorted(range(len(p_values)), key=p_values.__getitem__)):
        running_max = max(running_max, (len(p_values) - rank) * p_values[index])
        adjusted[index] = min(1.0, running_max)
    return adjusted


def fill_minus_cap(arms, qids, cap, fill="full"):
    return [int(arms[fill][qid][1]["correct"]) - int(arms[cap][qid][1]["correct"])
            for qid in qids]


def interaction(fill_advantage, reference_advantage):
    return sign_test([value - reference
                      for value, reference in zip(fill_advantage, reference_advantage, strict=True)])


def subsample(qids, contrasts, sample_size=75, draws=10_000):
    rng = random.Random(52)
    qids = sorted(qids)
    totals = {name: [] for name in contrasts}
    for _ in range(draws):
        sample = rng.sample(qids, sample_size)
        for name, differences in contrasts.items():
            totals[name].append(sum(differences[qid] for qid in sample))

    results = {}
    for name, samples in totals.items():
        full_total = sum(contrasts[name].values())
        percentiles = quantiles(samples, n=200, method="inclusive")
        results[name] = {
            "full_cohort_difference_pp": 100 * full_total / len(qids),
            "full_cohort_ties": sum(value == 0 for value in contrasts[name].values()),
            "percentiles_pp": {label: 100 * percentiles[index] / sample_size
                               for label, index in (("2.5", 4), ("50", 99), ("97.5", 194))},
            "opposite_sign_fraction": sum(value * full_total < 0 for value in samples) / draws,
            "tied_draws": samples.count(0),
        }
    return results


def audit(questions):
    answers = [answer for _, answer in questions.values()]
    reasons = [answer.get("stop_reason") for answer in answers]
    return {
        "answer_cap_rate": reasons.count("cap") / len(answers) if None not in reasons else None,
        "missing_stop_reason_count": reasons.count(None),
        "oom_count": sum(answer.get("stop_reason") == "oom" or answer.get("answer") == "[OOM]"
                         for answer in answers),
        "invalid_verdict_count": sum(
            str(answer.get("verdict", "")).strip().lower() not in {"yes", "no"}
            for answer in answers
        ),
    }


def session_diagnostics(arms, qids):
    cap, fill = (arms[arm] for arm in SESSION_ARMS)
    report = {"identical_prompt_fraction": mean(
        context_key(cap[qid][0]) == context_key(fill[qid][0]) for qid in qids
    )}
    for arm in SESSION_ARMS:
        contexts = [context for context, _ in arms[arm].values()]
        lengths = [context.get("estimated_input_tokens", answer.get("estimated_input_tokens"))
                   for context, answer in arms[arm].values()]
        report[arm] = {
            "all_evidence_recall_pct": 100 * mean(context["recalled_all"] for context in contexts),
            "mean_estimated_input_tokens": mean(lengths) if None not in lengths else None,
        }
    return report


def analyze(runs, sample_size=75, draws=10_000):
    qids = check_cohort(runs)
    report = {
        "audit": {reader: {arm: audit(questions) for arm, questions in arms.items()}
                  for reader, arms in runs.items()},
        "accuracy": {
            reader: {
                arm: {"n": len(questions), "accuracy_pct": round(
                    100 * mean(int(answer["correct"]) for _, answer in questions.values()), 1)}
                for arm, questions in arms.items()
            }
            for reader, arms in runs.items()
        },
    }
    contrasts = {
        (reader, cap): fill_minus_cap(arms, qids, cap)
        for reader, arms in runs.items() if reader != "4b-sessions"
        for cap in ARMS[:-1] if cap in arms
    }
    if "larger" in runs:
        report["h1"] = interaction(contrasts["larger", "top5"], contrasts["4b", "top5"])
        report["h1"]["reject_at_0_05"] = report["h1"]["p"] <= ALPHA
    secondary = {f"{reader}/full-minus-{cap}": sign_test(differences)
                 for (reader, cap), differences in contrasts.items()}
    if "4b-sessions" in runs:
        arms = runs["4b-sessions"]
        secondary["h2"] = interaction(
            fill_minus_cap(arms, qids, "sessions-top3", "sessions-full"),
            contrasts["4b", "top3"],
        )
        report["session_diagnostics"] = session_diagnostics(arms, qids)
    for test, adjusted in zip(secondary.values(), holm([test["p"] for test in secondary.values()])):
        test.update(p_holm=adjusted, reject_after_holm=adjusted <= ALPHA)
    report["secondary"] = {"family_size": len(secondary), "alpha": ALPHA, "tests": secondary}
    report["h3"] = {
        "draws": draws, "sample_size": sample_size, "seed": 52,
        "comparisons": subsample(
            qids, {f"{reader}/full-minus-{cap}": dict(zip(qids, differences))
                   for (reader, cap), differences in contrasts.items() if cap != "cut6"},
            sample_size, draws,
        ),
    }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    anchor = parser.add_mutually_exclusive_group(required=True)
    anchor.add_argument("--anchor", type=Path, help="directory containing the 4B run outputs")
    anchor.add_argument("--legacy-4b", type=Path, nargs="?",
                        const=Path(__file__).resolve().parents[1] / "precision-packing",
                        help="use out-adaptive and out-matched under this precision-packing directory")
    parser.add_argument("--larger", type=Path, help="directory containing the selected larger run")
    parser.add_argument("--sessions", type=Path, help="directory containing the optional 4B session run")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    try:
        if args.legacy_4b:
            runs = {"4b": load_run(args.legacy_4b / "out-adaptive", ("top3", "top5", "cut6"))
                    | load_run(args.legacy_4b / "out-matched", ("full",))}
        else:
            runs = {"4b": load_run(args.anchor, ARMS)}
        if args.larger:
            runs["larger"] = load_run(args.larger, ARMS)
        if args.sessions:
            runs["4b-sessions"] = load_run(args.sessions, SESSION_ARMS)

        report = analyze(runs)
        report["input_directories"] = {
            reader: str(path)
            for reader, path in (("4b", args.anchor or args.legacy_4b),
                                 ("larger", args.larger), ("4b-sessions", args.sessions))
            if path is not None
        }
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"Analysis failed: {error}\n")


if __name__ == "__main__":
    main()
