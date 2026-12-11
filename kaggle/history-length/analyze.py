"""Analyze C82 contexts.jsonl and the shared reader/judge answers_*.jsonl."""

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import random
from statistics import fmean, median, quantiles

from haystack import SHORT_TARGET
from prepare import ARMS, BUDGET, N_QUESTIONS, read_json


def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def context_key(row):
    return row["qid"], tuple(sorted(row["ids"]))


def join_outputs(directory):
    worker_count = int((directory / "worker_count.txt").read_text())
    if worker_count != 2:
        raise ValueError(f"Expected two T4 workers, got {worker_count}")
    cohort = set(read_json(directory / "cohort.json"))
    if len(cohort) != N_QUESTIONS:
        raise ValueError(f"Expected {N_QUESTIONS} questions, got {len(cohort)}")

    answers = {}
    for i in range(worker_count):
        for row in read_jsonl(directory / f"answers_{i}.jsonl"):
            key = context_key(row)
            if key in answers or not isinstance(row.get("correct"), bool):
                raise ValueError(f"Duplicate or unscored answer for {row['qid']}")
            answers[key] = row

    panel = {arm: {} for arm in ARMS}
    matched = set()
    for row in read_jsonl(directory / "contexts.jsonl"):
        qid, arm = row["qid"], row["adapter"]
        if arm not in panel or qid not in cohort or qid in panel[arm]:
            raise ValueError(f"Unexpected or duplicate arm row for {qid}, {arm}")
        if row["budget"] != BUDGET or not 0 <= row["estimated_tokens"] <= BUDGET:
            raise ValueError(f"Wrong budget or packed token count for {qid}, {arm}")
        key = context_key(row)
        if key not in answers:
            raise ValueError(f"Missing judged answer for {qid}, {arm}")
        matched.add(key)
        judged = answers[key]
        panel[arm][qid] = {
            **row,
            "correct": judged["correct"],
            "verdict": judged["verdict"],
            "stop_reason": judged["stop_reason"],
        }
    for arm, rows in panel.items():
        if rows.keys() != cohort:
            raise ValueError(f"Incomplete cohort in {arm}: {len(rows)}/{N_QUESTIONS} rows")
    if matched != answers.keys():
        raise ValueError("Judged outputs contain contexts absent from the experiment")
    return panel, sorted(cohort)


def sign_flip_lower(differences):
    """Exact inclusive lower-tail probability for a signed sum of differences."""
    counts = Counter({0: 1})
    for weight in (abs(d) for d in differences if d):
        shifted = Counter()
        for value, n in counts.items():
            shifted[value - weight] += n
            shifted[value + weight] += n
        counts = shifted
    observed = sum(differences)
    return sum(n for value, n in counts.items() if value <= observed) / sum(counts.values())


def bootstrap_interval(differences):
    rng = random.Random(0)
    n = len(differences)
    draws = [100 * sum(rng.choices(differences, k=n)) / n for _ in range(10_000)]
    cuts = quantiles(draws, n=40, method="inclusive")
    return [cuts[0], cuts[-1]]


def sign_test_two_sided(wins, losses):
    n = wins + losses
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(wins, losses) + 1)) / 2**n)


def summary_stats(values):
    return {"mean": fmean(values), "median": median(values), "min": min(values), "max": max(values)}


def pct(values):
    return 100 * fmean(values) if values else None


def arm_summary(rows):
    kinds = defaultdict(list)
    for row in rows:
        kinds[row["kind"]].append(row["correct"])
    return {
        "n": len(rows),
        "acc": pct([row["correct"] for row in rows]),
        "recall_any": pct([row["recalled"] for row in rows]),
        "recall_all": pct([row["recalled_all"] for row in rows]),
        "acc_if_all_evidence": pct([row["correct"] for row in rows if row["recalled_all"]]),
        "acc_if_missing_evidence": pct([row["correct"] for row in rows if not row["recalled_all"]]),
        "by_kind": {kind: [pct(values), len(values)] for kind, values in sorted(kinds.items())},
        "evidence_sessions_any_pct": pct([row["evidence_sessions_covered"] > 0 for row in rows]),
        "evidence_sessions_all_pct": pct([row["evidence_sessions_covered"] == row["evidence_sessions_total"]
                                          for row in rows]),
        "packed_tokens": summary_stats([row["estimated_tokens"] for row in rows]),
        "empty_contexts": sum(not row["ids"] for row in rows),
        "reader_oom": sum(row["stop_reason"] == "oom" for row in rows),
        "invalid_verdicts": sum(row["verdict"].strip().lower().rstrip(".!") not in {"yes", "no"}
                                for row in rows),
    }


def analyze(directory):
    panel, cohort = join_outputs(directory)
    shorts, short_caps, longs, long_caps = (panel[arm] for arm in ARMS)
    short_delta, long_delta, short_tokens, long_tokens = [], [], [], []
    for qid in cohort:
        sf, sc, lf, lc = (arm[qid] for arm in (shorts, short_caps, longs, long_caps))
        if (sf["haystack_tokens"] != sc["haystack_tokens"] or lf["haystack_tokens"] != lc["haystack_tokens"]
                or len({row["evidence_tokens"] for row in (sf, sc, lf, lc)}) != 1
                or not sf["evidence_tokens"] <= sf["haystack_tokens"] <= lf["haystack_tokens"]
                or sf["haystack_tokens"] > max(SHORT_TARGET, sf["evidence_tokens"])):
            raise ValueError(f"Inconsistent haystack length for {qid}")
        short_tokens.append(sf["haystack_tokens"])
        long_tokens.append(lf["haystack_tokens"])
        short_delta.append(sc["correct"] - sf["correct"])
        long_delta.append(lc["correct"] - lf["correct"])

    differences = [short - long for short, long in zip(short_delta, long_delta)]
    h1_p = sign_flip_lower(differences)
    short_effect, long_effect = pct(short_delta), pct(long_delta)
    fill_wins, cut6_wins = short_delta.count(-1), short_delta.count(1)
    out = {f"{arm}|{BUDGET}": arm_summary(list(rows.values())) for arm, rows in panel.items()}
    out["h1_interaction"] = {
        "short_cut6_minus_fill_pp": short_effect,
        "long_cut6_minus_fill_pp": long_effect,
        "interaction_pp": pct(differences),
        "exact_one_sided_p": h1_p,
        "bootstrap_95_ci_pp": bootstrap_interval(differences),
        "supported_at_0_05": sum(differences) < 0 and h1_p <= 0.05,
        "difference_counts": dict(sorted(Counter(differences).items())),
    }
    out["h2_short_fill_vs_cut6"] = {
        "fill_minus_cut6_pp": -short_effect,
        "fill_only_correct": fill_wins,
        "cut6_only_correct": cut6_wins,
        "ties": short_delta.count(0),
        "exact_two_sided_p": sign_test_two_sided(fill_wins, cut6_wins),
    }
    out["long_anchors"] = {
        name: {"prior_accuracy_pct": prior, "new_accuracy_pct": out[f"long {name} recent=0|{BUDGET}"]["acc"],
               "change_pp": out[f"long {name} recent=0|{BUDGET}"]["acc"] - prior}
        for name, prior in (("fill", 62.0), ("cut6", 68.3))
    }
    out["haystacks"] = {
        "short_tokens": summary_stats(short_tokens), "long_tokens": summary_stats(long_tokens),
        "evidence_only_over_target": sum(t > SHORT_TARGET for t in short_tokens),
        "unique_prompts": len({context_key(row) for rows in panel.values() for row in rows.values()}),
    }
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--summary", type=Path, help="also save the aggregate JSON to this path")
    args = parser.parse_args()
    report = json.dumps(analyze(args.output_dir), indent=2) + "\n"
    if args.summary:
        args.summary.write_text(report, encoding="utf-8")
    print(report, end="")


if __name__ == "__main__":
    main()
