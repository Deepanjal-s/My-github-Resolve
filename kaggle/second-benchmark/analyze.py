"""Evaluate paired arms with conversation-level sign flips and Holm correction."""
import argparse
from collections import defaultdict
from itertools import product
import json
from math import comb
from pathlib import Path
from statistics import mean
import random
import re

ARMS = {"full", "cut6", "top5", "top5+near20", "top5+rand20"}
FAMILIES = (
    (("cut6", "full"), ("top5", "full")),
    (("top5+near20", "top5"), ("top5+rand20", "top5")),
)


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def key(row):
    return row["qid"], tuple(sorted(row["ids"]))


def holm(pvalues):
    result = [0.0] * len(pvalues)
    adjusted = 0.0
    for rank, index in enumerate(sorted(range(len(pvalues)), key=pvalues.__getitem__)):
        adjusted = max(adjusted, min(1.0, (len(pvalues) - rank) * pvalues[index]))
        result[index] = adjusted
    return result


def contrast(pairs, groups, arm, base):
    clusters = defaultdict(list)
    for qid, values in pairs.items():
        clusters[groups[qid]].append(int(values[arm]) - int(values[base]))
    blocks = [(sum(values), len(values)) for values in clusters.values()]
    diffs = [diff for values in clusters.values() for diff in values]
    observed = sum(diffs)
    flips = sum(abs(sum(sign * delta for sign, (delta, _) in zip(signs, blocks))) >= abs(observed)
                for signs in product((-1, 1), repeat=len(blocks)))
    rng = random.Random(0)
    estimates = []
    for _ in range(10_000):
        draw = rng.choices(blocks, k=len(blocks))
        estimates.append(sum(delta for delta, _ in draw) / sum(n for _, n in draw))
    estimates.sort()
    wins, losses = diffs.count(1), diffs.count(-1)
    discordant = wins + losses
    return {
        "arm": arm, "baseline": base, "n": len(diffs), "clusters": len(blocks),
        "arm_accuracy": sum(values[arm] for values in pairs.values()) / len(diffs),
        "baseline_accuracy": sum(values[base] for values in pairs.values()) / len(diffs),
        "delta": observed / len(diffs), "cluster_ci95": [estimates[250], estimates[9749]],
        "cluster_p": flips / 2 ** len(blocks),
        "question_p_nominal": min(1.0, 2 * sum(comb(discordant, k) for k in range(min(wins, losses) + 1))
                                  / 2 ** discordant),
        "wins": wins, "losses": losses,
        "by_conversation": {cluster: {"net_correct": sum(values), "n": len(values)}
                            for cluster, values in clusters.items()},
    }


def analyze(directories, expected, budget=8000, return_pairs=False):
    contexts = [row for directory in directories for row in read_rows(directory / "contexts.jsonl")]
    answers = {}
    answer_paths = [directory / f"answers_{worker}.jsonl" for directory in directories for worker in (0, 1)]
    for path in answer_paths:
        for row in read_rows(path):
            k = key(row)
            verdict = re.fullmatch(r"(yes|no)\.?", row["verdict"].strip(), flags=re.I)
            if k in answers or not verdict or row.get("stop_reason") not in ("cap", "eos"):
                raise ValueError(f"Duplicate, invalid verdict, or reader failure: {row['qid']}")
            correct = verdict[1].lower() == "yes"
            if row.get("correct") is not correct:
                raise ValueError(f"Saved correctness disagrees with verdict: {row['qid']}")
            answers[k] = correct

    pairs, groups = defaultdict(dict), {}
    for row in contexts:
        qid = row["qid"]
        arm = row["adapter"].removesuffix(" recent=0")
        if (arm not in ARMS or arm in pairs[qid] or key(row) not in answers
                or row["budget"] != budget or len(row["ids"]) != len(set(row["ids"]))
                or groups.setdefault(qid, row["cluster"]) != row["cluster"]):
            raise ValueError(f"Invalid or unjudged context: {qid}, {arm}")
        pairs[qid][arm] = answers[key(row)]
    if len(pairs) != expected or len(set(groups.values())) != 10 or any(set(arms) != ARMS for arms in pairs.values()):
        raise ValueError("Incomplete paired cohort")
    if {key(row) for row in contexts} != answers.keys():
        raise ValueError("Unexpected answer keys")

    ids_by_arm = {(row["qid"], row["adapter"].split()[0]): frozenset(row["ids"]) for row in contexts}
    diagnostics = {}
    for arm in sorted(ARMS):
        rows = [row for row in contexts if row["adapter"].split()[0] == arm]
        baseline = "top5" if "+" in arm else "full"
        diagnostics[arm] = {
            "mean_messages": mean(len(row["ids"]) for row in rows),
            "mean_estimated_history_tokens": mean(row["estimated_tokens"] for row in rows),
            "all_evidence_sessions": mean(row["recalled_all"] for row in rows),
            "all_evidence_turns": mean(row["recalled_all_turns"] for row in rows),
            "identical_to_baseline": mean(ids_by_arm[row["qid"], arm] == ids_by_arm[row["qid"], baseline]
                                          for row in rows),
        }

    if return_pairs:
        return pairs, groups, diagnostics
    results = []
    for family in FAMILIES:
        rows = [contrast(pairs, groups, arm, base) for arm, base in family]
        for row, adjusted in zip(rows, holm([row["cluster_p"] for row in rows])):
            row["cluster_p_holm"] = adjusted
        results.append(rows)
    return {"families": results, "diagnostics": diagnostics, "unique_prompts": len(answers),
            "empty_fill_contexts": sum(not ids_by_arm[qid, "full"] for qid in pairs)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", type=Path, nargs="+")
    parser.add_argument("--expected", type=int, required=True)
    parser.add_argument("--budget", type=int, default=8000)
    args = parser.parse_args()
    print(json.dumps(analyze(args.directories, args.expected, args.budget), indent=2))


