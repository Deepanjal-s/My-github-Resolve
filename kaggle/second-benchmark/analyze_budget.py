"""Pre-registered budget-ratio interaction (README 'Budget-ratio follow-up'): D_b = acc(cut6) - acc(fill) at budget b.
Primary: D_1000 - D_8000 > 0, one-sided conversation-level sign flip (all 1,024 assignments), alpha 0.05.
Crossover only if also D_1000 > 0 (one-sided conversation sign flip, alpha 0.05)."""
import argparse
from collections import defaultdict
from itertools import product
import json
from pathlib import Path
import random

from analyze import analyze


def one_sided(per_q, groups):
    clusters = defaultdict(int)
    sizes = defaultdict(int)
    for qid, d in per_q.items():
        clusters[groups[qid]] += d
        sizes[groups[qid]] += 1
    blocks = list(clusters.values())
    observed = sum(blocks)
    p = sum(sum(s * b for s, b in zip(signs, blocks)) >= observed
            for signs in product((-1, 1), repeat=len(blocks))) / 2 ** len(blocks)
    rng, est = random.Random(0), []
    keys = list(clusters)
    for _ in range(10_000):
        draw = rng.choices(keys, k=len(keys))
        est.append(sum(clusters[k] for k in draw) / sum(sizes[k] for k in draw))
    est.sort()
    return {"delta_pp": 100 * observed / len(per_q), "ci95_pp": [100 * est[250], 100 * est[9749]], "p_one_sided": p,
            "by_conversation_net": dict(clusters)}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--b8000", type=Path, nargs="+", required=True)
    ap.add_argument("--b1000", type=Path, nargs="+", required=True)
    ap.add_argument("--expected", type=int, default=1527)
    a = ap.parse_args()
    p8, g8, d8 = analyze(a.b8000, a.expected, 8000, return_pairs=True)
    p1, g1, d1 = analyze(a.b1000, a.expected, 1000, return_pairs=True)
    assert p8.keys() == p1.keys() and g8 == g1
    acc = {f"{arm}@{b}": 100 * sum(p[q][arm] for q in p) / len(p) for b, p in ((8000, p8), (1000, p1))
           for arm in ("full", "cut6", "top5", "top5+near20", "top5+rand20")}
    d_1000 = {q: int(p1[q]["cut6"]) - int(p1[q]["full"]) for q in p1}
    inter = {q: d_1000[q] - (int(p8[q]["cut6"]) - int(p8[q]["full"])) for q in p1}
    out = {"n": len(p1), "accuracy": acc, "primary_interaction": one_sided(inter, g1),
           "crossover_D1000": one_sided(d_1000, g1), "diagnostics_1000": d1, "diagnostics_8000": d8}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
