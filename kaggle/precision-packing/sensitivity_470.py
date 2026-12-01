"""Sensitivity check: rerun the headline paired comparisons without the 9 abstention questions (qid ends in _abs).

Our cohort is the 479 LongMemEval_s questions with evidence, which keeps 9 abstention questions. CoRA-Bench and
others report on the 470 non-abstention questions. This script recomputes accuracy and paired sign tests on both
cohorts from saved outputs, with no new model calls.

    python kaggle/precision-packing/sensitivity_470.py [--out sensitivity_470.json]
"""
import argparse
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]  # kaggle/


def load(run_dir):
    """{(adapter, budget): {qid: correct}} for one Kaggle output dir (same join as score_answers.py)."""
    d = ROOT / run_dir
    ans = {}
    for p in sorted(d.glob("answers_[0-9]*.jsonl")):
        for line in p.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            ans[(r["qid"], tuple(sorted(r["ids"])))] = r["correct"]
    arms = {}
    for line in (d / "contexts.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        key = (r["qid"], tuple(sorted(r["ids"])))
        if key not in ans:
            raise SystemExit(f"{run_dir}: no judged answer for {r['qid']} ({r['adapter']} {r['budget']})")
        arms.setdefault((r["adapter"], r["budget"]), {})[r["qid"]] = bool(ans[key])
    return arms


def sign_p(a, b):
    n = a + b
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(a, b) + 1)) / 2 ** n)


# (label, (dir, adapter, budget) for the arm, same for the comparator)
COMPARISONS = [
    ("top5 vs full 8k", ("precision-packing/out-adaptive", "top5 recent=0", 8000),
     ("precision-packing/out-matched", "full recent=0", 8000)),
    ("cut6 vs full 8k", ("precision-packing/out-adaptive", "cut6 recent=0", 8000),
     ("precision-packing/out-matched", "full recent=0", 8000)),
    ("top3 vs full 8k", ("precision-packing/out-adaptive", "top3 recent=0", 8000),
     ("precision-packing/out-matched", "full recent=0", 8000)),
    ("cut4 vs full 8k", ("precision-packing/out-adaptive", "cut4 recent=0", 8000),
     ("precision-packing/out-matched", "full recent=0", 8000)),
    ("cut6 vs top5", ("precision-packing/out-adaptive", "cut6 recent=0", 8000),
     ("precision-packing/out-adaptive", "top5 recent=0", 8000)),
]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="sensitivity_470.json")
    args = ap.parse_args()
    cache, out = {}, {}
    for label, arm, base in COMPARISONS:
        res = {}
        for spec in (arm, base):
            if spec[0] not in cache:
                cache[spec[0]] = load(spec[0])
        a = cache[arm[0]][(arm[1], arm[2])]
        b = cache[base[0]][(base[1], base[2])]
        if set(a) != set(b):
            raise SystemExit(f"{label}: question sets differ")
        for cohort, keep in (("479", lambda q: True), ("470", lambda q: not q.endswith("_abs"))):
            qs = sorted(q for q in a if keep(q))
            fx = sum(a[q] and not b[q] for q in qs)
            br = sum(b[q] and not a[q] for q in qs)
            res[cohort] = {"n": len(qs), "arm_acc": round(100 * sum(a[q] for q in qs) / len(qs), 1),
                           "base_acc": round(100 * sum(b[q] for q in qs) / len(qs), 1),
                           "fixed": fx, "broken": br, "p": round(sign_p(fx, br), 4)}
        abs_q = [q for q in a if q.endswith("_abs")]
        res["abstention_only"] = {"n": len(abs_q), "arm_correct": sum(a[q] for q in abs_q),
                                  "base_correct": sum(b[q] for q in abs_q)}
        out[label] = res
        r4, r7 = res["479"], res["470"]
        print(f"{label:18s} 479: {r4['arm_acc']:.1f} vs {r4['base_acc']:.1f} ({r4['fixed']}/{r4['broken']}, p={r4['p']:.3g})"
              f" | 470: {r7['arm_acc']:.1f} vs {r7['base_acc']:.1f} ({r7['fixed']}/{r7['broken']}, p={r7['p']:.3g})"
              f" | abs {res['abstention_only']['arm_correct']}/{res['abstention_only']['base_correct']} of {len(abs_q)}")
    (Path(__file__).parent / args.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
