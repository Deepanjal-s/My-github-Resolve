"""Frontier API reader on the SAVED LoCoMo contexts (pre-registered replication, kaggle/second-benchmark).

Reuses frontier_readers.py unchanged (same reader prompt, renderer, judge templates, resume and budget logic);
only the contexts (LoCoMo shards out1..3, arms full/cut6/top5) and the question file change.
Pre-registered 11 Dec 2026 before any API call: see kaggle/second-benchmark/README.md, 'Frontier reader on LoCoMo'.

    python frontier_locomo.py --reader google/gemini-3.1-flash-lite-preview --n 30 --budget 0.2   # pilot
    python frontier_locomo.py --reader google/gemini-3.1-flash-lite-preview --n 1527 --budget 9
    python frontier_locomo.py --reader ... --n 1527 --score
"""
import json
import os
import sys
from pathlib import Path

import frontier_readers as F
import regrade as R

H = Path(__file__).resolve().parent
C71 = Path(os.environ.get("C71", "C:/Projects/codex-lab-c71/kaggle/second-benchmark"))
OUTS = [C71 / f"data/c71/out{i}" for i in (1, 2, 3)]
ARMS = ("full", "cut6", "top5")


def contexts():
    out = {}
    for d in OUTS:
        for line in (d / "contexts.jsonl").read_text(encoding="utf-8").splitlines():
            c = json.loads(line)
            arm = c["adapter"].split()[0]
            if arm in ARMS:
                out.setdefault(arm, {})[c["qid"]] = c
    return out


def questions():
    sys.path.insert(0, str(H.parent / "second-benchmark"))
    sys.path.insert(0, "C:/Projects/My git Resolve/projects/memory-recall-bench/src")
    from locomo import load
    _, rows = load()
    path = H / "locomo_questions.local.json"  # corpus-derived, not committed
    path.write_text(json.dumps(rows), encoding="utf-8")
    return path


F.contexts = contexts
R.DATA = questions()
_score = F.score


def score(done, sample, a):
    arms = list(ARMS)
    ok = [q for q in sample if all((q, x) in done and done[(q, x)]["valid"] for x in arms)]
    res = {"n": len(ok)}
    for x in arms:
        res[x] = round(100 * sum(done[(q, x)]["correct"] for q in ok) / max(len(ok), 1), 1)
    for x, b in (("cut6", "full"), ("top5", "full")):
        fx = sum(done[(q, x)]["correct"] and not done[(q, b)]["correct"] for q in ok)
        br = sum(done[(q, b)]["correct"] and not done[(q, x)]["correct"] for q in ok)
        res[f"{x} vs {b}"] = {"fixed": fx, "broken": br, "p": R.sign_p(fx, br)}
    print(json.dumps(res, indent=1))
    (H / f"locomo_frontier_{_out_slug(a.reader)}__judge_{_out_slug(a.judge)}.summary.json").write_text(json.dumps(res, indent=1))


F.score = score
_out_slug = F.slug
F.slug = lambda m: "locomo_" + _out_slug(m)  # separate result/answer files from the LongMemEval run

if __name__ == "__main__":
    F.main()
