"""Exact marked-turn (has_answer) retention: cap arms vs full 8k fill, with the paired effect per overlap class.

Answers C66 mock-review item: how often do cut6/top5 and fill keep exactly the same annotated evidence turns,
and what is the paired accuracy effect within that subset? Post hoc, descriptive (sign tests unadjusted).
"""
import glob, json, math
from pathlib import Path

H = Path(__file__).resolve().parent
DATA = H.parent / "longmemeval-full/data/longmemeval_s_cleaned.json"


def sign_p(a, b):
    n = a + b
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(a, b) + 1)) / 2 ** n)


def load(directory, adapter):
    d = H / directory
    ans = {}
    for f in glob.glob(str(d / "answers_[0-9]*.jsonl")):
        for r in map(json.loads, open(f, encoding="utf-8")):
            ans[(r["qid"], tuple(sorted(r["ids"])))] = r
    out = {}
    for c in map(json.loads, open(d / "contexts.jsonl", encoding="utf-8")):
        if c["adapter"] == adapter and c["budget"] == 8000:
            out[c["qid"]] = (set(c["ids"]), bool(ans[(c["qid"], tuple(sorted(c["ids"])))]["correct"]))
    if len(out) != 479:
        raise ValueError(f"{adapter}: {len(out)} questions")
    return out


marked = {}
for q in json.load(open(DATA, encoding="utf-8")):
    m = {f"{sid}:{i}" for sid, sess in zip(q["haystack_session_ids"], q["haystack_sessions"])
         for i, t in enumerate(sess) if t.get("has_answer")}
    marked[q["question_id"]] = m

full = load("out-matched", "full recent=0")
res = {}
for cap_dir, cap in (("out-adaptive", "cut6 recent=0"), ("out-adaptive", "top5 recent=0")):
    arm = load(cap_dir, cap)
    classes = {}
    for qid, (ids_c, ok_c) in arm.items():
        ids_f, ok_f = full[qid]
        m = marked[qid]
        mc, mf = ids_c & m, ids_f & m
        cls = ("no marked turns annotated" if not m else "same marked turns" if mc == mf
               else "cap keeps fewer (subset)" if mc < mf else "cap keeps more (superset)" if mc > mf else "different marked turns")
        c = classes.setdefault(cls, {"n": 0, "cap_only": 0, "fill_only": 0, "cap_acc": 0, "fill_acc": 0})
        c["n"] += 1
        c["cap_only"] += ok_c and not ok_f
        c["fill_only"] += ok_f and not ok_c
        c["cap_acc"] += ok_c
        c["fill_acc"] += ok_f
    for c in classes.values():
        c["p"] = float(f"{sign_p(c['cap_only'], c['fill_only']):.3g}")
        c["cap_acc"] = round(100 * c["cap_acc"] / c["n"], 1)
        c["fill_acc"] = round(100 * c["fill_acc"] / c["n"], 1)
    res[cap.split()[0] + " vs full"] = classes
    print(cap.split()[0], "vs full")
    for k, c in sorted(classes.items(), key=lambda kv: -kv[1]["n"]):
        print(f"  {k:28s} n={c['n']:3d} cap {c['cap_acc']:5.1f} fill {c['fill_acc']:5.1f}  {c['cap_only']}/{c['fill_only']} p={c['p']}")
(H / "evidence_overlap.json").write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
