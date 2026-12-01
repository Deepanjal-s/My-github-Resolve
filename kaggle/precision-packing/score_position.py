"""Score the pre-registered position-vs-length test (README 'Position vs length').

(a) top5 and (d) +random reuse out-distractor answers; (b) pad-after and (c) pad-before come from out-position.
Primary: (c) vs (b) sign test; secondary (b) vs (a), (c) vs (a); Holm over the three.
"""
import glob, json, math, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def sign_p(a, b):
    n = a + b
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(a, b) + 1)) / 2 ** n)


def verdict_word(row):
    """First word of the judge verdict, without punctuation or markdown ('No.' -> 'no')."""
    words = str(row.get("verdict", "")).split()
    return words[0].strip("*\"'.,!:;").lower() if words else ""


def arm(directory, adapter, by_adapter_field):
    d = HERE / directory
    answers = {}
    for f in sorted(glob.glob(str(d / "answers_[0-9]*.jsonl"))):
        for r in map(json.loads, open(f, encoding="utf-8")):
            if by_adapter_field and r.get("adapter") != adapter:
                continue
            k = (r["qid"], tuple(sorted(r["ids"])))
            if k in answers and answers[k] != r:
                raise ValueError(f"{f}: conflicting duplicate answer for {k[0]}")
            answers[k] = r
    out = {}
    for c in map(json.loads, open(d / "contexts.jsonl", encoding="utf-8")):
        if c["adapter"] != adapter or c["budget"] != 8000:
            continue
        a = answers[(c["qid"], tuple(sorted(c["ids"])))]
        if c["qid"] in out:
            raise ValueError(f"{directory}: duplicate context for {adapter}, qid {c['qid']}")
        out[c["qid"]] = a
    if len(out) != 479:
        raise ValueError(f"{adapter}: {len(out)} questions, expected 479")
    return out


arms = {"a_top5": arm("out-distractor", "top5 recent=0", False),
        "b_pad_after": arm("out-position", "pad-after", True),
        "c_pad_before": arm("out-position", "pad-before", True),
        "d_random": arm("out-distractor", "top5+rand20 recent=0", False)}
if not all(set(v) == set(arms["a_top5"]) for v in arms.values()):
    raise ValueError("arms cover different question sets")
qs = sorted(arms["a_top5"])
res = {"accuracy_pct": {}, "audit": {}, "tests": {}}
for k, v in arms.items():
    res["accuracy_pct"][k] = round(100 * sum(bool(v[q]["correct"]) for q in qs) / len(qs), 1)
    res["audit"][k] = {"oom": sum(v[q].get("stop_reason") == "oom" for q in qs),
                       "answer_cap": sum(v[q].get("stop_reason") == "cap" for q in qs),
                       "stop_reason_missing": sum(v[q].get("stop_reason") is None for q in qs),
                       "invalid_verdict": sum(verdict_word(v[q]) not in ("yes", "no") for q in qs)}
# (x, y, predicted direction: x below y)
plan = [("c_pad_before", "b_pad_after", "primary H_pos"), ("b_pad_after", "a_top5", "H_len"), ("c_pad_before", "a_top5", "H_len")]
raw = []
for x, y, label in plan:
    xo = sum(arms[x][q]["correct"] and not arms[y][q]["correct"] for q in qs)
    yo = sum(arms[y][q]["correct"] and not arms[x][q]["correct"] for q in qs)
    p = sign_p(xo, yo)
    raw.append(p)
    res["tests"][f"{x} vs {y}"] = {"role": label, f"{x}_only": xo, f"{y}_only": yo,
                                   "diff_pp": round(100 * (xo - yo) / len(qs), 2), "p": p}
order = sorted(range(3), key=lambda i: raw[i])
holm, running = [0] * 3, 0
for rank, i in enumerate(order):
    running = max(running, min(1.0, (3 - rank) * raw[i]))
    holm[i] = running
for (x, y, _), h in zip(plan, holm):
    t = res["tests"][f"{x} vs {y}"]
    t["p_holm"] = h
    t["supports_prediction"] = t["diff_pp"] < 0 and h <= 0.05
res["H_pos_supported"] = res["tests"]["c_pad_before vs b_pad_after"]["supports_prediction"]
res["H_len_supported"] = all(res["tests"][k]["supports_prediction"] for k in ("b_pad_after vs a_top5", "c_pad_before vs a_top5"))
(HERE / "position_summary.json").write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
print(json.dumps(res, indent=1))
