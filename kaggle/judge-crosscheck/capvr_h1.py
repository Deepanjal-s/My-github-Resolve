"""H1 (D = full - top5, 14B minus 4B) and cap-vs-fill tests for cap-vs-reader under each external judge + majority."""
import json, math, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import regrade as R

JUDGES = {"gemini": "google_gemini-3.1-flash-lite-preview", "nano": "openai_gpt-5.4-nano-2026-03-17",
          "sonnet": "anthropic_claude-sonnet-5_default"}
v = {}
for name, f in JUDGES.items():
    v[name] = {r["key"]: r["correct"] for r in map(json.loads, open(R.HERE / f"verdicts_{f}.jsonl", encoding="utf-8"))
               if r["valid"]}
rows = R.load_runs(R.CAPVR)
grade = {}  # judge -> (size, arm) -> qid -> 0/1
for r in rows:
    size, arm = r["run"].split("/")[-1], r["arm"].split(" ")[0]
    k = R.key(r["qid"], r["answer"])
    js = {"qwen": r["judge4b"], **{n: v[n].get(k) for n in JUDGES}}
    ext = [js[n] for n in JUDGES if js[n] is not None]
    # majority of valid external verdicts; Qwen breaks a 1-1 tie (or stands in when none is valid)
    js["majority"] = js["qwen"] if not ext or sum(ext) * 2 == len(ext) else sum(ext) * 2 > len(ext)
    for j, c in js.items():
        grade.setdefault(j, {}).setdefault((size, arm), {})[r["qid"]] = c

def test(pos, neg):
    return pos, neg, R.sign_p(pos, neg)

out = {}
for j, g in grade.items():
    res = {"acc": {f"{s}/{a}": round(100 * sum(1 for x in q.values() if x) / sum(1 for x in q.values() if x is not None), 1)
                   for (s, a), q in sorted(g.items())}}
    def D(size, q):
        a, b = g[(size, "full")].get(q), g[(size, "top5")].get(q)
        return None if a is None or b is None else int(a) - int(b)
    qs = g[("4b", "full")].keys()
    diffs = [(D("14b", q), D("4b", q)) for q in qs]
    diffs = [x - y for x, y in diffs if x is not None and y is not None]
    pos, neg = sum(d > 0 for d in diffs), sum(d < 0 for d in diffs)
    res["H1"] = {"pos": pos, "neg": neg, "n": len(diffs), "mean_pp": round(100 * sum(diffs) / len(diffs), 2), "p": round(R.sign_p(pos, neg), 4)}
    for s in ("4b", "14b"):
        for c in ("top2", "top3", "top5", "cut6"):
            pairs = [(g[(s, "full")].get(q), g[(s, c)].get(q)) for q in qs]
            pairs = [(a, b) for a, b in pairs if a is not None and b is not None]
            fp, cp = sum(a and not b for a, b in pairs), sum(b and not a for a, b in pairs)
            res[f"{s}/full-vs-{c}"] = {"full_only": fp, "cap_only": cp, "p": round(R.sign_p(fp, cp), 4)}
    out[j] = res
    print(j, "H1", res["H1"], "| 14b full-vs-top5", res["14b/full-vs-top5"], "| 14b full-vs-cut6", res["14b/full-vs-cut6"])
(R.HERE / "capvr_judges.json").write_text(json.dumps(out, indent=1))
