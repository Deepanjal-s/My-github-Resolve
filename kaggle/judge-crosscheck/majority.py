"""Majority vote of the three external judges (Gemini Flash-Lite, GPT-5.4-nano, Claude Sonnet 5); summary table."""
import json, math, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import regrade as R
H = Path(__file__).parent
M = ["google/gemini-3.1-flash-lite-preview", "openai/gpt-5.4-nano-2026-03-17", "anthropic/claude-sonnet-5@default"]
V = {}
for m in M:
    f = H / ("verdicts_" + __import__("re").sub(r"[^A-Za-z0-9.-]+", "_", m) + ".jsonl")
    V[m] = {json.loads(l)["key"]: json.loads(l) for l in f.read_text(encoding="utf-8").splitlines()}
rows = R.load_runs()
by = {}
for r in rows:
    k = R.key(r["qid"], r["answer"])
    vs = [V[m][k]["correct"] for m in M if k in V[m] and V[m][k]["valid"]]
    maj = sum(vs) * 2 > len(vs) if vs else None
    by.setdefault(r["arm"] + " @" + r["run"].split("/")[-1], {})[r["qid"]] = {"qwen": r["judge4b"], "majority": maj,
        **{m.split("/")[1].split("@")[0]: (V[m].get(k, {}).get("correct")) for m in M}}
judges = ["qwen", "gemini-3.1-flash-lite-preview", "gpt-5.4-nano-2026-03-17", "claude-sonnet-5", "majority"]
pairs = [("cut6", "cut6 recent=0|8000 @out-adaptive", "full recent=0|8000 @out-matched"),
         ("top5", "top5 recent=0|8000 @out-adaptive", "full recent=0|8000 @out-matched"),
         ("top3", "top3 recent=0|8000 @out-adaptive", "full recent=0|8000 @out-matched"),
         ("+near vs top5", "top5+near20 recent=0|8000 @out-distractor", "top5 recent=0|8000 @out-distractor"),
         ("+random vs top5", "top5+rand20 recent=0|8000 @out-distractor", "top5 recent=0|8000 @out-distractor")]
out = {}
lines = ["| Comparison | " + " | ".join(judges) + " |", "|---|" + "---|" * len(judges)]
for name, a, b in pairs:
    cells = []
    for j in judges:
        qs = [q for q in by[a] if by[a][q][j] is not None and by[b][q][j] is not None]
        fx = sum(by[a][q][j] and not by[b][q][j] for q in qs); br = sum(by[b][q][j] and not by[a][q][j] for q in qs)
        p = R.sign_p(fx, br); out[f"{name}|{j}"] = {"n": len(qs), "fixed": fx, "broken": br, "p": p}
        cells.append(f"{fx}/{br}, p={p:.2g}")
    lines.append(f"| {name} | " + " | ".join(cells) + " |")
acc = ["", "| Arm | " + " | ".join(judges) + " |", "|---|" + "---|" * len(judges)]
for arm in sorted(by):
    acc.append(f"| {arm} | " + " | ".join(f"{100*sum(bool(v[j]) for v in by[arm].values())/len(by[arm]):.1f}" for j in judges) + " |")
md = "# Judge cross-check (fixed/broken, exact sign test)\n\n" + "\n".join(lines) + "\n\n## Accuracy (%) by judge\n" + "\n".join(acc) + "\n"
(H / "judge_crosscheck.md").write_text(md, encoding="utf-8"); (H / "judge_crosscheck.json").write_text(json.dumps(out, indent=1))
print(md)
