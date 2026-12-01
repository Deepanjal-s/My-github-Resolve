"""Re-grade saved reader answers with an independent judge from another model family (via Kaggle Benchmarks proxy).

Uses the exact judge templates of the original Qwen3-4B judge (copied from answer-accuracy/build_kernel.py at run
time), so only the judge model changes. Verdicts depend only on (question, gold answer, response text), so identical
answers across arms are judged once. Resumable: results are appended to verdicts_<model>.jsonl.

    python regrade.py --model google/gemini-3.1-flash-lite-preview --limit 20      # pilot + cost
    python regrade.py --model google/gemini-3.1-flash-lite-preview                 # all arms
    python regrade.py --model ... --score                                          # agreement + re-scored tables
"""
import argparse
import json
import math
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
K = HERE.parent
DATA = K / "longmemeval-full/data/longmemeval_s_cleaned.json"
RUNS = {  # dir -> arms (adapter names as saved in contexts.jsonl)
    "precision-packing/out-matched": ["full recent=0"],
    "precision-packing/out-adaptive": ["top3 recent=0", "top5 recent=0", "cut4 recent=0", "cut6 recent=0"],
    "precision-packing/out-distractor": None,  # all arms in the file
    "precision-packing/out": None,
}
CAPVR = {  # --set capvr: cap-vs-reader 4B anchor + Qwen3-14B NF4 (all five arms each)
    "cap-vs-reader/kaggle_out/4b": None,
    "cap-vs-reader/kaggle_out/14b": None,
}


def templates():
    src = (K / "answer-accuracy/build_kernel.py").read_text(encoding="utf-8")
    block = src[src.index("BASE = ("):src.index("def context_text")]
    ns = {}
    exec(block, ns)  # plain string constants only
    return ns["BASE"], ns["EXTRA"], ns["PREF"]


def load_runs(runs=None):
    """rows: list of dicts with run, arm, qid, answer, judge4b(bool)."""
    rows = []
    for run, arms in (runs or RUNS).items():
        d = K / run
        ans = {}
        for p in sorted(d.glob("answers_[0-9]*.jsonl")):
            for line in p.read_text(encoding="utf-8").splitlines():
                r = json.loads(line)
                ans[(r["qid"], tuple(sorted(r["ids"])))] = r
        for line in (d / "contexts.jsonl").read_text(encoding="utf-8").splitlines():
            c = json.loads(line)
            if arms is not None and c["adapter"] not in arms:
                continue
            a = ans[(c["qid"], tuple(sorted(c["ids"])))]
            rows.append({"run": run, "arm": f"{c['adapter']}|{c['budget']}", "qid": c["qid"],
                         "answer": a["answer"], "judge4b": bool(a["correct"]), "evidence_all": c.get("recalled_all")})
    return rows


def key(qid, answer):
    return f"{qid}\x1f{answer.strip()}"


def sign_p(a, b):
    n = a + b
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(a, b) + 1)) / 2 ** n)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True)
    ap.add_argument("--limit", type=int, help="judge only this many new items (pilot)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--score", action="store_true")
    ap.add_argument("--set", choices=("default", "capvr"), default="default",
                    help="capvr = cap-vs-reader 4B + 14B runs (verdict cache is shared)")
    args = ap.parse_args()
    out = HERE / f"verdicts_{re.sub(r'[^A-Za-z0-9.-]+', '_', args.model)}.jsonl"
    done = {}
    if out.exists():
        for line in out.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            done[r["key"]] = r
    data = {q["question_id"]: q for q in json.loads(DATA.read_text(encoding="utf-8"))}
    rows = load_runs(CAPVR if args.set == "capvr" else None)
    if args.score:
        return score(rows, done, args.model, args.set)

    BASE, EXTRA, PREF = templates()
    todo = {}
    for r in rows:
        k = key(r["qid"], r["answer"])
        if k not in done and k not in todo:
            todo[k] = r
    items = list(todo.items())[: args.limit] if args.limit else list(todo.items())
    print(f"{len(rows)} arm rows, {len(done)} judged, {len(todo)} unique left, judging {len(items)}")

    from dotenv import load_dotenv
    load_dotenv(HERE / ".env")
    import kaggle_benchmarks as kbench
    llm = kbench.llms[args.model]
    lock = threading.Lock()
    cost = {"in": 0, "out": 0, "nd": 0, "n": 0, "bad": 0}

    def judge(item):
        k, r = item
        q = data[r["qid"]]
        kind = q["question_type"]
        tmpl = PREF if kind == "single-session-preference" else BASE.replace("{extra}", EXTRA.get(kind, ""))
        prompt = tmpl.format(q=q["question"], a=q["answer"], r=r["answer"])
        for attempt in range(3):
            try:
                with kbench.chats.new(f"j-{abs(hash(k))}") as chat:
                    v = llm.prompt(prompt)
                    u = chat.usage
                break
            except Exception as e:  # network / rate limit
                err = repr(e)[:200]
                v, u = None, None
        verdict = (v or "").strip()
        rec = {"key": k, "qid": r["qid"], "verdict": verdict[:40],
               "correct": verdict.lower().lstrip("*\"' ").startswith("yes"),
               "valid": verdict.lower().lstrip("*\"' ")[:3] in ("yes", "no"),
               "error": None if v is not None else err}
        with lock:
            if u is not None:
                cost["in"] += u.input_tokens or 0
                cost["out"] += u.output_tokens or 0
                cost["nd"] += (getattr(u, "input_tokens_cost_nanodollars", 0) or 0) + \
                    (getattr(u, "output_tokens_cost_nanodollars", 0) or 0)
            cost["n"] += 1
            cost["bad"] += not rec["valid"]
            if v is not None:  # never cache API failures (e.g. expired proxy token): they would be skipped later
                with out.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec) + "\n")
            if cost["n"] % 200 == 0:
                print(f"{cost['n']}/{len(items)} ${cost['nd'] / 1e9:.3f}", flush=True)

    with ThreadPoolExecutor(args.workers) as ex:
        list(ex.map(judge, items))
    print(f"judged {cost['n']}, invalid {cost['bad']}, tokens in/out {cost['in']}/{cost['out']}, "
          f"cost ${cost['nd'] / 1e9:.4f} (${cost['nd'] / 1e9 / max(cost['n'], 1) * len(todo):.2f} projected for all)")


def score(rows, done, model, which="default"):
    by = {}
    agree = n = 0
    for r in rows:
        v = done.get(key(r["qid"], r["answer"]))
        if v is None or not v["valid"]:
            continue
        by.setdefault(r["arm"] + " @" + r["run"].split("/")[-1], {})[r["qid"]] = (r["judge4b"], v["correct"])
        n += 1
        agree += r["judge4b"] == v["correct"]
    print(f"judge agreement {model} vs Qwen3-4B over {n} arm rows: {100 * agree / max(n, 1):.1f}%")
    res = {}
    for arm, q in sorted(by.items()):
        res[arm] = {"n": len(q), "acc_4b": round(100 * sum(a for a, _ in q.values()) / len(q), 1),
                    "acc_new": round(100 * sum(b for _, b in q.values()) / len(q), 1)}
        print(f"{arm:45s} n={len(q):3d} 4B-judge {res[arm]['acc_4b']:5.1f}  new-judge {res[arm]['acc_new']:5.1f}")
    pairs = [("cut6 recent=0|8000 @out-adaptive", "full recent=0|8000 @out-matched"),
             ("top5 recent=0|8000 @out-adaptive", "full recent=0|8000 @out-matched"),
             ("top3 recent=0|8000 @out-adaptive", "full recent=0|8000 @out-matched")]
    if which == "capvr":
        pairs = [(f"{c} recent=0|8000 @{size}", f"full recent=0|8000 @{size}")
                 for size in ("4b", "14b") for c in ("top2", "top3", "top5", "cut6")]
    for d in by:
        if d.endswith("@out-distractor") and not d.startswith("top5 recent=0"):
            pairs.append((d, next((x for x in by if x.startswith("top5") and x.endswith("@out-distractor")), d)))
    for a, b in pairs:
        if a not in by or b not in by:
            continue
        qs = set(by[a]) & set(by[b])
        for j, name in ((0, "4B"), (1, "new")):
            fx = sum(by[a][x][j] and not by[b][x][j] for x in qs)
            br = sum(by[b][x][j] and not by[a][x][j] for x in qs)
            print(f"  {a.split(' @')[0]} vs {b.split(' @')[0]} [{name} judge] n={len(qs)} {fx}/{br} p={sign_p(fx, br):.4f}")
            res[f"{a} vs {b} [{name}]"] = {"n": len(qs), "fixed": fx, "broken": br, "p": sign_p(fx, br)}
    suffix = "" if which == "default" else f"_{which}"
    (HERE / f"regrade_{re.sub(r'[^A-Za-z0-9.-]+', '_', model)}{suffix}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
