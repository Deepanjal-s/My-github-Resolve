"""Do large API models also lose accuracy when the same evidence is padded? (Kaggle Benchmarks proxy, AI credits.)

Sends the SAVED contexts of the 4B experiments (identical message IDs, identical rendering and reader prompt, copied at
run time from answer-accuracy/build_kernel.py) to a frontier reader, then judges each answer with the same LongMemEval
judge templates. Arms: top5, cut6, full 8k, top5+near20, top5+rand20. Questions: a fixed seeded sample (--n, default
all 479). Resumable; stops when the spend for this run reaches --budget USD.

    python frontier_readers.py --reader google/gemini-3.1-flash-lite-preview --n 10 --budget 0.5     # pilot
    python frontier_readers.py --reader ... --judge anthropic/claude-sonnet-5@default --score
"""
import argparse
import json
import random
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import regrade as R

H = Path(__file__).resolve().parent
ARMS = [("precision-packing/out-adaptive", "top5 recent=0"), ("precision-packing/out-adaptive", "cut6 recent=0"),
        ("precision-packing/out-matched", "full recent=0"), ("precision-packing/out-distractor", "top5+near20 recent=0"),
        ("precision-packing/out-distractor", "top5+rand20 recent=0")]


def worker_defs():
    src = (R.K / "answer-accuracy/build_kernel.py").read_text(encoding="utf-8")
    block = src[src.index("READ = ("):src.index("tok = AutoTokenizer")]
    ns = {}
    exec(block, ns)  # string constants + pure-Python context renderers
    return ns


def contexts():
    out = {}
    for run, adapter in ARMS:
        for line in (R.K / run / "contexts.jsonl").read_text(encoding="utf-8").splitlines():
            c = json.loads(line)
            if c["adapter"] == adapter:
                out.setdefault(adapter.split()[0], {})[c["qid"]] = c
    return out


def slug(m):
    return re.sub(r"[^A-Za-z0-9.-]+", "_", m)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--reader", required=True)
    ap.add_argument("--judge", default="anthropic/claude-sonnet-5@default")
    ap.add_argument("--n", type=int, default=479)
    ap.add_argument("--budget", type=float, default=2.0, help="USD cap for this invocation")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--score", action="store_true")
    a = ap.parse_args()
    ctx = contexts()
    qids = sorted(ctx["full"])
    sample = sorted(random.Random(479).sample(qids, a.n)) if a.n < len(qids) else qids
    data = {q["question_id"]: q for q in json.loads(R.DATA.read_text(encoding="utf-8"))}
    out = H / f"frontier_{slug(a.reader)}__judge_{slug(a.judge)}.jsonl"
    done = {}
    if out.exists():
        for line in out.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            done[(r["qid"], r["arm"])] = r
    if a.score:
        return score(done, sample, a)
    D = worker_defs()
    from dotenv import load_dotenv
    load_dotenv(H / ".env")
    import kaggle_benchmarks as kbench
    reader, judge = kbench.llms[a.reader], kbench.llms[a.judge]
    todo = [(q, arm) for q in sample for arm in ctx if (q, arm) not in done]
    print(f"{len(sample)} questions x {len(ctx)} arms; {len(done)} done; {len(todo)} to run", flush=True)
    lock, spent = threading.Lock(), {"usd": 0.0, "n": 0, "stop": False}
    errors = {}
    answers_file = H / f"frontier_{slug(a.reader)}__answers.jsonl"  # judge-independent reader answers
    cached_answers = {}
    if answers_file.exists():
        for line in answers_file.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            cached_answers[(r["qid"], r["arm"])] = r["answer"]

    def cost(u):
        return ((getattr(u, "input_tokens_cost_nanodollars", 0) or 0) +
                (getattr(u, "output_tokens_cost_nanodollars", 0) or 0)) / 1e9

    def run(item):
        qid, arm = item
        if spent["stop"]:
            return
        q, c = data[qid], ctx[arm][qid]
        prompt = D["READ"].format(ctx=D["render_context"](q, c["ids"], c), date=q.get("question_date", "?"),
                                  q=q["question"])
        kind = q["question_type"]
        tmpl = D["PREF"] if kind == "single-session-preference" else D["BASE"].replace("{extra}", D["EXTRA"].get(kind, ""))
        usd, err, ans, ver = 0.0, None, cached_answers.get((qid, arm)), None
        try:
            if ans is None:
                with kbench.chats.new(f"r-{qid}-{arm}") as ch:
                    ans = (reader.prompt(prompt) or "").strip()
                    usd += cost(ch.usage)
                with lock:  # keep paid reader answers even if the judge call fails
                    cached_answers[(qid, arm)] = ans
                    with answers_file.open("a", encoding="utf-8") as f:
                        f.write(json.dumps({"qid": qid, "arm": arm, "answer": ans}) + "\n")
            with kbench.chats.new(f"j-{qid}-{arm}") as ch:
                ver = (judge.prompt(tmpl.format(q=q["question"], a=q["answer"], r=ans)) or "").strip()
                usd += cost(ch.usage)
        except Exception as e:
            err = repr(e)[:300]
        v = (ver or "").lower().lstrip("*\"' ")
        rec = {"qid": qid, "arm": arm, "kind": kind, "answer": ans, "verdict": (ver or "")[:40],
               "correct": v.startswith("yes"), "valid": v[:3] in ("yes", "no"), "evidence_all": c.get("recalled_all"),
               "n_msgs": len(c["ids"]), "usd": usd, "error": err}
        with lock:
            spent["usd"] += usd
            spent["n"] += 1
            if err is None:
                with out.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec) + "\n")
            else:
                errors[err.split("(")[0]] = errors.get(err.split("(")[0], 0) + 1
            if spent["usd"] >= a.budget:
                spent["stop"] = True
            if spent["n"] % 50 == 0:
                print(f"{spent['n']}/{len(todo)} ${spent['usd']:.3f}", flush=True)

    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(run, todo))
    per = spent["usd"] / max(spent["n"], 1)
    print(f"ran {spent['n']}, spent ${spent['usd']:.3f} (${per:.4f}/item; ${per * len(sample) * len(ctx):.2f} for "
          f"{len(sample)} q x {len(ctx)} arms){' STOPPED at budget' if spent['stop'] else ''}")
    print(f"errors (not cached, retried next run): {errors or 'none'}")


def score(done, sample, a):
    arms = ["top5", "cut6", "full", "top5+near20", "top5+rand20"]
    ok = [q for q in sample if all((q, x) in done and done[(q, x)]["valid"] for x in arms)]
    print(f"reader {a.reader}, judge {a.judge}: {len(ok)} questions complete in all arms")
    res = {"n": len(ok)}
    for x in arms:
        acc = 100 * sum(done[(q, x)]["correct"] for q in ok) / max(len(ok), 1)
        res[x] = round(acc, 1)
        print(f"  {x:12s} {acc:5.1f}%")
    for x, b in (("cut6", "full"), ("top5", "full"), ("top5+near20", "top5"), ("top5+rand20", "top5")):
        fx = sum(done[(q, x)]["correct"] and not done[(q, b)]["correct"] for q in ok)
        br = sum(done[(q, b)]["correct"] and not done[(q, x)]["correct"] for q in ok)
        res[f"{x} vs {b}"] = {"fixed": fx, "broken": br, "p": R.sign_p(fx, br)}
        print(f"  {x} vs {b}: {fx}/{br}, p={R.sign_p(fx, br):.4f}")
    (H / f"frontier_{slug(a.reader)}__judge_{slug(a.judge)}.summary.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
