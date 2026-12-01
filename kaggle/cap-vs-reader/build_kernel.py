"""Build private, GPU-enabled cap-vs-reader notebooks from saved LongMemEval inputs."""
import argparse
import base64
from collections import defaultdict
import gzip
import json
from pathlib import Path
import re
import runpy
import sys
from tempfile import TemporaryDirectory
from textwrap import dedent

import nbformat as nbf

HERE = Path(__file__).resolve().parent
MAIN = Path("C:/Projects/My git Resolve")
BUDGET = 8000
ARMS = ("top2", "top3", "top5", "cut6", "full")
READERS = {
    "4b": "Qwen/Qwen3-4B-Instruct-2507",
    "14b": "Qwen/Qwen3-14B",
    "8b": "Qwen/Qwen3-8B",
}
ASSISTANT_ASK = re.compile(
    r"\byou\b.*\b(said|say|told|tell|mention|recommend|suggest|gave|give|list|provide|explain)", re.I
)
DATA_URL = ("https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/"
            "resolve/98d7416c24c778c2fee6e6f3006e7a073259d48f/longmemeval_s_cleaned.json")  # pinned 1 Dec 2026; sha256 d6f21ea9...a3442


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def fixed_rank(convs, keywords, scores):
    # Replay the precision-packing order from saved retrieval scores.
    roles = {m.id: m.role for c in convs for m in c.messages}
    rank = {}
    for c in convs:
        ids = keywords[c.id]
        top = ids[:30]
        bonus = 0.0 if ASSISTANT_ASK.search(c.question) else 3.0
        adjusted = [score + (bonus if roles[mid] == "user" else 0.0)
                    for mid, score in zip(top, scores[c.id], strict=False)]
        if len(adjusted) != len(top):
            raise ValueError(f"Missing reranker scores for {c.id}")
        order = sorted(range(len(top)), key=lambda j: (-adjusted[j], j))
        rank[c.id] = [top[j] for j in order] + ids[30:]
    return rank


def row(c, arm, ids):
    kept = set(ids)
    return {"qid": c.id, "kind": c.kind, "adapter": f"{arm} recent=0", "budget": BUDGET,
            "ids": ids, "recalled": bool(c.evidence_ids & kept),
            "recalled_all": all(g & kept for g in c.evidence_groups)}


def exchange_caps(convs, rank):
    from memory_recall_bench.external import RankedFromFile

    with TemporaryDirectory(dir=HERE) as tmp:
        path = Path(tmp) / "ranking.json"
        for k in (2, 3):
            path.write_text(json.dumps({qid: ids[:k] for qid, ids in rank.items()}), encoding="utf-8")
            adapter = RankedFromFile(str(path), convs, recent_share=0.0, pair=True)
            for c in convs:
                adapter.reset(BUDGET)
                for m in c.messages:
                    adapter.add(m)
                yield row(c, f"top{k}", list(adapter.context(c.question)))


def session_rows(convs, rank):
    for c in convs:
        sessions = defaultdict(dict)
        for m in c.messages:
            sessions[m.id.rsplit(":", 1)[0]][m.id] = m.tokens
        order = list(dict.fromkeys(mid.rsplit(":", 1)[0] for mid in rank[c.id]))
        for arm, candidates in (("sessions-top3", order[:3]), ("sessions-full", order)):
            ids, remaining = [], BUDGET
            for sid in candidates:
                session = sessions[sid]
                cost = sum(session.values())
                if cost <= remaining:
                    ids.extend(session)
                    remaining -= cost
            yield row(c, arm, ids)


def saved_contexts(args, convs, rank):
    top2, replay = [], {}
    for r in exchange_caps(convs, rank):
        if r["adapter"] == "top2 recent=0":
            top2.append(r)
        else:
            replay[r["qid"]] = set(r["ids"])

    rows = top2
    for path, arms in ((args.adaptive_contexts, {"top3", "top5", "cut6"}),
                       (args.full_contexts, {"full"})):
        for line in path.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if r["budget"] == BUDGET and r["adapter"] in {f"{arm} recent=0" for arm in arms}:
                if r["adapter"] == "top3 recent=0" and set(r["ids"]) != replay[r["qid"]]:
                    raise ValueError(f"Saved top3 disagrees with ranking replay for {r['qid']}")
                rows.append(r)
    validate_rows(rows, convs, ARMS)
    return rows


def validate_rows(rows, convs, arms):
    expected = {(c.id, f"{arm} recent=0") for c in convs for arm in arms}
    actual = {(r["qid"], r["adapter"]) for r in rows}
    if actual != expected or len(actual) != len(rows):
        raise ValueError("Expected exactly one context per question and arm")
    by_qid = {c.id: {m.id for m in c.messages} for c in convs}
    for r in rows:
        if not by_qid[r["qid"]].issuperset(r["ids"]):
            raise ValueError(f"Unknown context IDs for {r['qid']}")


def pilot_rows(rows, convs):
    from memory_recall_bench.types import approx_tokens

    questions = {c.id: approx_tokens(c.question) for c in convs}
    turns = {c.id: {m.id: approx_tokens(f"{m.role}: {m.content}") for m in c.messages} for c in convs}

    def estimate(r):
        qid, ids = r["qid"], r["ids"]
        sessions = {mid.rsplit(":", 1)[0] for mid in ids}
        return questions[qid] + sum(turns[qid][mid] for mid in ids) + len(sessions) * 10

    ordered = sorted((r for r in rows if r["adapter"] == "full recent=0"),
                     key=lambda r: (estimate(r), r["qid"]))
    return [{key: r[key] for key in ("qid", "adapter", "ids")} |
            {"estimated_input_tokens": estimate(r), "sample": sample}
            for sample, selected in (("shortest", ordered[:3]), ("longest", ordered[-3:]))
            for r in selected]


def instrument_pilot(worker):
    # Keep answers in memory until the shared judge consumes them.
    worker = worker.replace('data = {', 'worker_started = time.perf_counter()\ndata = {', 1)
    start = worker.index("part = Path(")
    body = worker[worker.index("        q = data[qid]", start):worker.index("        f.write(", start)]
    body = dedent(body).replace('try:\n    prompt = ', 'prompt = ', 1)
    body = body.replace('    a, count, reason = long_answer', '''input_tokens = len(tok(prompt).input_ids)
started = time.perf_counter()
try:
    a, count, reason = long_answer''', 1)
    body += '''reports.append({"qid": qid, "sample": items[(qid, ids)]["sample"],
                "estimated_input_tokens": items[(qid, ids)]["estimated_input_tokens"],
                "input_tokens": input_tokens, "generated_tokens": count,
                "stop_reason": reason, "wall_seconds": time.perf_counter() - started})
'''
    end = worker.index("answers = [done[k]", start)
    worker = (worker[:start] + "done, reports = {}, []\n"
              + "for qid, ids in keys:\n" + "".join("    " + line + "\n" for line in body.splitlines())
              + worker[end:])
    start = worker.index("verdicts = generate(judges, 4)")
    return worker[:start] + '''started = time.perf_counter()
verdicts = generate(judges, 4)
judge_seconds = time.perf_counter() - started
work = Path("/kaggle/working")
(work / f"pilot_device_{WORKER}.json").write_text(json.dumps({
    "device": WORKER,
    "gpu_name": torch.cuda.get_device_name(0),
    "max_memory_allocated": torch.cuda.max_memory_allocated(0),
    "max_memory_reserved": torch.cuda.max_memory_reserved(0),
    "judge_seconds": judge_seconds,
    "worker_seconds": time.perf_counter() - worker_started,
    "prompts": reports,
}))
(work / f"pilot_sealed_{WORKER}.json").write_text(json.dumps([
    {"qid": row["qid"], "verdict": verdict,
     "correct": row["stop_reason"] != "oom" and verdict.strip().lower().startswith("yes")}
    for row, (verdict, _, _) in zip(answers, verdicts)
]))
'''


PILOT_OUTPUT = """devices, verdicts = [], []
for i in range(workers):
    hardware = work / f'pilot_device_{i}.json'
    sealed = work / f'pilot_sealed_{i}.json'
    devices.append(json.loads(hardware.read_text()))
    verdicts.extend(json.loads(sealed.read_text()))
(work / 'pilot.json').write_text(json.dumps({'devices': devices}, indent=2))
(work / 'pilot_verdicts_sealed.json').write_text(json.dumps(verdicts, indent=2))
for i in range(workers):
    (work / f'pilot_device_{i}.json').unlink()
    (work / f'pilot_sealed_{i}.json').unlink()
"""


def worker_source(size, pilot=False):
    shared = runpy.run_path(str(HERE.parent / "reader-size/build_kernel.py"))
    reader = READERS[size]
    worker = shared["build_worker"](reader)
    if size != "4b":
        load = 'model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float16, device_map="cuda:0").eval()'
        if worker.count(load) != 2:
            raise ValueError("Reader-size worker load statements changed")
        worker = worker.replace(load, (
            "from transformers import BitsAndBytesConfig\n"
            'quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",\n'
            "                           bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16)\n"
            "model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float16,\n"
            '                                             device_map="cuda:0", quantization_config=quant).eval()'
        ), 1)
    if pilot:
        worker = instrument_pilot(worker)
    compile(worker, "worker.py", "exec")
    return worker


def write_kernel(size, rows, max_answer_tokens, sessions=False, pilot=False):
    suffix = f"{size}-pilot" if pilot else (f"{size}-sessions" if sessions else size)
    kid = f"lme-cap-vs-reader-{suffix}"
    payload = "\n".join(json.dumps(r) for r in rows) + "\n"
    blob = base64.b64encode(gzip.compress(payload.encode(), compresslevel=9, mtime=0)).decode()
    nb = nbf.v4.new_notebook(metadata={
        "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
        "language_info": {"name": "python"},
    })
    nb.cells = [nbf.v4.new_markdown_cell(f"# {kid}\n\nReader checkpoint: {READERS[size]}.")]
    if size != "4b":
        nb.cells.append(nbf.v4.new_code_cell(
            "import subprocess, sys\n"
            "subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'bitsandbytes==0.48.2'], check=True)"
        ))
    nb.cells.extend([
        nbf.v4.new_code_cell(
            "import base64, gzip, urllib.request\n"
            "from pathlib import Path\n"
            "work = Path('/kaggle/working')\n"
            f"urllib.request.urlretrieve({DATA_URL!r}, work / 'lme.json')\n"
            f"(work / 'contexts.jsonl').write_bytes(gzip.decompress(base64.b64decode({blob!r})))"
        ),
        nbf.v4.new_code_cell("%%writefile /kaggle/working/worker.py\n" + worker_source(size, pilot)),
        nbf.v4.new_code_cell(
            "import json, os, subprocess, sys, torch\n"
            "workers = torch.cuda.device_count()\n"
            "if not workers:\n"
            "    raise RuntimeError('A GPU accelerator is required')\n"
            "(work / 'worker_count.txt').write_text(str(workers))\n"
            "procs = [subprocess.Popen([sys.executable, str(work / 'worker.py'), str(i), str(workers),\n"
            f"                           '--max-answer-tokens', {str(max_answer_tokens)!r}],\n"
            "                          env={**os.environ, 'CUDA_VISIBLE_DEVICES': str(i)}) for i in range(workers)]\n"
            "codes = [proc.wait() for proc in procs]\n"
            "if any(codes):\n"
            "    raise RuntimeError(f'Worker exit codes: {codes}')\n"
            + (PILOT_OUTPUT if pilot else
            "for i in range(workers):\n"
            "    raw = work / f'answers_raw_{i}.jsonl'\n"
            "    if any(json.loads(line)['stop_reason'] == 'oom' for line in raw.read_text().splitlines()):\n"
            "        raise RuntimeError(f'Worker {i} had OOM answers. Resolve before scoring.')\n")
            + "(work / 'lme.json').unlink()"
        ),
    ])
    folder = HERE / f"kernel-{suffix}"
    folder.mkdir(exist_ok=True)
    nbf.validate(nb)
    nbf.write(nb, folder / f"{kid}.ipynb")
    (folder / "kernel-metadata.json").write_text(json.dumps({
        "id": f"deepanjalshukla95/{kid}", "title": kid.replace("-", " "),
        "code_file": f"{kid}.ipynb", "language": "python", "kernel_type": "notebook",
        "is_private": True, "enable_gpu": True, "enable_internet": True,
        "dataset_sources": [], "competition_sources": [], "kernel_sources": [],
    }, indent=2) + "\n", encoding="utf-8")
    print(f"Built {folder.name}: {len(rows)} rows, "
          f"{len({(r['qid'], tuple(sorted(r['ids']))) for r in rows})} distinct prompts")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path,
                        default=MAIN / "kaggle/longmemeval-full/data/longmemeval_s_cleaned.json")
    parser.add_argument("--keywords", type=Path, default=MAIN / "kaggle/precision-packing/aim_kw.json")
    parser.add_argument("--scores", type=Path, default=MAIN / "kaggle/rerank-topn/out/rerank_topn.json")
    parser.add_argument("--adaptive-contexts", type=Path,
                        default=MAIN / "kaggle/precision-packing/out-adaptive/contexts.jsonl")
    parser.add_argument("--full-contexts", type=Path,
                        default=MAIN / "kaggle/precision-packing/out-matched/contexts.jsonl")
    parser.add_argument("--bench-src", type=Path, default=MAIN / "projects/memory-recall-bench/src")
    parser.add_argument("--max-answer-tokens", type=int, default=120)
    parser.add_argument("--sessions", action="store_true", help="also build the optional 4B whole-session kernel")
    parser.add_argument("--pilot", action="store_true", help="build only the 14B and 8B hardware pilots")
    args = parser.parse_args()
    if args.max_answer_tokens < 1:
        parser.error("--max-answer-tokens must be positive")
    sys.path.insert(0, str(args.bench_src))
    from memory_recall_bench.datasets import load_longmemeval

    convs = load_longmemeval(args.data)
    if len(convs) != 479:
        raise ValueError(f"Expected 479 evidence questions, found {len(convs)}")
    rank = fixed_rank(convs, read_json(args.keywords), read_json(args.scores)["scores"])
    rows = saved_contexts(args, convs, rank)
    if args.pilot:
        sample = pilot_rows(rows, convs)
        for size in ("14b", "8b"):
            write_kernel(size, sample, args.max_answer_tokens, pilot=True)
        return
    for size in READERS:
        write_kernel(size, rows, args.max_answer_tokens)
    if args.sessions:
        arms = ("sessions-top3", "sessions-full")
        optional_rows = list(session_rows(convs, rank))
        validate_rows(optional_rows, convs, arms)
        write_kernel("4b", optional_rows, args.max_answer_tokens, sessions=True)


if __name__ == "__main__":
    main()
