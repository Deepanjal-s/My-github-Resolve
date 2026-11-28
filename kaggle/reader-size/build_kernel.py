"""Build a private GPU notebook for the LongMemEval_s reader-size sweep."""
import argparse
import ast
import base64
import gzip
import json
import re
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import nbformat as nbf

HERE = Path(__file__).resolve().parent
MAIN = Path("C:/Projects/My git Resolve")
DATA = MAIN / "kaggle/longmemeval-full/data/longmemeval_s_cleaned.json"
READERS = {"Qwen/Qwen3-1.7B": "1p7b", "Qwen/Qwen3-0.6B": "0p6b"}
JUDGE = "Qwen/Qwen3-4B-Instruct-2507"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reader", required=True, choices=READERS)
    parser.add_argument("keywords", nargs="?", type=Path, default=MAIN / "kaggle/precision-packing/aim_kw.json")
    parser.add_argument("--scores", type=Path, default=MAIN / "kaggle/rerank-topn/out/rerank_topn.json")
    parser.add_argument("--cut6", action="store_true", help="include the adaptive cut6 arm")
    args = parser.parse_args()

    sys.path.insert(0, str(MAIN / "projects/memory-recall-bench/src"))
    from memory_recall_bench.datasets import load_longmemeval
    from memory_recall_bench.external import RankedFromFile

    kw = json.loads(args.keywords.read_text(encoding="utf-8"))
    scores = json.loads(args.scores.read_text(encoding="utf-8"))["scores"]
    raw = json.loads(DATA.read_text(encoding="utf-8"))
    n, user_bonus = 30, 3.0
    role = {f"{sid}:{i}": m["role"] for q in raw for sid, sess in zip(q["haystack_session_ids"], q["haystack_sessions"])
            for i, m in enumerate(sess)}
    qtext = {q["question_id"]: q["question"] for q in raw}
    AA = re.compile(r"\byou\b.*\b(said|say|told|tell|mention|recommend|suggest|gave|give|list|provide|explain)", re.I)
    rank, adjusted_scores = {}, {}
    for cid, ids in kw.items():
        top = ids[:n]
        bonus = 0.0 if AA.search(qtext[cid]) else user_bonus
        adjusted = [scores[cid][j] + (bonus if role[mid] == "user" else 0.0)
                    for j, mid in enumerate(top)]
        order = sorted(range(len(top)), key=lambda j: (-adjusted[j], j))
        rank[cid] = [top[j] for j in order] + ids[n:]
        adjusted_scores[cid] = adjusted

    del raw
    convs = load_longmemeval(str(DATA))
    arms = [(f"top{k}", k) for k in (3, 5, 10, 20)]
    if args.cut6:
        arms.append(("cut6", None))
    arms.append(("full", None))
    budget = 8000
    rows = []
    tokens = {m.id: m.tokens for c in convs for m in c.messages}
    with TemporaryDirectory() as tmp:
        ranking_file = Path(tmp) / "ranking.json"
        for arm, k in arms:
            name = f"{arm} recent=0"
            ranking = rank
            if k is not None:
                ranking = {cid: ids[:k] for cid, ids in rank.items()}
            elif arm == "cut6":
                ranking = {cid: ids[:cut6(adjusted_scores[cid])] for cid, ids in rank.items()}
            ranking_file.write_text(json.dumps(ranking), encoding="utf-8")
            adapter = RankedFromFile(str(ranking_file), convs, name=name, recent_share=0.0, pair=True)
            arm_rows = []
            for c in convs:
                adapter.reset(budget)
                for m in c.messages:
                    adapter.add(m)
                ids = list(adapter.context(c.question))
                kept = set(ids)
                arm_rows.append({"qid": c.id, "kind": c.kind, "adapter": name, "budget": budget, "ids": ids,
                                 "recalled": bool(c.evidence_ids & kept),
                                 "recalled_all": all(g & kept for g in c.evidence_groups)})
            count = len(arm_rows)
            print(f"{name:22s} recall_all {100 * sum(r['recalled_all'] for r in arm_rows) / count:5.1f}  "
                  f"mean msgs {sum(len(r['ids']) for r in arm_rows) / count:5.1f}  "
                  f"mean tokens {sum(tokens[i] for r in arm_rows for i in r['ids']) / count:6.0f}")
            rows.extend(arm_rows)
    print("distinct (question, context) pairs:", len({(r["qid"], tuple(sorted(r["ids"]))) for r in rows}))
    write_notebook(args.reader, rows)


def cut6(scores):
    best = max(scores, default=float("-inf"))
    return min(20, max(1, sum(score >= best - 6 for score in scores)))


def build_worker(reader):
    src = (HERE.parent / "answer-accuracy/build_kernel.py").read_text(encoding="utf-8")
    # Read the shared template without executing the reference notebook builder.
    tree = ast.parse(src)
    template = next(n.value.left.value for n in tree.body if isinstance(n, ast.Assign)
                    and getattr(n.targets[0], "id", "") == "WORKER")
    edited = template % {"model": reader}
    model_load = (
        'tok = AutoTokenizer.from_pretrained(MODEL); tok.padding_side = "left"\n'
        'model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float16, device_map="cuda:0").eval()'
    )
    edits = {
        'import json, sys, time': 'import gc, json, sys, time',
        f'MODEL = "{reader}"': f'READER = {reader!r}\nJUDGE = {JUDGE!r}\nMODEL = READER',
        '    return tok.apply_chat_template([{"role": "user", "content": t}], tokenize=False, add_generation_prompt=True)':
            '    messages = [{"role": "user", "content": t}]\n'
            '    if MODEL == READER:\n'
            '        try:\n'
            '            return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,\n'
            '                                           enable_thinking=False)\n'
            '        except TypeError as exc:\n'
            '            if "enable_thinking" not in str(exc):\n'
            '                raise\n'
            '    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)',
        'judges = []': 'del model, tok\ngc.collect()\ntorch.cuda.empty_cache()\nMODEL = JUDGE\n'
                      + model_load + '\njudges = []',
    }
    if edited.count(model_load) != 1:
        raise ValueError("Answer-accuracy WORKER model loading changed")
    for old, new in edits.items():
        if edited.count(old) != 1:
            raise ValueError(f"Answer-accuracy WORKER template changed near {old!r}")
        edited = edited.replace(old, new)
    return edited.strip()


def write_notebook(reader, rows):
    worker = build_worker(reader)
    short = READERS[reader]
    kid = f"lme-reader-size-{short}"
    ctx_jsonl = "\n".join(json.dumps(r) for r in rows) + "\n"
    blob = base64.b64encode(gzip.compress(ctx_jsonl.encode(), compresslevel=9, mtime=0)).decode()  # plain JSON this size fails to push
    nb = nbf.v4.new_notebook()
    nb.cells = [
        nbf.v4.new_markdown_cell(f"# Reader-size sweep (LongMemEval_s)\n\nReader: {reader}. Judge: {JUDGE}."),
        nbf.v4.new_code_cell(
            "import urllib.request, os, gzip, base64\n"
            "if not os.path.exists('/kaggle/working/lme.json'):\n"
            "    urllib.request.urlretrieve('https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/"
            "resolve/main/longmemeval_s_cleaned.json', '/kaggle/working/lme.json')\n"
            f"open('/kaggle/working/contexts.jsonl', 'wb').write(gzip.decompress(base64.b64decode({blob!r})))"),
        nbf.v4.new_code_cell("%%writefile /kaggle/working/worker.py\n" + worker),
        nbf.v4.new_code_cell(
            "import subprocess, os, torch\n"
            "W = max(1, torch.cuda.device_count())\n"
            "with open('/kaggle/working/worker_count.txt', 'w') as f:\n"
            "    f.write(str(W))\n"
            "procs = [subprocess.Popen(['python', '/kaggle/working/worker.py', str(i), str(W)],\n"
            "          env={**os.environ, 'CUDA_VISIBLE_DEVICES': str(i), 'PYTORCH_CUDA_ALLOC_CONF': 'expandable_segments:True'}) for i in range(W)]\n"
            "codes = [p.wait() for p in procs]\n"
            "if any(codes):\n"
            "    raise RuntimeError(f'Worker exit codes: {codes}')\n"
            "for p in ['lme.json', 'worker.py']:\n"
            "    os.remove('/kaggle/working/' + p)"),
    ]
    nb["metadata"] = {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                      "language_info": {"name": "python"}}
    d = HERE / f"kernel-{short}"
    d.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, d / f"{kid}.ipynb")
    (d / "kernel-metadata.json").write_text(json.dumps({
        "id": f"deepanjalshukla95/{kid}", "title": kid.replace("-", " "),
        "code_file": f"{kid}.ipynb", "language": "python", "kernel_type": "notebook",
        "is_private": True, "enable_gpu": True, "enable_internet": True,
        "dataset_sources": [], "competition_sources": [], "kernel_sources": [],
    }, indent=1))
    print("built", d)


if __name__ == "__main__":
    main()
