"""Export LoCoMo for the app retriever and build a private Kaggle notebook."""
import argparse
import ast
import base64
import gzip
import json
from pathlib import Path
import sys

import nbformat as nbf

HERE = Path(__file__).resolve().parent
REFERENCE = Path("C:/Projects/My git Resolve/projects/memory-recall-bench/src")
MODEL = "Qwen/Qwen3-4B-Instruct-2507"


def shared_worker():
    source = HERE.parent / "answer-accuracy" / "build_kernel.py"
    tree = ast.parse(source.read_text(encoding="utf-8-sig"))
    template = next(node.value.left.value for node in tree.body
                    if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "WORKER")
    worker = template % {"model": MODEL}
    compile(worker, "worker.py", "exec")
    return worker


def build(keywords, output, bench_src, pilot=False, shard=None, budget=8000):
    ranks = json.loads(keywords.read_text(encoding="utf-8-sig"))
    if not isinstance(ranks, dict) or not ranks:
        raise ValueError("Expected a nonempty question-to-ranking map")
    files = {name: (HERE / name).read_text(encoding="utf-8") for name in ("locomo.py", "packing.py")}
    if budget != 8000:  # budget-ratio follow-up: the only change is the packer budget
        assert files["packing.py"].count("BUDGET = 8000\n") == 1
        files["packing.py"] = files["packing.py"].replace("BUDGET = 8000\n", f"BUDGET = {int(budget)}\n")
    files["keywords.json"] = json.dumps(ranks)
    package = bench_src / "memory_recall_bench"
    for name in ("__init__", "adapters", "bm25", "datasets", "external", "runner", "types"):
        files[f"memory_recall_bench/{name}.py"] = (package / f"{name}.py").read_text(encoding="utf-8")
    tree = ast.parse((HERE.parent / "cap-vs-reader/build_kernel.py").read_text(encoding="utf-8-sig"))
    prior = next(ast.unparse(node) for node in tree.body if isinstance(node, ast.Assign)
                 and getattr(node.targets[0], "id", "") == "ASSISTANT_ASK")
    prepare = f"""import re
from pathlib import Path
from packing import run

{prior}
work = Path('/kaggle/working')
run(work / 'keywords.json', work, ASSISTANT_ASK, pilot={pilot!r}, shard={shard!r})
"""
    files["prepare.py"] = prepare
    files["worker.py"] = shared_worker()
    blob = base64.b64encode(gzip.compress(json.dumps(files).encode("utf-8"), mtime=0)).decode("ascii")
    setup = f"""import base64, gzip, json, os, subprocess, sys
from pathlib import Path

work = Path('/kaggle/working')
work.mkdir(exist_ok=True)
os.chdir(work)
if any(work.glob('answers_raw_*.jsonl')):
    raise RuntimeError('Use a fresh Kaggle session to avoid stale cached answers')
for name, source in json.loads(gzip.decompress(base64.b64decode({blob!r}))).items():
    path = work / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(source, encoding='utf-8')
subprocess.run([sys.executable, 'prepare.py'], check=True)
"""
    launch = """import torch

workers = torch.cuda.device_count()
if workers != 2:
    raise RuntimeError(f'Choose Kaggle T4 x2; found {workers} CUDA devices')
(work / 'worker_count.txt').write_text(str(workers), encoding='utf-8')
procs = [subprocess.Popen(
    [sys.executable, 'worker.py', str(i), str(workers)],
    env={**os.environ, 'CUDA_VISIBLE_DEVICES': str(i), 'PYTORCH_CUDA_ALLOC_CONF': 'expandable_segments:True'},
) for i in range(workers)]
statuses = [proc.wait() for proc in procs]
if any(statuses):
    raise RuntimeError(f'Reader/judge worker exit statuses: {statuses}')
(work / 'lme.json').unlink()
"""
    kid = "locomo-fixed-packing" + (f"-b{int(budget)}" if budget != 8000 else "") + ("-pilot" if pilot else "")
    if shard is not None:
        kid += f"-part{shard}"
    notebook = nbf.v4.new_notebook(cells=[
        nbf.v4.new_markdown_cell(
            f"# {kid}\n\nLoCoMo by Maharana et al. (ACL 2024), CC BY-NC 4.0. "
            "Source: https://github.com/snap-research/locomo"
        ),
        nbf.v4.new_code_cell("%pip install -q sentence-transformers"),
        nbf.v4.new_code_cell(setup),
        nbf.v4.new_code_cell(launch),
    ])
    # Kaggle's papermill runner needs a kernelspec (pilot v1 failed without it).
    notebook.metadata.update({"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                              "language_info": {"name": "python"}})
    nbf.validate(notebook)
    output.mkdir(parents=True, exist_ok=True)
    nbf.write(notebook, output / f"{kid}.ipynb")
    (output / "kernel-metadata.json").write_text(json.dumps({
        "id": f"deepanjalshukla95/{kid}", "title": kid.replace("-", " "),
        "code_file": f"{kid}.ipynb", "language": "python", "kernel_type": "notebook",
        "is_private": True, "enable_gpu": True, "enable_internet": True,
        "dataset_sources": [], "competition_sources": [], "kernel_sources": [],
    }, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bench-src", type=Path, default=REFERENCE)
    commands = parser.add_subparsers(dest="command", required=True)
    export = commands.add_parser("export")
    export.add_argument("output", type=Path)
    kernel = commands.add_parser("build")
    kernel.add_argument("keywords", type=Path)
    kernel.add_argument("output", type=Path)
    mode = kernel.add_mutually_exclusive_group()
    mode.add_argument("--pilot", action="store_true")
    mode.add_argument("--shard", type=int, choices=(1, 2, 3))
    kernel.add_argument("--budget", type=int, default=8000)
    args = parser.parse_args()
    if args.command == "export":
        sys.path.insert(0, str(args.bench_src))
        from collections import Counter
        from locomo import load
        from memory_recall_bench.external import export_conversations

        conversations, _ = load()
        args.output.parent.mkdir(parents=True, exist_ok=True)
        export_conversations(conversations, args.output)
        print(f"Eligible N={len(conversations)}; by category={dict(Counter(c.meta['category'] for c in conversations))}")
        print(f"By conversation={dict(Counter(c.meta['sample_id'] for c in conversations))}")
    else:
        build(args.keywords, args.output, args.bench_src, args.pilot, args.shard, args.budget)


if __name__ == "__main__":
    main()


