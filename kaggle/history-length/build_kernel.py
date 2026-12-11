"""Export histories for keyword retrieval and build the private C82 Kaggle kernel."""

import argparse
import ast
import base64
from dataclasses import replace
import gzip
import hashlib
import json
from pathlib import Path
import runpy
import sys

from prepare import LENGTHS, N_QUESTIONS, load_histories, read_json


HERE = Path(__file__).resolve().parent
MAIN = Path("C:/Projects/My git Resolve")
DATA = MAIN / "kaggle/longmemeval-full/data/longmemeval_s_cleaned.json"
LEGACY_KEYWORDS = MAIN / "kaggle/precision-packing/aim_kw.json"
BENCH_SRC = MAIN / "projects/memory-recall-bench/src"
DATA_URL = (
    "https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/"
    "resolve/98d7416c24c778c2fee6e6f3006e7a073259d48f/longmemeval_s_cleaned.json"
)
DATA_SHA256 = "d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442"
KERNEL = "lme-history-length"
PACKAGE_FILES = ("__init__", "adapters", "bm25", "datasets", "external", "runner", "types")


def sha256(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def export(run_dir, dataset, legacy_keywords, bench_src):
    sys.path.insert(0, str(bench_src))
    from memory_recall_bench.external import export_conversations

    if sha256(dataset) != DATA_SHA256:
        raise ValueError(f"Dataset checksum differs from the pinned precision-packing input: {dataset}")
    cohort = set(read_json(legacy_keywords))
    histories, lengths = load_histories(dataset, cohort)
    run_dir.mkdir(parents=True, exist_ok=True)
    manifest = {"cohort": sorted(cohort), "data_sha256": DATA_SHA256, "export_sha256": {}}
    for length in LENGTHS:
        path = run_dir / f"{length}.jsonl"
        # The app keys imported turns by ID. Duplicate raw occurrences have identical turns.
        for_export = [replace(c, messages=list({m.id: m for m in c.messages}.values()))
                      for c in histories[length]]
        export_conversations(for_export, path)
        manifest["export_sha256"][length] = sha256(path)
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    for length in LENGTHS:
        tokens = [item[length] for item in lengths.values()]
        print(f"{length}: {len(tokens)} questions, mean {sum(tokens) / len(tokens):,.0f} estimated tokens")
    print(f"Evidence alone above 10,000 tokens: {sum(x['evidence'] > 10_000 for x in lengths.values())}")


def bundle(run_dir, bench_src):
    manifest = read_json(run_dir / "manifest.json")
    cohort = manifest["cohort"]
    if len(cohort) != N_QUESTIONS or len(set(cohort)) != N_QUESTIONS or manifest["data_sha256"] != DATA_SHA256:
        raise ValueError("Run export must use the pinned dataset and all 479 distinct questions")
    package = bench_src / "memory_recall_bench"
    files = {f"memory_recall_bench/{name}.py": (package / f"{name}.py").read_text(encoding="utf-8")
             for name in PACKAGE_FILES}
    for name in ("haystack.py", "prepare.py"):
        files[name] = (HERE / name).read_text(encoding="utf-8")
    files["cohort.json"] = json.dumps(cohort)

    for length in LENGTHS:
        name = f"{length}-keywords.json"
        settings = read_json(run_dir / f"{name}.settings.json")
        expected = manifest["export_sha256"][length]
        if settings["input"] != expected or settings["embed"] is not False or settings["rerank"] is not False:
            raise ValueError(f"{name} must come from the matching keyword-only export")
        ranks = read_json(run_dir / name)
        if ranks.keys() != set(cohort):
            raise ValueError(f"{name} does not cover the original cohort")
        files[name] = json.dumps(ranks)

    # Read the original prior without executing the precision-packing builder's CLI.
    precision = ast.parse((HERE.parent / "precision-packing/build_kernel.py").read_text(encoding="utf-8-sig"))
    rank_builder = next(node for node in precision.body
                        if isinstance(node, ast.FunctionDef) and node.name == "build_ranked_rows")
    prior = next(ast.unparse(node) for node in rank_builder.body if isinstance(node, ast.Assign)
                 and getattr(node.targets[0], "id", "") == "AA")
    files["run_prepare.py"] = f"import re\nfrom pathlib import Path\nfrom prepare import run\n\n{prior}\nrun(Path.cwd(), AA)\n"
    shared = runpy.run_path(str(HERE.parent / "second-benchmark/build_kernel.py"))
    files["worker.py"] = shared["shared_worker"]()
    for name, source in files.items():
        if name.endswith(".py"):
            compile(source, name, "exec")
    return files


def build(run_dir, output, bench_src):
    import nbformat as nbf

    files = bundle(run_dir, bench_src)
    blob = base64.b64encode(gzip.compress(json.dumps(files).encode("utf-8"), mtime=0)).decode("ascii")
    setup = f"""import base64, gzip, hashlib, json, os, subprocess, sys, urllib.request
from pathlib import Path
import torch

work = Path('/kaggle/working')
os.chdir(work)
workers = torch.cuda.device_count()
if workers != 2 or any('T4' not in torch.cuda.get_device_name(i) for i in range(workers)):
    raise RuntimeError('Choose the Kaggle GPU T4 x2 accelerator')
if any(work.glob('answers_raw_*.jsonl')):
    raise RuntimeError('Use a fresh Kaggle session to avoid stale cached answers')

for name, source in json.loads(gzip.decompress(base64.b64decode({blob!r}))).items():
    file = work / name
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(source, encoding='utf-8')

data = work / 'lme.json'
urllib.request.urlretrieve({DATA_URL!r}, data)
with data.open('rb') as source:
    if hashlib.file_digest(source, 'sha256').hexdigest() != {DATA_SHA256!r}:
        raise RuntimeError('Downloaded LongMemEval-S does not match the pinned SHA-256')
subprocess.run([sys.executable, 'run_prepare.py'], check=True)
"""
    launch = """(work / 'worker_count.txt').write_text(str(workers), encoding='utf-8')
procs = [
    subprocess.Popen(
        [sys.executable, 'worker.py', str(i), str(workers)],
        env={**os.environ, 'CUDA_VISIBLE_DEVICES': str(i),
             'PYTORCH_CUDA_ALLOC_CONF': 'expandable_segments:True'},
    )
    for i in range(workers)
]
statuses = [proc.wait() for proc in procs]
if any(statuses):
    raise RuntimeError(f'Reader/judge worker exit statuses: {statuses}')
data.unlink()
"""
    notebook = nbf.v4.new_notebook(
        cells=[
            nbf.v4.new_markdown_cell("# C82 · LongMemEval-S history length"),
            nbf.v4.new_code_cell("%pip install -q sentence-transformers"),
            nbf.v4.new_code_cell(setup),
            nbf.v4.new_code_cell(launch),
        ],
        metadata={
            "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
            "language_info": {"name": "python"},
        },
    )
    nbf.validate(notebook)
    output.mkdir(parents=True, exist_ok=True)
    nbf.write(notebook, output / f"{KERNEL}.ipynb")
    metadata = {
        "id": f"deepanjalshukla95/{KERNEL}", "title": "lme history length",
        "code_file": f"{KERNEL}.ipynb", "language": "python", "kernel_type": "notebook",
        "is_private": True, "enable_gpu": True, "enable_internet": True,
        "dataset_sources": [], "competition_sources": [], "kernel_sources": [],
    }
    (output / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Built private kernel in {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bench-src", type=Path, default=BENCH_SRC)
    commands = parser.add_subparsers(dest="command", required=True)
    export_command = commands.add_parser("export", help="write paired histories for the app keyword harness")
    export_command.add_argument("run_dir", type=Path)
    export_command.add_argument("--data", type=Path, default=DATA)
    export_command.add_argument("--legacy-keywords", type=Path, default=LEGACY_KEYWORDS)
    build_command = commands.add_parser("build", help="bundle the keyword rankings into the private notebook")
    build_command.add_argument("run_dir", type=Path)
    build_command.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.command == "export":
        export(args.run_dir, args.data, args.legacy_keywords, args.bench_src)
    else:
        build(args.run_dir, args.output, args.bench_src)


if __name__ == "__main__":
    main()
