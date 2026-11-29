"""Build the private leanmem answer accuracy notebook from retrieval contexts."""

import argparse
import ast
import base64
from collections import Counter
import gzip
import json
from pathlib import Path
import py_compile
from tempfile import TemporaryDirectory

import nbformat as nbf

HERE = Path(__file__).resolve().parent
DEFAULT_CONTEXTS = Path("C:/Projects/My git Resolve/kaggle/leanmem-eval/out/contexts.jsonl")
ARMS = ("fixed_k5", "fixed_k10", "margin6", "bm25_k5")
FIELDS = ("qid", "ids", "adapter", "budget", "recalled", "recalled_all", "kind")
MODEL = "Qwen/Qwen3-4B-Instruct-2507"
DATA_URL = (
    "https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/"
    "resolve/main/longmemeval_s_cleaned.json"
)
NOTEBOOK = "leanmem-accuracy.ipynb"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("contexts", nargs="?", type=Path, default=DEFAULT_CONTEXTS)
    parser.add_argument("--hybrid", action="store_true", help="score the hybrid contexts (separate kernel)")
    args = parser.parse_args()
    global ARMS
    name = "lme-leanmem-accuracy"
    out_dir = "kernel-accuracy"
    if args.hybrid:  # fixed_k5 is the BM25-candidate default, the comparator
        ARMS = ("fixed_k5", "hybrid_k5", "hybrid_k10", "hybrid_margin6")
        name, out_dir = "lme-leanmem-accuracy-hybrid", "kernel-accuracy-hybrid"

    with args.contexts.open(encoding="utf-8") as source:
        rows = [{field: row[field] for field in FIELDS} for row in map(json.loads, source)
                if row["adapter"] in ARMS]
    counts = Counter(row["adapter"] for row in rows)
    questions = {row["qid"] for row in rows}
    if not questions or any(
        counts[arm] != len(questions)
        or {row["qid"] for row in rows if row["adapter"] == arm} != questions
        for arm in ARMS
    ):
        parser.error("Expected one row per question per arm")
    if any(row["budget"] != 8000 for row in rows):
        parser.error("Expected an 8000 budget for every row")

    # Reuse the reader/judge worker verbatim, as in precision-packing.
    src = (HERE.parent / "answer-accuracy" / "build_kernel.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    worker_tmpl = next(n.value.left.value for n in tree.body if isinstance(n, ast.Assign)
                       and getattr(n.targets[0], "id", "") == "WORKER")
    worker = (worker_tmpl % {"model": MODEL}).strip()
    with TemporaryDirectory(prefix="leanmem-accuracy-") as directory:
        path = Path(directory) / "worker.py"
        path.write_text(worker + "\n", encoding="utf-8")
        py_compile.compile(str(path), doraise=True)

    contexts = "".join(json.dumps(row) + "\n" for row in rows)
    blob = base64.b64encode(gzip.compress(contexts.encode(), mtime=0)).decode()
    notebook = nbf.v4.new_notebook(cells=[
        nbf.v4.new_markdown_cell("# leanmem answer accuracy on LongMemEval_s"),
        nbf.v4.new_code_cell(
            "import base64, gzip, urllib.request\n"
            "from pathlib import Path\n"
            "working = Path('/kaggle/working')\n"
            "data = working / 'lme.json'\n"
            "if not data.exists():\n"
            "    download = data.with_suffix('.tmp')\n"
            f"    urllib.request.urlretrieve({DATA_URL!r}, download)\n"
            "    download.replace(data)\n"
            f"(working / 'contexts.jsonl').write_bytes(gzip.decompress(base64.b64decode({blob!r})))"
        ),
        nbf.v4.new_code_cell("%%writefile /kaggle/working/worker.py\n" + worker),
        nbf.v4.new_code_cell(
            "import os, subprocess, sys, torch\n"
            "count = max(1, torch.cuda.device_count())\n"
            "(working / 'worker_count.txt').write_text(str(count))\n"
            "procs = [subprocess.Popen(\n"
            "    [sys.executable, str(working / 'worker.py'), str(i), str(count)],\n"
            "    env={**os.environ, 'CUDA_VISIBLE_DEVICES': str(i),\n"
            "         'PYTORCH_CUDA_ALLOC_CONF': 'expandable_segments:True'},\n"
            ") for i in range(count)]\n"
            "codes = [proc.wait() for proc in procs]\n"
            "if any(codes):\n"
            "    raise RuntimeError(f'Answer worker exit codes: {codes}')\n"
            "(working / 'lme.json').unlink()\n"
            "(working / 'worker.py').unlink()"
        ),
    ], metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
    nbf.validate(notebook)
    output = HERE / out_dir
    output.mkdir(exist_ok=True)
    nbf.write(notebook, output / NOTEBOOK)
    metadata = {
        "id": f"deepanjalshukla95/{name}",
        "title": name.replace("-", " "),
        "code_file": NOTEBOOK,
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [],
    }
    (output / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    for arm in ARMS:
        print(f"{arm}: {counts[arm]}")
    print("Distinct (qid, ids) pairs:", len({(row["qid"], tuple(sorted(row["ids"]))) for row in rows}))
    print(f"Built {output / NOTEBOOK} and compiled its worker")


if __name__ == "__main__":
    main()
