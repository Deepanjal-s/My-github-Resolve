"""Build the private leanmem LongMemEval_s notebook locally."""

import argparse
import base64
import gzip
import json
import py_compile
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import nbformat as nbf

HERE = Path(__file__).resolve().parent
PROJECTS = Path("C:/Projects/My git Resolve/projects")
KERNEL_ID = "lme-leanmem-eval"
NOTEBOOK = "leanmem-eval.ipynb"
HYBRID_KERNEL_ID = "lme-leanmem-hybrid"
HYBRID_NOTEBOOK = "leanmem-hybrid.ipynb"
DATA_URL = (
    "https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/"
    "resolve/main/longmemeval_s_cleaned.json"
)


def embedded_source():
    sources = {}
    for repo, package in (("leanmem", "threadrecall"), ("memory-recall-bench", "memory_recall_bench")):
        src = PROJECTS / repo / "src"
        for path in sorted((src / package).rglob("*.py")):
            sources[path.relative_to(src).as_posix()] = path.read_text(encoding="utf-8")
        if f"{package}/__init__.py" not in sources:
            raise FileNotFoundError(src / package / "__init__.py")
    return base64.b64encode(gzip.compress(json.dumps(sources).encode(), mtime=0)).decode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hybrid", action="store_true", help="Build the separate hybrid retrieval kernel")
    parser.add_argument("--smoke-data", type=Path, help="Verify the build on local evidence questions")
    args = parser.parse_args()
    title = "leanmem hybrid retrieval on LongMemEval_s" if args.hybrid else "leanmem retrieval on LongMemEval_s"
    notebook_name = HYBRID_NOTEBOOK if args.hybrid else NOTEBOOK
    kernel_id = HYBRID_KERNEL_ID if args.hybrid else KERNEL_ID
    embedding_setup = ""
    evaluation = "evaluate(data, working / 'contexts.jsonl', CrossEncoderReranker(), expected=479)"
    if args.hybrid:
        embedding_setup = (
            "missing = [name for name in ('onnxruntime', 'tokenizers', 'huggingface_hub')\n"
            "           if importlib.util.find_spec(name) is None]\n"
            "if missing:\n"
            "    subprocess.run([sys.executable, '-m', 'pip', 'install', *missing], check=True)\n"
        )
        evaluation = (
            "from threadrecall.embed import OnnxEmbedder\n\n"
            "evaluate(data, working / 'contexts.jsonl', CrossEncoderReranker(), "
            "expected=479, embedder=OnnxEmbedder())"
        )
    notebook = nbf.v4.new_notebook(cells=[
        nbf.v4.new_markdown_cell(f"# {title}\n\nPrivate CPU evaluation."),
        nbf.v4.new_code_cell(
            "import base64, gzip, json, sys\n"
            "from pathlib import Path\n\n"
            "def restore_sources(root):\n"
            f"    payload = {embedded_source()!r}\n"
            "    for name, source in json.loads(gzip.decompress(base64.b64decode(payload))).items():\n"
            "        path = root / name\n"
            "        path.parent.mkdir(parents=True, exist_ok=True)\n"
            "        path.write_text(source, encoding='utf-8')\n"
            "    sys.path.insert(0, str(root))\n"
        ),
        nbf.v4.new_code_cell(
            "import importlib.util, subprocess, urllib.request\n\n"
            "working = Path('/kaggle/working')\n"
            "restore_sources(working / 'src')\n"
            "if importlib.util.find_spec('sentence_transformers') is None:\n"
            "    subprocess.run([sys.executable, '-m', 'pip', 'install', 'sentence-transformers>=4'], check=True)\n"
            f"{embedding_setup}"
            "data = working / 'longmemeval_s_cleaned.json'\n"
            "if not data.exists():\n"
            "    download = data.with_suffix('.tmp')\n"
            f"    urllib.request.urlretrieve({DATA_URL!r}, download)\n"
            "    download.replace(data)\n"
        ),
        nbf.v4.new_code_cell((HERE / "evaluate.py").read_text(encoding="utf-8")),
        nbf.v4.new_code_cell(evaluation),
    ], metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
    nbf.validate(notebook)
    output = HERE / ("kernel-hybrid" if args.hybrid else "kernel")
    output.mkdir(exist_ok=True)
    nbf.write(notebook, output / notebook_name)
    metadata = {
        "id": f"deepanjalshukla95/{kernel_id}",
        "title": title,
        "code_file": notebook_name,
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": False,
        "enable_internet": True,
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [],
    }
    (output / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Built {output / notebook_name}")
    if args.smoke_data:
        verify(output / notebook_name, args.smoke_data, hybrid=args.hybrid)


class FakeEmbedder:
    model_name = "smoke"

    def __init__(self):
        self.seen = set()

    def embed(self, texts, *, query=False):
        from hashlib import sha256

        assert 0 < len(texts) <= 32
        vectors = []
        for text in texts:
            key = (query, text)
            assert key not in self.seen, "Repeated content reached the backend"
            self.seen.add(key)
            vectors.append(list(sha256(text.encode("utf-8")).digest()[:8]))
        return vectors


def verify(notebook_path, data, *, hybrid=False):
    notebook = nbf.read(notebook_path, as_version=4)
    with TemporaryDirectory(prefix="leanmem-eval-") as directory:
        root = Path(directory)
        code = []
        for index, cell in enumerate(notebook.cells):
            if cell.cell_type == "code":
                path = root / f"cell_{index}.py"
                path.write_text(cell.source, encoding="utf-8")
                py_compile.compile(str(path), doraise=True)
                code.append(path)

        namespace = {}
        exec(code[0].read_text(encoding="utf-8"), namespace)
        src = root / "src"
        namespace["restore_sources"](src)
        try:
            sources = sorted(src.rglob("*.py"))
            for path in sources:
                py_compile.compile(str(path), doraise=True)
            print(f"Compiled {len(code)} notebook code cells and {len(sources)} restored modules")
            # Skip Kaggle setup and exercise the extracted evaluator on local data.
            exec(code[2].read_text(encoding="utf-8"), namespace)
            output = root / "contexts.jsonl"
            count = 2 if hybrid else 3
            embedder = FakeEmbedder() if hybrid else None
            namespace["evaluate"](data, output, namespace["NoopReranker"](),
                                  expected=count, limit=count, embedder=embedder)
            rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
            by_question = {}
            for row in rows:
                by_question.setdefault(row["qid"], {})[row["adapter"]] = row
                assert row["tokens"] <= 8000
                assert len(row["ids"]) == len(set(row["ids"]))
                assert not row["recalled_all"] or row["recalled"]
            assert len(rows) == 4 * count and len(by_question) == count
            for arms in by_question.values():
                if hybrid:
                    assert set(arms) == {"fixed_k5", "hybrid_k5", "hybrid_k10", "hybrid_margin6"}
                else:
                    assert set(arms) == {"fixed_k5", "fixed_k10", "margin6", "bm25_k5"}
                    assert arms["fixed_k5"]["ids"] == arms["bm25_k5"]["ids"]
            if hybrid:
                assert {query for query, _ in embedder.seen} == {False, True}
            print(f"Smoke test passed: {count} questions, 4 arms, {len(rows)} context rows")
        finally:
            sys.path.remove(str(src))


if __name__ == "__main__":
    main()
