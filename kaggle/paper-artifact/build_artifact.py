"""Build a scrubbed, offline reproduction bundle from the experiment workspace."""
import argparse
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import tempfile
from urllib.parse import quote

from verify_artifact import FRONTIERS, MODELS, jobs

HERE = Path(__file__).resolve().parent
RULES = {
    r"(?<![\w.+%'-])[\w.+%'-]+(?:@|%40)gmail(?:\.|%2e)com\b": "review@example.invalid",
    r"(?:https?://(?:www\.)?kaggle\.com/(?:code/|datasets/)?|/kaggle/input/(?:notebooks/|datasets/)?)?deepanjalshukla95[/\\]+[\w.-]+": "anonymous-resource",
    r"(?:git\+)?https?://github\.com/deepanjal-s(?:/[\w.@/-]+)?": "https://example.invalid/anonymous",
    r"(?:[a-z]:[/\\]+users[/\\]+deepa\b|[a-z]:[/\\]+projects(?:[/\\]+(?:my(?: |%20)git(?: |%20)resolve|codex-lab-[\w-]+))?)": "anonymous-workspace",
    r"(?:deepanjal[-_]?s(?:hukla(?:95)?)?|deepanjal|shukla)": "anonymous",
    r"\bnit(?:[ \t_-]|%20)+sikkim\b": "anonymous-institution",
    r"\b(?:my[-_ ]github[-_ ]resolve|my(?: |%20)git(?: |%20)resolve|threadrecall|ai-chat-memory)\b": "anonymous_project",
}
HINTS = ("gmail", "deepa", "shukla", "sikkim", "projects", "resolve", "threadrecall", "ai-chat-memory")
RUNS = """
precision-packing/out precision-packing/out-adaptive precision-packing/out-distractor
precision-packing/out-matched precision-packing/out-position reader-size/out-0p6b
reader-size/out-1p7b cap-vs-reader/kaggle_out/4b cap-vs-reader/kaggle_out/14b
answer-accuracy/out reranker/out packing-accuracy/out stronger-reader/out
"""
FILES = """
kaggle/reranker/out/recall.jsonl
kaggle/answer-accuracy/build_kernel.py
kaggle/answer-accuracy/kernel/answer-accuracy.ipynb
kaggle/packing-accuracy/kernel/packing-accuracy.ipynb
kaggle/reranker/kernel/reranker.ipynb
kaggle/precision-packing/kernel/precision-packing.ipynb
kaggle/precision-packing/kernel-matched/precision-packing-matched.ipynb
kaggle/precision-packing/kernel-adaptive/precision-packing-adaptive.ipynb
kaggle/precision-packing/kernel-distractor/precision-distractor.ipynb
kaggle/precision-packing/kernel-position/precision-position.ipynb
kaggle/reader-size/kernel-0p6b/lme-reader-size-0p6b.ipynb
kaggle/reader-size/kernel-1p7b/lme-reader-size-1p7b.ipynb
kaggle/cap-vs-reader/kernel-4b/lme-cap-vs-reader-4b.ipynb
kaggle/cap-vs-reader/kernel-14b/lme-cap-vs-reader-14b.ipynb
kaggle/stronger-reader/kernel/stronger-reader.ipynb
kaggle/longmemeval-full/kaggle_out/results.csv
kaggle/longmemeval-full/longmemeval-retrieval.ipynb
kaggle/mem0-full/score_full.py
kaggle/mem0-full/session_diverse.py
kaggle/mem0-full/out/shard1/mem0_rankings_shard0.json
kaggle/mem0-full/out/shard2/mem0_rankings_shard1.json
kaggle/mem0-full/out/shard3/mem0_rankings_shard2.json
kaggle/mem0-full/mem0_full_summary.json
kaggle/mem0-full/session_diverse_summary_k2.json
kaggle/mem0-full/session_diverse_summary_k3.json
kaggle/mem0-full/session_diverse_summary_k5.json
kaggle/mem0-full/session_diverse_summary_kall.json
kaggle/session-summaries/session_boost_summary.json
kaggle/session-summaries/subset60_ids.json
kaggle/session-summaries/summaries_qwen_0.jsonl
kaggle/session-summaries/summaries_qwen_1.jsonl
kaggle/session-summaries/score_sessions.py
kaggle/session-summaries/diag_session_rank.py
kaggle/session-summaries/variant_hits.py
kaggle/query-expansion/hybrid_prefix_out/hybrid_prefix_results.csv
kaggle/query-expansion/score_csv.py
projects/memory-recall-bench/pyproject.toml
projects/memory-recall-bench/README.md
projects/memory-recall-bench/LICENSE
projects/memory-recall-bench/examples/quickstart_offline.ps1
projects/memory-recall-bench/examples/quickstart_offline.sh
projects/memory-recall-bench/scripts/bm25_rankings.py
"""
TEXT_SUFFIXES = {".py", ".json", ".jsonl", ".ipynb", ".md", ".txt", ".csv", ".toml", ".sh", ".ps1"}
PATH_SHIMS = {
    "kaggle/precision-packing/paper_tables.py": (
        'SOURCE = Path("C:/Projects/My git Resolve/kaggle")',
        "SOURCE = Path(__file__).resolve().parents[1]",
    ),
}


def scrubber(extra=()):
    # Custom literal replacements come first so a full custom slug can win over a name.
    extra = sorted(set(extra), key=lambda value: (-len(value), value))
    rules = [(re.escape(value), f"anonymous-id-{index}")
             for index, value in enumerate(extra, 1)]
    # Match URI-encoded forms as well as raw identifiers.
    rules += [(re.escape(quote(value, safe="")), replacement)
              for value, (_, replacement) in zip(extra, rules)
              if quote(value, safe="") != value]
    rules += list(RULES.items())
    pattern = re.compile("|".join(f"(?P<rule{i}>{rule})" for i, (rule, _) in enumerate(rules)), re.I)

    def scrub(text):
        return pattern.sub(lambda match: rules[int(match.lastgroup[4:])][1], text)

    return scrub, pattern


def candidate(line, hints):
    lowered = line.lower()
    return any(hint in lowered for hint in hints)


def clean_notebook(text):
    book = json.loads(text)
    book["metadata"] = {}
    for cell in book["cells"]:
        cell["metadata"] = {}
        cell.pop("attachments", None)
        if cell["cell_type"] == "code":
            cell["outputs"] = []
            cell["execution_count"] = None
            source = cell["source"]
            lines = source.splitlines(keepends=True) if isinstance(source, str) else source
            cell["source"] = [
                "# Use the corresponding saved inputs from the bundle.\n"
                if "base64.b64decode(" in line and len(line) > 512 else line
                for line in lines
            ]
    return json.dumps(book, ensure_ascii=False, indent=1) + "\n"


def check_path(source, relative):
    candidate = source / relative
    if not candidate.is_file():
        raise ValueError(f"Missing required input: {relative}")
    if candidate.resolve() != candidate or not candidate.resolve().is_relative_to(source):
        raise ValueError(f"Linked input is forbidden: {relative}")
    return candidate


def plan(source):
    files = set(FILES.split())
    files.update(script for _, _, script, *_ in jobs() if script.startswith("kaggle/"))
    files.update(f"kaggle/judge-crosscheck/verdicts_{slug}.jsonl" for slug in MODELS.values())
    files.update(f"kaggle/judge-crosscheck/{name}.jsonl" for name in FRONTIERS)
    for run in RUNS.split():
        prefix = f"kaggle/{run}"
        files.add(f"{prefix}/contexts.jsonl")
        count_file = f"{prefix}/worker_count.txt"
        count = 2
        if (source / count_file).is_file():
            files.add(count_file)
            count = int(check_path(source, count_file).read_text(encoding="utf-8"))
        if count < 1:
            raise ValueError(f"Invalid worker count in {prefix}")
        files.update(f"{prefix}/answers_{index}.jsonl" for index in range(count))
    harness = source / "projects/memory-recall-bench"
    for selector in ("src/memory_recall_bench/**/*.py", "tests/test_*.py"):
        files.update(path.relative_to(source).as_posix() for path in harness.glob(selector))
    if "projects/memory-recall-bench/src/memory_recall_bench/__init__.py" not in files:
        raise ValueError("Benchmark harness source is missing")
    copies = {name: check_path(source, name) for name in sorted(files)}
    for _, output, *_ in jobs():
        copies[f"reference/{output}"] = check_path(source, output)
    for name in ("README.md", "fetch_data.py", "verify_artifact.py", "budget_4k_16k.py", "original_packing.py", "manuscript_diagnostics.py"):
        copies[name] = HERE / name
    return copies


def scan(root, pattern, hints=None):
    hits = []
    for path in sorted(root.rglob("*")):
        name = path.relative_to(root).as_posix()
        for match in pattern.finditer(name):
            hits.append(f"{name} (path): {match[0]}")
        if not path.is_file():
            continue
        try:
            value = path.read_text(encoding="utf-8-sig")
        except UnicodeDecodeError:
            print(f"Binary skipped: {name}")
            continue
        if "\0" in value:
            print(f"Binary skipped: {name}")
            continue
        for number, line in enumerate(value.split("\n"), 1):
            if hints is None or candidate(line, hints):
                hits.extend(f"{name}:{number}: {match[0]}" for match in pattern.finditer(line))
    return hits


def build(source, out, extras):
    copies = plan(source)
    # Slugs can identify the account even when found without a username.
    for name in sorted(copies):
        if name.endswith(".ipynb"):
            metadata = copies[name].with_name("kernel-metadata.json")
            if metadata.is_file():
                data = json.loads(check_path(source, metadata.relative_to(source)).read_text(encoding="utf-8-sig"))
                for field in ("id", "kernel_sources", "dataset_sources"):
                    values = [data.get(field, "")] if field == "id" else data.get(field, [])
                    for value in values:
                        owner, _, slug = value.partition("/")
                        if owner.casefold() == "deepanjalshukla95" and slug:
                            # Redact bare slugs, including when they appear in notebook filenames.
                            extras.add(slug)
    scrub, pattern = scrubber(extras)
    hints = (*HINTS, *(value.lower() for value in extras),
             *(quote(value, safe="").lower() for value in extras))
    with tempfile.TemporaryDirectory(prefix=".paper-artifact-", dir=out.parent) as temp:
        stage = Path(temp) / "bundle"
        for name, origin in copies.items():
            destination = stage / PurePosixPath(scrub(name))
            destination.parent.mkdir(parents=True, exist_ok=True)
            if destination.exists():
                raise ValueError(f"Scrubbed path collision: {name}")
            content = origin.read_bytes()
            try:
                value = content.decode("utf-8-sig")
            except UnicodeDecodeError:
                value = None
            if value is None or "\0" in value:
                if origin.suffix.lower() in TEXT_SUFFIXES or origin.name == "LICENSE":
                    raise ValueError(f"Expected UTF-8 text: {name}")
                print(f"Binary omitted: {name}")
                continue
            if name in PATH_SHIMS:
                original, relative = PATH_SHIMS[name]
                if value.count(original) != 1:
                    raise ValueError(f"Expected one path shim target: {name}")
                value = value.replace(original, relative)
            if name.startswith(("kaggle/mem0-full/", "kaggle/session-summaries/")) and name.endswith(".py"):
                if "from pathlib import Path" not in value:
                    value = "from pathlib import Path\n" + value
                value = value.replace(
                    r'r"C:\Projects\My git Resolve\projects\memory-recall-bench\src"',
                    'str(Path(__file__).resolve().parents[2] / "projects/memory-recall-bench/src")',
                ).replace(
                    r'r"C:\Projects\My git Resolve\kaggle\longmemeval-full"',
                    'Path(__file__).resolve().parents[1] / "longmemeval-full"',
                )
            if name.endswith(".ipynb"):
                value = clean_notebook(value)
            with destination.open("w", encoding="utf-8", newline="\n") as stream:
                for line in value.splitlines(keepends=True):
                    stream.write(scrub(line) if candidate(line, hints) else line)
        hits = scan(stage, pattern, hints)
        if hits:
            raise ValueError("Anonymity scan failed:\n" + "\n".join(hits))
        if out.exists():
            raise ValueError("--out must be a new directory")
        stage.rename(out)
    size = sum(path.stat().st_size for path in out.rglob("*") if path.is_file())
    print(f"Built {out} ({size:,} bytes); identifier scan passed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--identifiers", type=Path, help="JSON array of additional literal identifiers")
    args = parser.parse_args()
    source, out = args.src.resolve(), args.out.resolve()
    if not source.is_dir() or out.is_relative_to(source) or source.is_relative_to(out):
        parser.error("--src must be a directory separate from --out")
    if out.exists() or not out.parent.is_dir():
        parser.error("--out must be a new directory under an existing parent")
    try:
        values = json.loads(args.identifiers.read_text(encoding="utf-8-sig")) if args.identifiers else []
        if not isinstance(values, list) or any(not isinstance(value, str) or not value.strip() or "\n" in value or "\r" in value for value in values):
            raise ValueError("--identifiers must contain a JSON array of nonempty strings")
        build(source, out, set(values))
    except (OSError, ValueError) as error:
        parser.exit(1, f"Build failed: {error}\n")


if __name__ == "__main__":
    main()
