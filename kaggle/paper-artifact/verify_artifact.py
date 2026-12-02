"""Offline checks for the anonymous paper bundle."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

P = "kaggle/precision-packing"
C = "kaggle/cap-vs-reader"
J = "kaggle/judge-crosscheck"
A = "kaggle/answer-accuracy"
R = "kaggle/reranker"
S = "kaggle/stronger-reader"
K = "kaggle/packing-accuracy"
MODELS = {
    "google/gemini-3.1-flash-lite-preview": "google_gemini-3.1-flash-lite-preview",
    "openai/gpt-5.4-nano-2026-03-17": "openai_gpt-5.4-nano-2026-03-17",
    "anthropic/claude-sonnet-5@default": "anthropic_claude-sonnet-5_default",
}
FRONTIERS = [f"frontier_{list(MODELS.values())[i]}__judge_{list(MODELS.values())[2]}" for i in (0, 1)]
FRONTIER = FRONTIERS[0]


def jobs():
    """Yield paper area, output path, script and command arguments."""
    yield "Tables A-C and arm diagnostics", f"{P}/paper_tables.json", f"{P}/paper_tables.py"
    yield "Answerable cohort", f"{P}/sensitivity_470.json", f"{P}/sensitivity_470.py"
    yield "Paired errors", f"{P}/error_analysis.json", f"{P}/error_analysis.py"
    yield "Position test", f"{P}/position_summary.json", f"{P}/score_position.py"
    yield "Exact evidence turns", f"{P}/evidence_overlap.json", f"{P}/evidence_overlap.py"
    yield "Original packing and matched fill", f"{P}/precision_packing_summary.json", "original_packing.py"
    for directory, summary, base, budget in (
        (f"{P}/out-adaptive", "adaptive_summary_top5", "top5 recent=0", 8000),
        (f"{P}/out-adaptive", "adaptive_summary_top3", "top3 recent=0", 8000),
        (f"{P}/out-distractor", "distractor_summary", "top5 recent=0", 8000),
        (f"{P}/out-distractor", "distractor_vs_rand_summary", "top5+rand20 recent=0", 8000),
        ("kaggle/reader-size/out-0p6b", "../reader-size/summary_0p6b", "full recent=0", 8000),
        ("kaggle/reader-size/out-1p7b", "../reader-size/summary_1p7b", "full recent=0", 8000),
    ):
        output = Path(os.path.normpath(f"{P}/{summary}.json")).as_posix()
        yield Path(summary).name, output, f"{P}/score_answers.py", directory, "--base", base, "--base-budget", str(budget), "--summary", f"{summary}.json"
    for name, options in (
        ("h3_legacy_4b", ("--legacy-4b", P)),
        ("analysis_4b", ("--anchor", f"{C}/kaggle_out/4b")),
        ("analysis_14b", ("--anchor", f"{C}/kaggle_out/4b", "--larger", f"{C}/kaggle_out/14b")),
    ):
        output = f"{C}/{name}.json"
        yield name, output, f"{C}/analyze.py", *options, "--out", output
    for model, slug in MODELS.items():
        for cohort in ("default", "capvr"):
            suffix = "" if cohort == "default" else "_capvr"
            yield f"Regrade {cohort} {slug}", f"{J}/regrade_{slug}{suffix}.json", f"{J}/regrade.py", "--score", "--model", model, "--set", cohort
    yield "External judge majority", f"{J}/judge_crosscheck.json", f"{J}/majority.py"
    yield "14B external judges", f"{J}/capvr_judges.json", f"{J}/capvr_h1.py"
    models = list(MODELS)
    for i, name in enumerate(FRONTIERS):
        yield f"API reader {models[i]}", f"{J}/{name}.summary.json", f"{J}/frontier_readers.py", "--score", "--reader", models[i], "--judge", models[2]
    yield "Earlier hybrid accuracy", f"{A}/answer_accuracy_summary.json", f"{A}/score_answers.py", f"{A}/out"
    yield "BGE accuracy", f"{R}/answer_accuracy_summary.json", f"{R}/score_answers.py", f"{R}/out"
    yield "BGE recall", f"{R}/recall_summary.json", f"{R}/score_recall.py", f"{R}/out"
    yield "Recall-only packing", f"{K}/packing_accuracy_summary.json", f"{K}/score_answers.py", f"{K}/out"
    yield "8B comparison", f"{S}/stronger_reader_summary.json", f"{S}/score_compare.py", f"{S}/out", f"{A}/out"


def numbers(value, path=()):
    """Keep numeric and boolean leaves indexed by field and row."""
    if type(value) in (bool, int, float):
        yield path, (type(value).__name__, value)
    elif isinstance(value, dict):
        for key, child in value.items():
            yield from numbers(child, (*path, key))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            yield from numbers(child, (*path, index))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def compare(actual, expected):
    actual, expected = dict(numbers(actual)), dict(numbers(expected))
    if not expected:
        raise ValueError("reference contains no numeric results")
    for path in sorted(actual.keys() | expected.keys(), key=str):
        if actual.get(path) != expected.get(path):
            raise ValueError(f"{path}: rebuilt {actual.get(path)}, saved {expected.get(path)}")


def run(root, command):
    env = dict(os.environ, PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1", PYTHONHASHSEED="0")
    proc = subprocess.run([sys.executable, "-B", *command], cwd=root, env=env,
                          capture_output=True, text=True, encoding="utf-8", timeout=300)
    if proc.returncode:
        raise ValueError((proc.stderr or proc.stdout).strip()[-1600:])


def check_diagnostics(actual):
    pairs = actual["length_sensitivity"]
    flags = actual["length_flags"]
    four_b_flags = [count for name, count in flags.items() if not name.startswith(("out-0p6b/", "out-1p7b/"))]
    check = {
        "length_counts": [min(four_b_flags), max(four_b_flags), flags["out-matched/full recent=0"],
                          flags["out-adaptive/cut6 recent=0"]],
        "length_pairs": [[pairs[arm]["fixed"], pairs[arm]["broken"]] for arm in ("cut6", "top5")],
        "repeated_session_contexts": actual["repeated_session_contexts"],
        "oom_audit_8b_16k": actual["oom_audit_8b_16k"],
        "padding_tokens": {arm: round(value) for arm, value in actual["padding_mean_estimated_tokens"].items()},
    }
    compare(check, {
        "length_counts": [5, 12, 7, 5],
        "length_pairs": [[58, 35], [51, 38]],
        "repeated_session_contexts": {"n": 12, "correct": 12},
        "oom_audit_8b_16k": {"n": 479, "oom": 479, "accepted": 204, "temporal_accepted": 109, "temporal_n": 132},
        "padding_tokens": {"top5 recent=0": 2345, "top5+near20 recent=0": 7818, "top5+rand20 recent=0": 7853},
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dist", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--src", type=Path, help="compare against the original workspace instead of bundled snapshots")
    parser.add_argument("--temp-dir", type=Path, help="existing parent for the disposable working copy")
    args = parser.parse_args()
    dist = args.dist.resolve()
    checks = list(jobs())
    ci_output = "budget_4k_16k.json"
    diagnostics = "manuscript_diagnostics.json"
    checks.append(("4k-16k paired bootstrap", ci_output, "budget_4k_16k.py"))
    checks.append(("Padding lengths, truncation and OOM audits", diagnostics, "manuscript_diagnostics.py"))
    if args.temp_dir and args.temp_dir.resolve().is_relative_to(dist):
        parser.error("--temp-dir must be outside the distribution")
    failed = False
    print(f"{'Check':<70} Result", flush=True)
    with tempfile.TemporaryDirectory(prefix="paper-verify-", dir=args.temp_dir) as directory:
        work = Path(directory) / "bundle"
        shutil.copytree(dist, work, ignore=shutil.ignore_patterns("reference", "__pycache__"))
        for label, output, *command in checks:
            try:
                generated = work / output
                generated.unlink(missing_ok=True)
                run(work, command)
                actual = read_json(generated)
                if output == ci_output:
                    # The manuscript is the only located reference for the rounded endpoints.
                    observed = [round(number, 1) for number in actual["all"]["ci95_pp"]]
                    if observed != [-4.4, 4.0]:
                        raise ValueError(f"CI rounded to {observed}, manuscript reports [-4.4, 4.0]")
                    if (actual["all"]["fixed"], actual["all"]["broken"]) != (52, 53):
                        raise ValueError("4k-16k discordant counts differ from the manuscript")
                    if actual["both_covered"]["n"] != 302 or (
                        actual["both_covered"]["fixed"], actual["both_covered"]["broken"]
                    ) != (18, 43):
                        raise ValueError("shared-coverage counts differ from the manuscript")
                    bge = actual["rerank_8k"]
                    compare(
                        {name: [value["fixed"], value["broken"]] for name, value in bge.items()},
                        {"vs_hybrid_4k": [63, 35], "vs_hybrid_8k": [39, 24],
                         "vs_hybrid_16k": [59, 30]},
                    )
                elif output == diagnostics:
                    check_diagnostics(actual)
                else:
                    reference = (args.src or dist / "reference") / output
                    compare(actual, read_json(reference))
                print(f"{label:<70} PASS", flush=True)
            except (OSError, ValueError, KeyError, TypeError, subprocess.TimeoutExpired) as error:
                print(f"{label:<70} FAIL  {error}", flush=True)
                failed = True
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
