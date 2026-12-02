"""Rebuild manuscript diagnostics that have no standalone saved summary."""
from collections import Counter
import json
from pathlib import Path
from statistics import mean
import sys

ROOT = Path(__file__).resolve().parent
KAGGLE = ROOT / "kaggle"
PACKING = KAGGLE / "precision-packing"
sys.path.insert(0, str(PACKING))
sys.path.insert(0, str(ROOT / "projects/memory-recall-bench/src"))
from memory_recall_bench.types import approx_tokens
from paper_tables import jsonl, paired_qids, prompt_ids, sign_p


def joined_rows(directory):
    answers = {(row["qid"], prompt_ids(row)): row
               for path in sorted(directory.glob("answers_[0-9]*.jsonl"))
               for row in jsonl(path)}
    for context in jsonl(directory / "contexts.jsonl"):
        yield context, answers[context["qid"], prompt_ids(context)]


def contrast(arm, base):
    differences = [arm[q] - base[q] for q in paired_qids(arm, base)]
    fixed, broken = differences.count(1), differences.count(-1)
    return {"fixed": fixed, "broken": broken, "p": sign_p(fixed, broken)}


def main():
    dataset = KAGGLE / "longmemeval-full/data/longmemeval_s_cleaned.json"
    questions = json.loads(dataset.read_text(encoding="utf-8"))
    duplicates = {}
    lengths = {}
    for q in questions:
        qid = q["question_id"]
        duplicates[qid] = {sid for sid, count in Counter(q["haystack_session_ids"]).items() if count > 1}
        for s, (sid, turns) in enumerate(zip(q["haystack_session_ids"], q["haystack_sessions"])):
            for t, turn in enumerate(turns):
                lengths[f"{sid or f's{s}'}:{t}"] = approx_tokens(turn["content"])

    repeated, flags, correctness, estimates = [], {}, {}, {}
    runs = [*(PACKING / f"out{suffix}" for suffix in ("", "-matched", "-adaptive", "-distractor")),
            KAGGLE / "reader-size/out-0p6b", KAGGLE / "reader-size/out-1p7b"]
    for directory in runs:
        for context, answer in joined_rows(directory):
            qid, arm = context["qid"], context["adapter"]
            name = f"{directory.name}/{arm}"
            text = answer["answer"].strip()
            flagged = not answer["correct"] and len(text) >= 300 and not text.endswith((".", "!", "?", ")", "]", "*"))
            flags.setdefault(name, {})[qid] = flagged
            correctness.setdefault(name, {})[qid] = answer["correct"]
            if any(mid.rsplit(":", 1)[0] in duplicates[qid] for mid in context["ids"]):
                repeated.append(answer["correct"])
            if directory.name == "out-distractor":
                estimates.setdefault(arm, []).append(sum(lengths[mid] for mid in context["ids"]))
    full = {qid: correct or flags["out-matched/full recent=0"][qid]
            for qid, correct in correctness["out-matched/full recent=0"].items()}

    oom = Counter()
    for context, answer in joined_rows(KAGGLE / "stronger-reader/out"):
        if context["budget"] == 16000:
            oom["n"] += 1
            if answer["answer"].strip() == "[OOM]":
                oom["oom"] += 1
                if answer["correct"]:
                    oom["accepted"] += 1
                    if context["kind"] == "temporal-reasoning":
                        oom["temporal_accepted"] += 1
            if context["kind"] == "temporal-reasoning":
                oom["temporal_n"] += 1

    report = {
        "padding_mean_estimated_tokens": {arm: mean(values) for arm, values in estimates.items()},
        "length_flags": {arm: sum(values.values()) for arm, values in flags.items()},
        "length_sensitivity": {arm: contrast(correctness[f"out-adaptive/{arm} recent=0"], full)
                               for arm in ("cut6", "top5")},
        "repeated_session_contexts": {"n": len(repeated), "correct": sum(repeated)},
        "oom_audit_8b_16k": dict(oom),
    }
    (ROOT / "manuscript_diagnostics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
