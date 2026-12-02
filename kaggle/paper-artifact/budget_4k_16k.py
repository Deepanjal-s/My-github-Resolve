"""Rebuild paired 4k/16k hybrid estimates from the saved judged outputs."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "kaggle/precision-packing"))
from paper_tables import compare, jsonl, load_run, paired_qids

run = ROOT / "kaggle/answer-accuracy/out"
arms = load_run(run)
small = arms["recent+hybrid", 4000]
large = arms["recent+hybrid", 16000]
covered = {4000: set(), 16000: set()}
for row in jsonl(run / "contexts.jsonl"):
    if row["adapter"] == "recent+hybrid" and row["budget"] in covered and row["recalled_all"]:
        covered[row["budget"]].add(row["qid"])
both = covered[4000] & covered[16000]
qids = paired_qids(large, small)
rerank = load_run(ROOT / "kaggle/reranker/out")
reranked = next(arm for (name, budget), arm in rerank.items()
                if name != "recent+hybrid" and budget == 8000)
report = {
    "all": compare(large, small),
    "rerank_8k": {
        "vs_hybrid_4k": compare(reranked, small),
        "vs_hybrid_8k": compare(reranked, rerank["recent+hybrid", 8000]),
        "vs_hybrid_16k": compare(reranked, large),
    },
    "both_covered": compare({q: large[q] for q in qids if q in both},
                            {q: small[q] for q in qids if q in both}),
}
(ROOT / "budget_4k_16k.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
