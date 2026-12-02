"""Rebuild the legacy packing summary, including its separately appended fill rows."""
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
PACKING = ROOT / "kaggle/precision-packing"
sys.path.insert(0, str(PACKING))
from paper_tables import jsonl, load_run, paired_qids, sign_p


def main():
    original = PACKING / "out"
    matched = PACKING / "out-matched"
    output = PACKING / "precision_packing_summary.json"
    subprocess.run([sys.executable, "-B", str(PACKING / "score_answers.py"), str(original)],
                   check=True)
    report = json.loads(output.read_text(encoding="utf-8"))
    fill = load_run(matched)["full recent=0", 8000]
    rows = list(jsonl(matched / "contexts.jsonl"))
    report["full recent=0|8000"] = {
        "n": len(fill),
        "acc": round(100 * sum(row["correct"] for row in fill.values()) / len(fill), 1),
        "recall_all": round(100 * sum(row["recalled_all"] for row in rows) / len(rows), 1),
    }
    for (adapter, _), arm in load_run(original).items():
        differences = [arm[q]["correct"] - fill[q]["correct"] for q in paired_qids(arm, fill)]
        fixed, broken = differences.count(1), differences.count(-1)
        report[f"paired_vs_full8k|{adapter}"] = {
            "fixed": fixed, "broken": broken, "p": sign_p(fixed, broken)
        }
    output.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
