"""Part B of the human judge audit (optional, 40 items): top5-vs-full discordant answers not already in part A, plus
agreement cases (both arms judged correct / both judged wrong), so the audit also checks ties. Seeded; key kept apart.

    python kaggle/precision-packing/judge_audit_part_b.py --data <lme json> --part-a-key <key json> --out-dir <dir>
"""
import argparse, csv, json, random
from pathlib import Path
import importlib.util

spec = importlib.util.spec_from_file_location("a", Path(__file__).with_name("judge_audit_sample.py"))
ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--data", type=Path, required=True)
ap.add_argument("--part-a-key", type=Path, required=True)
ap.add_argument("--out-dir", type=Path, required=True)
ap.add_argument("--seed", type=int, default=20261202)
a = ap.parse_args()
ROOT = Path(__file__).resolve().parents[1]


def answers(run_dir, adapter):
    d = ROOT / run_dir
    ans = {}
    for p in sorted(d.glob("answers_[0-9]*.jsonl")):
        for line in p.read_text(encoding="utf-8").splitlines():
            r = json.loads(line); ans[(r["qid"], tuple(sorted(r["ids"])))] = r
    out = {}
    for line in (d / "contexts.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if r["adapter"] == adapter:
            out[r["qid"]] = ans[(r["qid"], tuple(sorted(r["ids"])))]
    return out


top5 = answers("precision-packing/out-adaptive", "top5 recent=0")
full = answers("precision-packing/out-matched", "full recent=0")
used = {i["qid"] for i in json.loads(a.part_a_key.read_text(encoding="utf-8"))["items"]}
rng = random.Random(a.seed)
disc = sorted(q for q in top5 if bool(top5[q]["correct"]) != bool(full[q]["correct"]) and q not in used)
both_ok = sorted(q for q in top5 if top5[q]["correct"] and full[q]["correct"] and q not in used)
both_bad = sorted(q for q in top5 if not top5[q]["correct"] and not full[q]["correct"] and q not in used)
picks = [(q, "top5", top5[q], "discordant") for q in rng.sample(disc, 10)]
picks += [(q, "full", full[q], "discordant") for q in rng.sample([x for x in disc if x not in {p[0] for p in picks}], 10)]
picks += [(q, rng.choice(["top5", "full"]), None, "both_correct") for q in rng.sample(both_ok, 10)]
picks += [(q, rng.choice(["top5", "full"]), None, "both_wrong") for q in rng.sample(both_bad, 10)]
picks = [(q, arm, r if r is not None else (top5 if arm == "top5" else full)[q], s) for q, arm, r, s in picks]
rng.shuffle(picks)
meta = {x["question_id"]: x for x in json.loads(a.data.read_text(encoding="utf-8"))}
a.out_dir.mkdir(parents=True, exist_ok=True)
with open(a.out_dir / "grading_sheet_part_b.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["item", "question", "question_date", "gold_answer", "model_answer", "your_verdict (yes/no)", "note"])
    for i, (q, _, r, _) in enumerate(picks, 51):
        m = meta[q]; w.writerow([i, m["question"], m.get("question_date", ""), m["answer"], r["answer"], "", ""])
with open(a.out_dir / "key_part_b_DO_NOT_OPEN_BEFORE_GRADING.json", "w", encoding="utf-8") as f:
    json.dump({"seed": a.seed, "items": [{"item": i, "qid": q, "arm": arm, "stratum": s, "judge_correct": bool(r["correct"])}
                                        for i, (q, arm, r, s) in enumerate(picks, 51)]}, f, indent=1)
print(f"part B: 40 items (20 top5/full discordant, 10 both-correct, 10 both-wrong) -> {a.out_dir}")
