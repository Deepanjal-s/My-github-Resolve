"""Draw a blinded sample for a human audit of the automated judge (seeded; IDs saved).

Samples 50 answers from the discordant questions of cut6 vs full 8k (where the judge decides the headline result),
25 from each arm, shuffles them, hides arm and judge verdict in the grading sheet, and keeps the key separately.

    python kaggle/precision-packing/judge_audit_sample.py --data <longmemeval_s_cleaned.json> --out-dir <dir>
"""
import argparse, csv, json, random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def answers(run_dir, adapter):
    d = ROOT / run_dir
    ans = {}
    for p in sorted(d.glob("answers_[0-9]*.jsonl")):
        for line in p.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            ans[(r["qid"], tuple(sorted(r["ids"])))] = r
    out = {}
    for line in (d / "contexts.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if r["adapter"] == adapter:
            out[r["qid"]] = ans[(r["qid"], tuple(sorted(r["ids"])))]
    return out


ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--data", type=Path, required=True)
ap.add_argument("--out-dir", type=Path, required=True)
ap.add_argument("--n", type=int, default=50)
ap.add_argument("--seed", type=int, default=20261201)
a = ap.parse_args()
cut6 = answers("precision-packing/out-adaptive", "cut6 recent=0")
full = answers("precision-packing/out-matched", "full recent=0")
disc = sorted(q for q in cut6 if bool(cut6[q]["correct"]) != bool(full[q]["correct"]))
rng = random.Random(a.seed)
half = a.n // 2
picks = [(q, "cut6", cut6[q]) for q in rng.sample(disc, half)] + [(q, "full", full[q]) for q in rng.sample(disc, a.n - half)]
rng.shuffle(picks)
meta = {x["question_id"]: x for x in json.loads(a.data.read_text(encoding="utf-8"))}
a.out_dir.mkdir(parents=True, exist_ok=True)
with open(a.out_dir / "grading_sheet.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["item", "question", "question_date", "gold_answer", "model_answer", "your_verdict (yes/no)", "note"])
    for i, (q, _, r) in enumerate(picks, 1):
        m = meta[q]
        w.writerow([i, m["question"], m.get("question_date", ""), m["answer"], r["answer"], "", ""])
with open(a.out_dir / "key_DO_NOT_OPEN_BEFORE_GRADING.json", "w", encoding="utf-8") as f:
    json.dump({"seed": a.seed, "n_discordant": len(disc),
               "items": [{"item": i, "qid": q, "arm": arm, "judge_correct": bool(r["correct"])}
                         for i, (q, arm, r) in enumerate(picks, 1)]}, f, indent=1)
print(f"{len(disc)} discordant questions; wrote {a.n} items to {a.out_dir}")
