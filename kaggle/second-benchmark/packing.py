"""Score one fixed ranking per question and pack all five arms."""
import json
import math
from pathlib import Path
import random
from tempfile import TemporaryDirectory

from memory_recall_bench.external import RankedFromFile
from memory_recall_bench.types import Message

ARMS = ("full", "cut6", "top5", "top5+near20", "top5+rand20")
BUDGET = 8000


def session(mid):
    return mid.rsplit(":", 1)[0]


def rank_arms(c, ids, predict, assistant_ask):
    messages = {m.id: m for m in c.messages}
    if len(ids) > 200 or len(set(ids)) != len(ids) or set(ids) - messages.keys():
        raise ValueError(f"Invalid keyword ranking for {c.id}")
    if not ids:
        return {arm: [] for arm in ARMS}
    head = ids[:30]
    logits = predict([(c.question, messages[mid].content[:2000]) for mid in head])
    if len(logits) != len(head) or not all(math.isfinite(x) for x in logits):
        raise ValueError(f"Invalid reranker scores for {c.id}")
    bonus = 0.0 if assistant_ask.search(c.question) else 3.0
    scores = [float(score) + (bonus if messages[mid].role == "user" else 0.0)
              for mid, score in zip(head, logits)]
    order = sorted(range(len(head)), key=lambda j: (-scores[j], j))
    ranked = [head[j] for j in order] + ids[30:]
    cutoff = min(20, sum(score >= scores[order[0]] - 6 for score in scores))
    top5 = ranked[:5]
    evidence_sessions = {session(mid) for mid in c.evidence_ids}
    near = [mid for mid in ranked[5:] if session(mid) not in evidence_sessions][:20]
    excluded = set(head)
    pool = sorted(mid for mid in messages if mid not in excluded and session(mid) not in evidence_sessions)
    rand = random.Random(c.id).sample(pool, min(len(near), len(pool)))
    return dict(zip(ARMS, (ranked, ranked[:cutoff], top5, top5 + near, top5 + rand)))


def pack(c, arms, directory):
    path = directory / "ranks.json"
    rows = {}
    tokens = {message.id: message.tokens for message in c.messages}
    for arm, ranking in arms.items():
        path.write_text(json.dumps({c.id: ranking}), encoding="utf-8")
        adapter = RankedFromFile(path, [c], recent_share=0, pair=True)
        adapter.reset(BUDGET)
        previous = None
        for i, message in enumerate(c.messages):
            sid = session(message.id)
            if previous is not None and previous != sid:
                # RankedFromFile never ranks this marker. It prevents cross-session pairing.
                adapter.add(Message(f"boundary:{i}", "system", "", 1))
            adapter.add(message)
            previous = sid
        ids = list(adapter.context(c.question))
        kept = set(ids)
        rows[arm] = {
            "qid": c.id, "cluster": c.meta["sample_id"], "category": c.meta["category"],
            "kind": c.kind, "adapter": f"{arm} recent=0", "budget": BUDGET,
            "ids": ids, "estimated_tokens": sum(tokens[mid] for mid in ids),
            "recalled": bool(c.evidence_ids & kept),
            "recalled_all": all(group & kept for group in c.evidence_groups),
            "recalled_all_turns": c.evidence_ids <= kept,
        }
    base = set(rows["top5"]["ids"])
    for arm in ("top5+near20", "top5+rand20"):
        added = set(rows[arm]["ids"]) - base
        if not base <= set(rows[arm]["ids"]) or {session(mid) for mid in added} & {
            session(mid) for mid in c.evidence_ids
        }:
            raise ValueError(f"Padding invariant failed for {c.id}, {arm}")
    return list(rows.values())


def run(keyword_path, output, assistant_ask, *, pilot=False, shard=None):
    from sentence_transformers import CrossEncoder
    from locomo import load

    conversations, data = load()
    ranks = json.loads(keyword_path.read_text(encoding="utf-8"))
    if ranks.keys() != {c.id for c in conversations}:
        raise ValueError("Keyword rankings do not match the pinned cohort")
    print(f"Eligible questions: {len(conversations)}", flush=True)
    if pilot:
        first = {c.meta["sample_id"]: c.id for c in reversed(conversations)}
        selected = set(first.values())
        conversations = [c for c in conversations if c.id in selected]
        data = [row for row in data if row["question_id"] in selected]

    if shard is not None:
        selected = {c.id for i, c in enumerate(conversations) if i % 3 == shard - 1}
        conversations = [c for c in conversations if c.id in selected]
        data = [row for row in data if row["question_id"] in selected]
    print(f"Questions in this notebook: {len(conversations)}", flush=True)

    model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2", max_length=512, device="cuda")
    def predict(pairs):
        return model.predict(pairs, batch_size=128, show_progress_bar=False)

    (output / "lme.json").write_text(json.dumps(data), encoding="utf-8")
    with TemporaryDirectory(dir=output) as temp, (output / "contexts.jsonl").open("w", encoding="utf-8") as stream:
        for c in conversations:
            arms = rank_arms(c, ranks[c.id], predict, assistant_ask)
            for row in pack(c, arms, Path(temp)):
                stream.write(json.dumps(row) + "\n")



