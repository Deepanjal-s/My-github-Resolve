"""Prepare the paired arm contexts using the same packer as precision-packing."""

from dataclasses import replace
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

from haystack import shorten_haystack


LENGTHS = ("short", "long")
PACKING = ("fill", "cut6")
ARMS = tuple(f"{length} {arm} recent=0" for length in LENGTHS for arm in PACKING)
BUDGET = 8000
N_QUESTIONS = 479


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def load_histories(path, cohort):
    from memory_recall_bench.datasets import load_longmemeval

    selected = {}
    lengths = {}
    for row in read_json(path):
        qid = row["question_id"]
        if qid in cohort:
            if qid in selected:
                raise ValueError(f"Duplicate dataset question {qid}")
            short, lengths[qid] = shorten_haystack(row)
            selected[qid] = set(short["haystack_session_ids"])

    long = load_longmemeval(path)
    if len(long) != N_QUESTIONS or {c.id for c in long} != cohort or selected.keys() != cohort:
        raise ValueError("Dataset questions do not match the original 479-question cohort")
    short = []
    for c in long:
        messages = [m for m in c.messages if m.id.rsplit(":", 1)[0] in selected[c.id]]
        if not c.evidence_ids <= {m.id for m in messages}:
            raise ValueError(f"Shortening removed evidence for {c.id}")
        short.append(replace(c, messages=messages))
    return {"long": long, "short": short}, lengths


def rank(c, keywords, predict, assistant_ask):
    messages = {m.id: m for m in c.messages}
    if (not isinstance(keywords, list) or len(keywords) > 200
            or len(set(keywords)) != len(keywords) or set(keywords) - messages.keys()):
        raise ValueError(f"Invalid keyword ranking for {c.id}")
    if not keywords:
        return {"fill": [], "cut6": []}

    head = keywords[:30]
    logits = predict([(c.question, messages[mid].content[:2000]) for mid in head])
    if len(logits) != len(head) or not all(math.isfinite(score) for score in logits):
        raise ValueError(f"Invalid reranker scores for {c.id}")
    prior = 0.0 if assistant_ask.search(c.question) else 3.0
    adjusted = [float(score) + (prior if messages[mid].role == "user" else 0.0)
                for mid, score in zip(head, logits)]
    order = sorted(range(len(head)), key=lambda i: (-adjusted[i], i))
    cutoff = min(20, sum(score >= adjusted[order[0]] - 6.0 for score in adjusted))
    fill = [head[i] for i in order] + keywords[30:]
    return {"fill": fill, "cut6": fill[:cutoff]}


def pack(conversation, ranking, rank_path):
    from memory_recall_bench.external import RankedFromFile

    rank_path.write_text(json.dumps({conversation.id: ranking}), encoding="utf-8")
    adapter = RankedFromFile(rank_path, [conversation], recent_share=0.0, pair=True)
    adapter.reset(BUDGET)
    for message in conversation.messages:
        adapter.add(message)
    return list(adapter.context(conversation.question))


def run(work, assistant_ask):
    from sentence_transformers import CrossEncoder

    cohort = set(read_json(work / "cohort.json"))
    histories, lengths = load_histories(work / "lme.json", cohort)
    model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2", max_length=512, device="cuda")

    def predict(pairs):
        return model.predict(pairs, batch_size=128, show_progress_bar=False)

    with TemporaryDirectory(dir=work) as temp, (work / "contexts.jsonl").open("w", encoding="utf-8") as output:
        rank_path = Path(temp) / "rank.json"
        for length in LENGTHS:
            keywords = read_json(work / f"{length}-keywords.json")
            if keywords.keys() != cohort:
                raise ValueError(f"Expected the complete cohort in the {length} keyword rankings")
            for c in histories[length]:
                tokens = {m.id: m.tokens for m in c.messages}
                evidence_sessions = set(lengths[c.id]["evidence_sessions"])
                ranks = rank(c, keywords[c.id], predict, assistant_ask)
                for arm, ranking in ranks.items():
                    ids = pack(c, ranking, rank_path)
                    kept = set(ids)
                    estimated_tokens = sum(tokens[mid] for mid in ids)
                    if len(ids) != len(kept) or estimated_tokens > BUDGET:
                        raise ValueError(f"Packing invariant failed for {c.id}, {length} {arm}")
                    row = {
                        "qid": c.id, "kind": c.kind, "adapter": f"{length} {arm} recent=0",
                        "budget": BUDGET, "ids": ids, "estimated_tokens": estimated_tokens,
                        "haystack_tokens": lengths[c.id][length], "evidence_tokens": lengths[c.id]["evidence"],
                        "evidence_sessions_total": len(evidence_sessions),
                        "evidence_sessions_covered": len(evidence_sessions & {mid.rsplit(":", 1)[0] for mid in kept}),
                        "recalled": bool(c.evidence_ids & kept),
                        "recalled_all": all(group & kept for group in c.evidence_groups),
                    }
                    output.write(json.dumps(row) + "\n")
            print(f"Packed {len(histories[length])} question pairs for {length} histories", flush=True)
