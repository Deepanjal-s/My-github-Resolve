"""Notebook worker for leanmem retrieval evaluation."""

import json
from array import array
from datetime import datetime
from functools import lru_cache
from hashlib import sha256
from statistics import mean
from time import perf_counter

from threadrecall import CrossEncoderReranker, Memory, NoopReranker
from memory_recall_bench.datasets import load_longmemeval

BUDGET = 8000
RERANKED = (("fixed_k5", 5, None), ("fixed_k10", 10, None), ("margin6", 20, 6.0))
BM25 = (("bm25_k5", 5, None),)
HYBRID = (("hybrid_k5", 5, None), ("hybrid_k10", 10, None), ("hybrid_margin6", 20, 6.0))


class CachedEmbedder:
    """Cache content across histories and keep query embeddings in a separate key space."""

    def __init__(self, embedder, batch_size=32):
        self.embedder = embedder
        self.model_name = embedder.model_name
        self.batch_size = batch_size
        self.vectors = {}
        self.embedding_seconds = 0.0

    def embed(self, texts, *, query=False):
        keys = [(query, sha256(text.encode("utf-8")).digest()) for text in texts]
        missing = {key: text for key, text in zip(keys, texts) if key not in self.vectors}
        # Group similar lengths to reduce padding in the ONNX batches.
        pending = sorted(missing, key=lambda key: len(missing[key]))
        started = perf_counter()
        for start in range(0, len(pending), self.batch_size):
            batch = pending[start:start + self.batch_size]
            vectors = self.embedder.embed([missing[key] for key in batch], query=query)
            for key, vector in zip(batch, vectors, strict=True):
                self.vectors[key] = array("f", vector)
        self.embedding_seconds += perf_counter() - started
        return [self.vectors[key] for key in keys]


class QuestionReranker:
    """Reuse candidate scores across the selection arms for one question."""

    def __init__(self, reranker):
        self.logit_scale = reranker.logit_scale
        self._score = lru_cache(maxsize=1)(reranker.score)

    def score(self, query, documents, keyword_scores):
        return self._score(query, tuple(documents), tuple(keyword_scores))


def session_dates(data, question_ids):
    dates = {}
    for question in json.loads(data.read_text(encoding="utf-8")):
        if question["question_id"] not in question_ids:
            continue
        by_session = {}
        for index, (sid, value) in enumerate(zip(
            question["haystack_session_ids"], question["haystack_dates"], strict=True
        )):
            session = sid or f"s{index}"
            if session not in by_session:
                # Discard the weekday label and preserve the time of day.
                day, _, time = value.split()
                by_session[session] = datetime.strptime(f"{day} {time}", "%Y/%m/%d %H:%M").isoformat()
        dates[question["question_id"]] = by_session
    return dates


def context_row(conversation, memory, original, arm):
    name, k, margin = arm
    kept = set()
    tokens = 0
    for exchange in memory.exchanges(conversation.question, k=k, margin=margin):
        new = {message.id for message in exchange} - kept
        cost = sum(original[mid].tokens for mid in new)
        if tokens + cost <= BUDGET:
            kept.update(new)
            tokens += cost
    ids = [original[mid].id for mid in sorted(kept)]
    selected = set(ids)
    return {
        "qid": conversation.id,
        "kind": conversation.kind,
        "adapter": name,
        "budget": BUDGET,
        "ids": ids,
        "recalled": bool(conversation.evidence_ids & selected),
        "recalled_all": all(group & selected for group in conversation.evidence_groups),
        "tokens": tokens,
    }


def arm_rows(conversation, dates, reranker, arms, embedder=None):
    # Disable leanmem's implicit margin so the fixed-k arms are genuinely fixed-k.
    options = {"embedder": embedder} if embedder is not None else {}
    memory = Memory(reranker=QuestionReranker(reranker), default_margin=None, **options)
    try:
        original = {}
        seen = set()
        for message in conversation.messages:
            if message.id in seen:
                continue
            session, _, _ = message.id.rpartition(":")
            mid = memory.remember(session, message.role, message.content, created_at=dates[session])
            original[mid] = message
            seen.add(message.id)
        return [context_row(conversation, memory, original, arm) for arm in arms]
    finally:
        memory.close()


def print_summary(rows_by_arm):
    baseline = rows_by_arm["fixed_k5"]
    width = max(12, max(map(len, rows_by_arm)))
    print(f"{'Arm':{width}} Any recall  All recall  Mean msgs  Mean tokens  Any fixed/broken  All fixed/broken")
    for name, by_question in rows_by_arm.items():
        rows = by_question.values()
        changes = []
        for metric in ("recalled", "recalled_all"):
            fixed = sum(row[metric] and not baseline[qid][metric] for qid, row in by_question.items())
            broken = sum(baseline[qid][metric] and not row[metric] for qid, row in by_question.items())
            changes.append(f"{fixed}/{broken}")
        print(
            f"{name:{width}} {mean(row['recalled'] for row in rows):10.1%} "
            f"{mean(row['recalled_all'] for row in rows):11.1%} "
            f"{mean(len(row['ids']) for row in rows):10.1f} {mean(row['tokens'] for row in rows):12.1f} "
            f"{changes[0]:>17} {changes[1]:>17}"
        )


def evaluate(data, output, reranker, *, expected, limit=None, embedder=None):
    started = perf_counter()
    conversations = load_longmemeval(data, limit=limit)
    qids = {conversation.id for conversation in conversations}
    if len(conversations) != expected or len(qids) != expected:
        raise ValueError(f"Expected {expected} unique evidence questions, got {len(qids)} unique "
                         f"IDs across {len(conversations)} rows")
    dates = session_dates(data, qids)
    cached = CachedEmbedder(embedder) if embedder is not None else None
    arms = RERANKED[:1] + HYBRID if cached is not None else RERANKED + BM25
    rows_by_arm = {name: {} for name, _, _ in arms}
    noop = NoopReranker()
    with output.open("w", encoding="utf-8") as handle:
        for index, conversation in enumerate(conversations, start=1):
            timestamp_map = dates[conversation.id]
            if cached is not None:
                rows = arm_rows(conversation, timestamp_map, reranker, RERANKED[:1])
                rows.extend(arm_rows(conversation, timestamp_map, reranker, HYBRID, cached))
            else:
                rows = arm_rows(conversation, timestamp_map, reranker, RERANKED)
                rows.extend(arm_rows(conversation, timestamp_map, noop, BM25))
            for row in rows:
                rows_by_arm[row["adapter"]][conversation.id] = row
                handle.write(json.dumps(row) + "\n")
            if index % 25 == 0 or index == expected:
                print(f"Processed {index}/{expected} evidence questions", flush=True)
            if cached is not None and (index == 5 or index % 25 == 0 or index == expected):
                elapsed = perf_counter() - started
                print(f"Hybrid cache: {len(cached.vectors):,} vectors, "
                      f"{cached.embedding_seconds:.1f}s embedding, "
                      f"{elapsed * expected / index / 3600:.2f}h projected total "
                      "at the observed average rate", flush=True)
    print_summary(rows_by_arm)
