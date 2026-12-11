"""Evidence-preserving LongMemEval-S session sampling, with no external dependencies."""

import random


SHORT_TARGET = 10_000
SESSION_FIELDS = ("haystack_session_ids", "haystack_dates", "haystack_sessions")


def shorten_haystack(question, max_tokens=SHORT_TARGET):
    """Return a shortened row and length diagnostics, leaving the input row intact."""
    session_ids, dates, sessions = (question[field] for field in SESSION_FIELDS)
    if not len(session_ids) == len(dates) == len(sessions):
        raise ValueError(f"Misaligned session fields for {question['question_id']}")
    if not all(session_ids):
        raise ValueError(f"Missing session ID for {question['question_id']}")

    labeled = set(question.get("answer_session_ids", ()))
    evidence = set()
    sizes = {}
    for sid, turns in zip(session_ids, sessions):
        sizes[sid] = sizes.get(sid, 0) + sum(len(turn["content"]) for turn in turns)
        if sid in labeled or any(turn.get("has_answer") for turn in turns):
            evidence.add(sid)
    evidence_chars = sum(sizes[sid] for sid in evidence)
    chars = evidence_chars
    retained = set(evidence)
    distractors = [sid for sid in sizes if sid not in evidence]
    random.Random(question["question_id"]).shuffle(distractors)
    max_chars = 4 * max_tokens
    for sid in distractors:
        if chars >= max_chars:
            break
        if chars + sizes[sid] <= max_chars:
            retained.add(sid)
            chars += sizes[sid]

    ordered = [i for i, sid in enumerate(session_ids) if sid in retained]
    short = {**question, **{field: [question[field][i] for i in ordered] for field in SESSION_FIELDS}}
    return short, {
        "long": (sum(sizes.values()) + 3) // 4,
        "short": (chars + 3) // 4,
        "evidence": (evidence_chars + 3) // 4,
        "evidence_sessions": sorted(evidence),
    }
