"""Adapt pinned LoCoMo text QA to the benchmark and shared worker schemas."""
from collections import defaultdict
from datetime import datetime
import json
import re
import urllib.request

from memory_recall_bench.types import Conversation, Message, approx_tokens

REVISION = "3eb6f2c585f5e1699204e3c3bdf7adc5c28cb376"
DATA_URL = f"https://raw.githubusercontent.com/snap-research/locomo/{REVISION}/data/locomo10.json"


def load():
    with urllib.request.urlopen(DATA_URL, timeout=90) as response:
        raw = json.load(response)
    if len(raw) != 10 or sum(len(sample["qa"]) for sample in raw) != 1986:
        raise ValueError("Unexpected pinned LoCoMo release size")
    return adapt(raw)


def adapt(samples):
    conversations, worker_rows = [], []
    for sample in samples:
        sample_id = sample["sample_id"]
        chat = sample["conversation"]
        roles = {chat["speaker_a"]: "user", chat["speaker_b"]: "assistant"}
        numbers = sorted(int(key[8:]) for key in chat if re.fullmatch(r"session_\d+", key))
        sessions, dates, session_ids, messages, turn_ids = [], [], [], [], {}
        for number in numbers:
            sid = f"{sample_id}-s{number}"
            session_ids.append(sid)
            date = datetime.strptime(chat[f"session_{number}_date_time"], "%I:%M %p on %d %B, %Y")
            dates.append(date.isoformat(sep=" ", timespec="minutes"))
            turns = []
            for i, turn in enumerate(chat[f"session_{number}"]):
                mid = f"{sid}:{i}"
                speaker = turn["speaker"]
                content = f"{speaker}: {turn['text']}"
                if turn["dia_id"] in turn_ids:
                    raise ValueError(f"Duplicate dialogue ID in {sample_id}: {turn['dia_id']}")
                turn_ids[turn["dia_id"]] = mid
                messages.append(Message(mid, roles[speaker], content, approx_tokens(content)))
                turns.append({"role": roles[speaker], "content": content})
            sessions.append(turns)
        if not messages or dates != sorted(dates):
            raise ValueError(f"Invalid session chronology for {sample_id}")

        for i, qa in enumerate(sample["qa"]):
            category = qa["category"]
            labels = qa.get("evidence") or []
            answer = qa.get("answer")
            if category not in (1, 2, 3, 4) or not labels or answer is None or not str(answer).strip():
                continue
            # Keep only rows whose complete evidence annotation resolves to actual turns.
            if any(not isinstance(label, str) or label.strip() not in turn_ids for label in labels):
                continue
            qid = f"{sample_id}-q{i:03d}"
            evidence = frozenset(turn_ids[label.strip()] for label in labels)
            groups = defaultdict(set)
            for mid in sorted(evidence):
                groups[mid.rsplit(":", 1)[0]].add(mid)
            kind = "temporal-reasoning" if category == 2 else "locomo-factual"
            conversations.append(Conversation(
                qid, messages, qa["question"], str(answer), evidence, kind,
                {"sample_id": sample_id, "category": category},
                tuple(frozenset(group) for group in groups.values()),
            ))
            worker_rows.append({
                "question_id": qid, "question": qa["question"], "answer": str(answer),
                "question_type": kind, "question_date": dates[-1].split()[0],
                "haystack_session_ids": session_ids, "haystack_dates": dates,
                "haystack_sessions": sessions,
            })
    if len({c.id for c in conversations}) != len(conversations):
        raise ValueError("Duplicate question IDs")
    return conversations, worker_rows

