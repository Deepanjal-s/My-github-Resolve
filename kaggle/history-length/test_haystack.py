"""Pure-Python tests of the short-haystack intervention."""

from copy import deepcopy
import random
import unittest

from haystack import SHORT_TARGET, shorten_haystack


def question(sessions, qid="c82-example", labeled=()):
    """Build a row from (session ID, character count, marked evidence) triples."""
    return {
        "question_id": qid,
        "question": "What is the answer?",
        "answer_session_ids": list(labeled),
        "haystack_session_ids": [sid for sid, _, _ in sessions],
        "haystack_dates": [f"2020/01/{i:02} (Wed) 00:00" for i in range(1, len(sessions) + 1)],
        "haystack_sessions": [
            [
                {"role": "user", "content": "x" * (chars - 1), "has_answer": marked},
                {"role": "assistant", "content": "y"},
            ]
            for _, chars, marked in sessions
        ],
    }


class ShortenHaystackTest(unittest.TestCase):
    def test_keeps_both_annotation_types_and_caps_total_chars(self):
        row = question(
            [("before", 20_000, False), ("label", 12_001, False), ("mark", 8_000, True),
             ("large", 40_000, False), ("fits", 19_999, False)],
            labeled=["label"],
        )
        short, tokens = shorten_haystack(row)
        self.assertEqual(short["haystack_session_ids"], ["label", "mark", "fits"])
        self.assertEqual(tokens["evidence"], 5_001)
        self.assertEqual(tokens["short"], SHORT_TARGET)
        self.assertEqual(tokens["evidence_sessions"], ["label", "mark"])

    def test_uses_the_question_seed_and_restores_original_order(self):
        row = question([("evidence", 4, True)] + [(str(i), 4, False) for i in range(12)])
        original = deepcopy(row)
        candidates = row["haystack_session_ids"][1:]
        random.Random(row["question_id"]).shuffle(candidates)
        kept = {"evidence", *candidates[:3]}
        indices = [i for i, sid in enumerate(row["haystack_session_ids"]) if sid in kept]
        first = shorten_haystack(row, max_tokens=4)
        self.assertEqual(first, shorten_haystack(row, max_tokens=4))
        self.assertEqual(original, row)
        for field in ("haystack_session_ids", "haystack_dates", "haystack_sessions"):
            self.assertEqual(first[0][field], [row[field][i] for i in indices])

    def test_evidence_overflow_keeps_whole_evidence_and_zero_distractors(self):
        row = question([("first", 2_001, True), ("distractor", 4, False),
                        ("second", 38_000, False)], labeled=["second"])
        short, tokens = shorten_haystack(row)
        self.assertEqual(short["haystack_session_ids"], ["first", "second"])
        self.assertEqual(tokens["short"], SHORT_TARGET + 1)
        self.assertEqual(tokens["short"], tokens["evidence"])

    def test_repeated_session_ids_are_sampled_together(self):
        row = question([("duplicate", 8, False), ("evidence", 8, True),
                        ("duplicate", 8, False), ("small", 4, False)])
        short, tokens = shorten_haystack(row, max_tokens=4)
        self.assertEqual(short["haystack_session_ids"], ["evidence", "small"])
        self.assertEqual(tokens["short"], 3)

        short, tokens = shorten_haystack(row, max_tokens=7)
        self.assertEqual(short["haystack_session_ids"], row["haystack_session_ids"])
        self.assertEqual(tokens["short"], 7)

    def test_exhausted_history_can_be_below_target(self):
        row = question([("evidence", 3, True), ("distractor", 2, False)])
        short, tokens = shorten_haystack(row)
        self.assertEqual(short, row)
        self.assertEqual(tokens["short"], 2)

    def test_misaligned_fields_raise(self):
        row = question([("evidence", 4, True)])
        row["haystack_dates"] = []
        with self.assertRaisesRegex(ValueError, "Misaligned session fields"):
            shorten_haystack(row)


if __name__ == "__main__":
    unittest.main()
