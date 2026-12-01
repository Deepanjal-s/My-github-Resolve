import json
import random

import pytest

from analyze import ARMS, SESSION_ARMS, analyze, holm, load_run, sign_test, subsample


def write_rows(path, records):
    path.write_text("".join(json.dumps(row) + "\n" for row in records), encoding="utf-8")


def write_run(directory, flags):
    directory.mkdir()
    contexts, answers = [], []
    for arm, correctness in flags.items():
        for index, correct in enumerate(correctness):
            qid = f"q{index}"
            ids = [f"{arm}:2", f"{arm}:1"]
            contexts.append({"qid": qid, "ids": ids, "adapter": f"{arm} recent=0",
                             "budget": 8000, "recalled_all": True})
            answers.append({"qid": qid, "ids": list(reversed(ids)), "correct": correct,
                            "verdict": "yes" if correct else "no", "stop_reason": "eos"})
    write_rows(directory / "contexts.jsonl", contexts)
    write_rows(directory / "answers_0.jsonl", answers[::2])
    write_rows(directory / "answers_1.jsonl", answers[1::2])
    (directory / "worker_count.txt").write_text("2", encoding="utf-8")
    return contexts, answers


def test_join_sorted_ids_and_deduplicated_prompts(tmp_path):
    directory = tmp_path / "run"
    contexts, answers = write_run(directory, {"top5": [1, 0], "full": [0, 1]})
    contexts[2]["ids"] = list(reversed(contexts[0]["ids"]))
    write_rows(directory / "contexts.jsonl", contexts)
    write_rows(directory / "answers_0.jsonl", [answers[0]])
    write_rows(directory / "answers_1.jsonl", [answers[1], answers[3]])
    write_rows(directory / "answers_raw_0.jsonl", [{"not": "a verdict"}])
    joined = load_run(directory, ("top5", "full"), expected_n=2)
    assert joined["full"]["q0"][1]["correct"] == 1
    assert joined["top5"]["q1"][1]["correct"] == 0
    with pytest.raises(ValueError, match="expected 479"):
        load_run(directory, ("top5", "full"))

    write_rows(directory / "answers_1.jsonl", [answers[1]])
    with pytest.raises(ValueError, match="missing judged answer for full, qid q1"):
        load_run(directory, ("top5", "full"), expected_n=2)


def test_exact_sign_test_and_holm():
    assert sign_test([2, 1, 1, 1, 1, -1, 0, 0]) == {
        "positive": 5, "negative": 1, "ties": 2, "mean_difference_pp": 62.5, "p": 0.21875,
    }
    assert sign_test([0, 0])["p"] == 1
    assert holm([0.03, 0.01, 0.04, 0.5]) == pytest.approx([0.09, 0.04, 0.09, 0.5])
    assert holm([0.9, 0.8]) == [1, 1]


def test_interaction_directions_and_secondary_family(tmp_path):
    anchor = tmp_path / "4b"
    larger = tmp_path / "14b"
    sessions = tmp_path / "sessions"
    write_run(anchor, dict.fromkeys(ARMS, [1, 0, 0]) | {"full": [0, 1, 0]})
    _, answers = write_run(larger, dict.fromkeys(ARMS, [0, 0, 0]) | {"full": [1, 0, 0]})
    answers[-3]["stop_reason"] = "cap"
    answers[-2].update(stop_reason="oom", verdict="")
    write_rows(larger / "answers_0.jsonl", answers[::2])
    write_rows(larger / "answers_1.jsonl", answers[1::2])
    write_run(sessions, {"sessions-top3": [0, 1, 0], "sessions-full": [1, 0, 1]})
    runs = {
        "4b": load_run(anchor, ARMS, expected_n=3),
        "larger": load_run(larger, ARMS, expected_n=3),
        "4b-sessions": load_run(sessions, SESSION_ARMS, expected_n=3),
    }
    report = analyze(runs, sample_size=2, draws=20)
    assert list(report)[:2] == ["audit", "accuracy"]
    assert report["audit"]["larger"]["full"] == {
        "answer_cap_rate": 1 / 3, "missing_stop_reason_count": 0,
        "oom_count": 1, "invalid_verdict_count": 1,
    }
    assert report["h1"]["mean_difference_pp"] == pytest.approx(100 / 3)
    assert report["h1"]["positive"] == 1
    assert report["h1"]["negative"] == 1
    assert report["h1"]["ties"] == 1
    assert report["secondary"]["family_size"] == 9
    h2 = report["secondary"]["tests"]["h2"]
    assert h2["mean_difference_pp"] == pytest.approx(100 / 3)
    assert (h2["positive"], h2["negative"], h2["ties"]) == (2, 1, 0)
    assert report["session_diagnostics"]["identical_prompt_fraction"] == 0

    runs.pop("4b-sessions")
    assert analyze(runs, sample_size=2, draws=20)["secondary"]["family_size"] == 8
    runs.pop("larger")
    report = analyze(runs, sample_size=2, draws=20)
    assert "h1" not in report
    assert report["secondary"]["family_size"] == 4
    assert len(report["h3"]["comparisons"]) == 3

    questions = runs["4b"]["top5"]
    questions["other"] = questions.pop("q0")
    with pytest.raises(ValueError, match="cohort differs"):
        analyze(runs, sample_size=2, draws=20)


def test_subsampling_is_deterministic_and_strict_about_sign():
    qids = ["q3", "q0", "q2", "q1"]
    differences = dict(zip(qids, [1, 1, -1, 0]))
    contrasts = {"first": differences, "second": differences, "zero": differences | {"q0": 0}}
    report = subsample(qids, contrasts, sample_size=2, draws=100)
    assert report == subsample(list(reversed(qids)), contrasts, sample_size=2, draws=100)
    assert report["first"] == report["second"]
    rng = random.Random(52)
    totals = [sum(differences[qid] for qid in rng.sample(sorted(qids), 2)) for _ in range(100)]
    assert report["first"] == {
        "full_cohort_difference_pp": 25,
        "full_cohort_ties": 1,
        "percentiles_pp": {"2.5": -50, "50": 50, "97.5": 100},
        "opposite_sign_fraction": totals.count(-1) / 100,
        "tied_draws": totals.count(0),
    }
    assert report["zero"]["opposite_sign_fraction"] == 0
