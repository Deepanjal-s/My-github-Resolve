import ast
import base64
import gzip
import json
import re
import sys

import nbformat

from build_kernel import REFERENCE, build

sys.path.insert(0, str(REFERENCE))
from analyze import contrast, holm
from locomo import adapt
from packing import pack, rank_arms


def fixture():
    return [{
        "sample_id": "synthetic",
        "conversation": {
            "speaker_a": "Ari", "speaker_b": "Bo",
            "session_1_date_time": "9:30 am on 2 May, 2024",
            "session_1": [
                {"speaker": "Ari", "dia_id": f"D1:{i}", "text": "Maple"}
                for i in range(1, 7)
            ],
            "session_2_date_time": "9:30 am on 10 May, 2024",
            "session_2": [
                {"speaker": "Bo", "dia_id": "D2:1", "text": "Rain"},
                {"speaker": "Ari", "dia_id": "D2:2", "text": "Cloud"},
            ],
        },
        "qa": [
            {"category": 2, "question": "When?", "answer": 2024, "evidence": ["D1:1", "D1:2"]},
            {"category": 5, "question": "Unknown?", "evidence": ["D1:1"]},
            {"category": 4, "question": "Bad label?", "answer": "Maple", "evidence": ["D9:1"]},
        ],
    }]


def test_adapter_and_padding(tmp_path):
    (c,), (row,) = adapt(fixture())
    assert row["question_date"] == "2024-05-10"
    assert row["answer"] == "2024"
    assert c.kind == "temporal-reasoning"
    ids = [m.id for m in c.messages]
    assert c.evidence_ids == frozenset(ids[:2])
    assert row["haystack_sessions"][1][0] == {"role": "assistant", "content": "Bo: Rain"}

    arms = rank_arms(c, ids, lambda pairs: [4, -5, -5, -5, -5, -5, -5, -5], re.compile("never"))
    assert arms["cut6"] == ids[:1]
    rows = {row["adapter"].split()[0]: row for row in pack(c, arms, tmp_path)}
    assert rows["cut6"]["recalled_all"] and not rows["cut6"]["recalled_all_turns"]
    assert set(rows["top5+near20"]["ids"]) - set(rows["top5"]["ids"]) == set(ids[6:])
    assert ids[5] not in rows["top5+near20"]["ids"]  # would be the cross-session partner
    assert rows["top5+rand20"]["ids"] == rows["top5"]["ids"]


def test_notebook_build(tmp_path):
    keywords = tmp_path / "keywords.json"
    keywords.write_text(json.dumps({"synthetic-q000": ["synthetic-s1:0"]}), encoding="utf-8")
    build(keywords, tmp_path, REFERENCE, pilot=True)
    notebook = nbformat.read(tmp_path / "locomo-fixed-packing-pilot.ipynb", as_version=4)
    nbformat.validate(notebook)
    for cell in notebook.cells[2:]:
        compile(cell.source, "<notebook>", "exec")
    blob_match = re.search(r"base64\.b64decode\(([^)]+)\)", notebook.cells[2].source)
    files = json.loads(gzip.decompress(base64.b64decode(ast.literal_eval(blob_match[1]))))
    for name, source in files.items():
        if name.endswith(".py"):
            compile(source, name, "exec")
    metadata = json.loads((tmp_path / "kernel-metadata.json").read_text(encoding="utf-8"))
    assert metadata["is_private"] and metadata["enable_gpu"]


def test_conversation_sign_flips():
    pairs = {str(i): {"a": True, "b": False} for i in range(10)}
    groups = {str(i): str(i // 5) for i in range(10)}
    result = contrast(pairs, groups, "a", "b")
    assert result["cluster_p"] == 0.5
    assert result["question_p_nominal"] == 2 / 1024
    assert holm([0.04, 0.01]) == [0.04, 0.02]

