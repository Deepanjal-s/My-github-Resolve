"""Regression checks for the identifier rules and notebook cleanup."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from build_artifact import clean_notebook, scan, scrubber


def test_case_paths_accounts_and_email():
    scrub, pattern = scrubber()
    source = (
        r"C:\Projects\My git Resolve/codex C:/Users/deepa/file "
        r"C:\\Users\\deepa\\file DEEPANJAL-S deepAnjal SHUKLA NIT%20Sikkim "
        r"name+tag@GMAIL.COM My-github-Resolve ThreadRecall "
        r"https://www.kaggle.com/code/deepanjalshukla95/lme-cap-run"
    )
    clean = scrub(source)
    assert not pattern.search(clean)
    assert "@gmail" not in clean.lower()
    assert "lme-cap-run" not in clean
    assert "anonymous-resource" in clean
    assert scrub(clean) == clean
    assert scrub("Qwen/Qwen3-4B and xiaowu0162/longmemeval-cleaned") == (
        "Qwen/Qwen3-4B and xiaowu0162/longmemeval-cleaned"
    )


def test_configured_slugs_and_encoded_forms():
    scrub, pattern = scrubber(["Local Notebook", "lme-private"])
    assert scrub("Local%20Notebook") == scrub("LOCAL NOTEBOOK")
    assert not pattern.search(scrub("/code/lme-private"))


def test_notebook_strips_saved_state():
    notebook = {
        "nbformat": 4, "nbformat_minor": 5, "metadata": {"owner": "private"},
        "cells": [
            {"cell_type": "code", "id": "a", "metadata": {"x": 2}, "source": ["a = 1"],
             "execution_count": 2, "outputs": [{"text": "private"}]},
            {"cell_type": "markdown", "id": "b", "metadata": {}, "source": ["notes"],
             "attachments": {"old": "private"}},
        ],
    }
    result = json.loads(clean_notebook(json.dumps(notebook)))
    assert result["metadata"] == {}
    assert result["cells"][0] == {
        "cell_type": "code", "id": "a", "metadata": {}, "source": ["a = 1"],
        "execution_count": None, "outputs": [],
    }
    assert "attachments" not in result["cells"][1]


def test_audit_reports_text_and_binary(tmp_path, capsys):
    _, pattern = scrubber()
    (tmp_path / "summary.txt").write_text("ok\nSHUKLA\n", encoding="utf-8")
    (tmp_path / "binary").write_bytes(b"\xff\0")
    (tmp_path / "Deepanjal").mkdir()
    assert scan(tmp_path, pattern) == [
        "Deepanjal (path): Deepanjal", "summary.txt:2: SHUKLA"
    ]
    assert "Binary skipped: binary" in capsys.readouterr().out

