from pathlib import Path

import pytest

from hikari.bench.humaneval import build_solution, extract_code
from hikari.memory import BM25, Chunk, HikariMemory, words
from hikari.sandbox import ToolError, Workspace


def test_bm25_finds_needle():
    texts = [
        "the quick brown fox jumps over the lazy dog",
        "completely unrelated text about ships and the sea",
        "the vault code is ORION-9-DELTA-42 stored in this paragraph",
    ]
    chunks = []
    for i, t in enumerate(texts):
        ws = words(t)
        tf = {}
        for w in ws:
            tf[w] = tf.get(w, 0) + 1
        chunks.append(Chunk(i, t, len(ws), tf, len(ws)))
    top = BM25(chunks).top("what is the vault code", 1)
    assert top == [2]


def test_workspace_escape():
    ws = Workspace(Path("results/tmp/unit_ws"))
    with pytest.raises(ToolError):
        ws.resolve("../../secret.txt")


def test_command_chaining_blocked():
    ws = Workspace(Path("results/tmp/unit_ws"))
    with pytest.raises(ToolError):
        ws.run_command("python -c \"print(1)\" && echo hacked")


def test_edit_requires_unique():
    ws = Workspace(Path("results/tmp/unit_ws"))
    p = ws.root / "a.txt"
    p.write_text("x x", encoding="utf-8")
    with pytest.raises(ToolError):
        ws.edit_file("a.txt", "x", "y")


def test_extract_code_fence():
    text = "```python\ndef f():\n    return 1\n```"
    assert "def f()" in extract_code(text)


def test_build_solution_concatenates_continuation():
    problem = {"prompt": "def f():\n    \"\"\"doc\"\"\"\n", "test": "", "entry_point": "f"}
    out = build_solution(problem, "    return 1\n")
    assert "def f():" in out
    assert "return 1" in out


def test_build_solution_standalone():
    problem = {"prompt": "def f():\n", "test": "", "entry_point": "f"}
    out = build_solution(problem, "def f():\n    return 2\n")
    assert out.count("def f()") == 1
