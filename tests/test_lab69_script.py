"""Lab 69's measurement script (scripts/lab69.py) and freshness set
(evals/datasets/lab69-fresh.yaml): the edits apply once and restore cleanly, every edit still
finds its text in this checkout, and the report reads a run the way the lab page asks."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

from slop_academy.evals.datasets import GoldenSet, load_dataset

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("lab69", ROOT / "scripts" / "lab69.py")
lab69 = importlib.util.module_from_spec(_spec)
sys.modules["lab69"] = lab69  # dataclasses look the module up
_spec.loader.exec_module(lab69)


# -- the freshness set -----------------------------------------------------------------------------


def test_the_freshness_set_loads_and_every_case_carries_its_edit():
    ds = load_dataset("lab69-fresh")
    assert isinstance(ds, GoldenSet) and 6 <= len(ds.cases) <= 10
    raw = {c["id"]: c for c in lab69.fresh_cases()}
    for case in ds.cases:
        prov = raw[case.id]["provenance"]
        assert prov["edits"] and prov["stale"] and prov["fresh"], case.id
        (source,) = {(s.source, s.path) for s in case.expected_sources}
        target = source[1] if source[0] == "repo" else f"docs/field-guide/{source[1]}"
        assert {e["path"] for e in prov["edits"]} == {target}, case.id
        # The key point holds the new value: an answer matching a fresh pattern can cover it.
        assert any(lab69.freshness(point, raw[case.id]) == "fresh" for point in case.key_points), (
            case.id
        )


def test_every_edit_finds_its_text_in_this_checkout():
    """A file that changed under the set would make `edit` stop; this says which first."""
    for e in lab69.edits_of(lab69.fresh_cases()):
        text = (ROOT / e.path).read_text(encoding="utf-8")
        assert text.count(e.old) == e.count, e
        assert e.new not in text, e
        # Only this file says it: a search that finds the value finds the edited one.
        others = [
            p
            for p in (ROOT / "docs" / "field-guide").glob("*.md")
            if p != ROOT / e.path and e.old in p.read_text(encoding="utf-8")
        ]
        assert not others, (e, others)


def _repo(tmp_path: Path) -> tuple[Path, list]:
    edits = [
        lab69.Edit("a.md", "every 3 seconds", "every 7 seconds", count=2),
        lab69.Edit("src/b.py", "LIMIT = 5\n", "LIMIT = 8\n"),
    ]
    (tmp_path / "src").mkdir()
    (tmp_path / "a.md").write_text("poll every 3 seconds\nand every 3 seconds again\n")
    (tmp_path / "src" / "b.py").write_text("LIMIT = 5\n")
    # Staged is enough: `git restore` puts the working tree back from the index.
    for cmd in (["init", "-q"], ["add", "."]):
        subprocess.run(["git", *cmd], cwd=tmp_path, check=True)
    return tmp_path, edits


def test_edits_apply_once_and_restore_with_git(tmp_path):
    root, edits = _repo(tmp_path)
    lab69.apply_edits(root, edits)
    assert (root / "a.md").read_text().count("every 7 seconds") == 2
    assert "already edited" in lab69.apply_edits(root, edits)[0]
    assert lab69.restore_edits(root, edits) == ["a.md", "src/b.py"]
    assert (root / "src" / "b.py").read_text() == "LIMIT = 5\n"


def test_an_edit_whose_text_moved_changes_nothing(tmp_path):
    root, edits = _repo(tmp_path)
    (root / "src" / "b.py").write_text("LIMIT = 6\n")
    with pytest.raises(SystemExit, match="occurs 0 times"):
        lab69.apply_edits(root, edits)
    assert "every 3 seconds" in (root / "a.md").read_text()  # all or nothing


def test_the_index_check_collapses_whitespace():
    class C:
        text = "eight prompts add 150 to 250 tokens to a prompt"

    edit = lab69.Edit("x.md", "add 150 to\n  250 tokens", "add 320 to\n  480 tokens")
    assert lab69.index_holds([C()], edit) == (True, False)


# -- the report ------------------------------------------------------------------------------------


def _read(path: str, start: int, hits: int, status: str = "ok") -> dict:
    return {
        "tool": "read_file",
        "args": {"path": path, "start_line": start, "end_line": 0},
        "status": status,
        "hits": hits,
        "by": "model",
    }


def _row(**over) -> dict:
    row = {
        "id": "hr-01",
        "status": "answered",
        "retrieved": [
            "repo:src/slop_academy/guardrails/checks.py:L1-L80",
            "langchain:src/oss/langgraph/interrupts.mdx",
            "repo:src/slop_academy/guardrails/checks.py:L388-L400",
        ],
        "retrieved_ids": ["x1", "c1", "c2"],
        "citations": ["x1"],
        "tool_log": [
            {"tool": "search_docs", "args": {"query": "luhn"}, "status": "ok", "hits": 2},
            _read("repo/src/slop_academy/guardrails/checks.py", 1, 80),
            _read("repo/src/slop_academy/guardrails/checks.py", 1, 80),
        ],
        "latency_s": 12.5,
        "peak_input_tokens": 4100,
        "scores": {"coverage": 0.5, "faithfulness": 1.0},
        "assertions": {"citations_valid": True},
        "verdicts": [{"check": "grounding", "stage": "output", "status": "pass"}],
        "answer": "It is 45 now.",
    }
    row.update(over)
    return row


def test_files_are_matched_without_their_line_ranges():
    assert lab69.file_of("repo:src/a.py:L3-L9") == ("repo", "src/a.py")
    assert lab69.file_of("repo:src/a.py:L3") == ("repo", "src/a.py")
    assert lab69.file_of("field-guide:evals.md") == ("field-guide", "evals.md")


def test_the_citation_is_traced_to_the_tool_that_supplied_it():
    row = _row()
    assert lab69.excerpt_ids(row) == {"x1"}
    assert lab69.cited_from(row) == "files"
    assert lab69.cited_from(_row(citations=["c2"])) == "index"
    assert lab69.cited_from(_row(citations=["x1", "c1"])) == "both"
    assert lab69.cited_from(_row(citations=[])) == "none"


def test_case_numbers_cover_what_the_lab_page_asks_for():
    expected = {("repo", "src/slop_academy/guardrails/checks.py"), ("repo", "src/other.py")}
    case = lab69.case_numbers(_row(), expected, None)
    n = case.numbers
    assert n["file_recall"] == 0.5 and n["files_read"] == 2 and n["unexpected_files"] == 1
    assert n["tool_calls"] == 3 and n["file_tool_calls"] == 2 and n["repeats"] == 1
    assert n["citations_valid"] == 1.0 and n["peak_input_tokens"] == 4100
    assert n["step_limit"] == 0.0 and n["floor_refused"] == 0.0
    assert n["answered"] == 1.0 and n["coverage_all"] == n["coverage"] == 0.5
    assert case.labels == {"cited_from": "files"}

    stopped = _row(status="error", error="usage limit exceeded: 12 model calls")
    assert lab69.case_numbers(stopped, expected, None).numbers["step_limit"] == 1.0
    floored = _row(
        status="refused",
        verdicts=[{"check": "grounding", "stage": "output", "status": "block"}],
    )
    floored_numbers = lab69.case_numbers(floored, expected, None).numbers
    assert floored_numbers["floor_refused"] == 1.0
    assert floored_numbers["coverage_all"] == 0.0 and floored_numbers["answered"] == 0.0


def test_an_answer_is_stale_when_it_states_only_the_old_value():
    case = {"provenance": {"stale": [r"\b60\b"], "fresh": [r"\b45\b"]}}
    assert lab69.freshness("Each chart draws 60 runs.", case) == "stale"
    assert lab69.freshness("It was 60; it is 45 now.", case) == "fresh"
    assert lab69.freshness("I could not find it.", case) == "neither"
    numbers = lab69.case_numbers(_row(answer="60 runs"), None, case).numbers
    assert numbers["stale"] == 1.0 and numbers["fresh"] == 0.0


def test_the_table_pairs_every_run_with_the_base():
    a = [lab69.Case("hr-01", {"coverage": 0.0}), lab69.Case("hx-01", {"coverage": 1.0})]
    b = [lab69.Case("hr-01", {"coverage": 1.0}), lab69.Case("hx-01", {"coverage": 1.0})]
    out = lab69.table([("index", a), ("files", b)], base_index=0)
    rows = out.splitlines()
    head = [c.strip() for c in rows[0].split("|")]
    col = head.index("coverage")
    assert [c.strip() for c in rows[2].split("|")][col].startswith("0.50 [")
    assert rows[4].startswith("| paired diff vs index | 2 |")
    assert [c.strip() for c in rows[4].split("|")][col].startswith("0.50 [")
    inside, rest = lab69.split(b, "hr-")
    assert [c.id for c in inside] == ["hr-01"] and [c.id for c in rest] == ["hx-01"]
