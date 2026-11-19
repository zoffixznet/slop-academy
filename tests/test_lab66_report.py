"""scripts/lab66_report.py: the trajectory matcher and the bad-call tally behind the lab 66
measurements."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

from slop_academy.evals.trajectories import ExpectedTrajectory
from slop_academy.schemas import ToolCall

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("lab66_report", ROOT / "scripts/lab66_report.py")
rep = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = rep
_spec.loader.exec_module(rep)


def expected(*terms: list[str], match="in_order", max_tool_calls=None, outcome="answered"):
    return ExpectedTrajectory(
        calls=[{"query_any": t} for t in terms],
        match=match,
        max_tool_calls=max_tool_calls,
        outcome=outcome,
        why="test",
    )


def made(*queries: str) -> list[ToolCall]:
    return [ToolCall(tool="search_docs", args={"query": q}) for q in queries]


def test_in_order_allows_extra_calls_but_not_a_swap():
    want = expected(["langgraph"], ["adk"])
    assert rep.matches(want, made("LangGraph interrupts", "misc", "ADK callbacks"))
    assert not rep.matches(want, made("ADK callbacks", "LangGraph interrupts"))


def test_any_order_needs_one_call_per_expected_call():
    want = expected(["langgraph"], ["adk"], match="any_order")
    assert rep.matches(want, made("ADK callbacks", "LangGraph interrupts"))
    assert not rep.matches(want, made("LangGraph and ADK"))


def test_exact_wants_the_same_calls_and_nothing_else():
    want = expected(["checkpointer"], match="exact")
    assert rep.matches(want, made("a checkpointer"))
    assert not rep.matches(want, made("a checkpointer", "more"))


def test_a_trajectory_is_right_only_with_the_path_the_limit_and_the_outcome(tmp_path):
    class Case:
        trajectory = expected(["checkpointer"], max_tool_calls=1)

    row = {
        "id": "t1",
        "status": "answered",
        "tool_log": [
            {"tool": "search_docs", "args": {"query": "checkpointer"}, "status": "ok"},
            {"tool": "search_docs", "args": {"query": "again"}, "status": "rejected"},
            {"tool": "search_docs", "args": {"query": "q"}, "status": "ok", "by": "engine"},
        ],
        "peak_input_tokens": 900,
    }
    scores = rep.trajectory_scores({"cases": [row]}, {"t1": Case})["t1"]
    # The rejected call and the engine's own search are not the model's searches.
    assert scores["model_searches"] == 1 and scores["trajectory_ok"] == 1.0
    refused = rep.trajectory_scores({"cases": [{**row, "status": "refused"}]}, {"t1": Case})
    assert refused["t1"]["trajectory_ok"] == 0.0


def test_the_tally_counts_each_kind_of_bad_call(tmp_path, capsys):
    rows = [
        {
            "tool_log": [
                {"tool": "Answer", "status": "rejected", "reason": "there is no tool 'Answer'"},
                {"tool": "search_docs", "status": "ok", "by": "engine", "reason": ""},
            ],
            "trace": ["input_guard", "reply_cut_off", "fallback_search", "answer"],
            "retries": 1,
            "status": "answered",
        }
    ]
    path = tmp_path / "report.json"
    path.write_text(json.dumps({"engine": "raw", "cases": rows}))
    rep.calls([str(path)])
    out = capsys.readouterr().out
    assert "1  rejected: there is no tool '…'" in out
    assert "1  step: reply_cut_off" in out and "1  search by the engine" in out
    assert "1  rows with an answer retry" in out
