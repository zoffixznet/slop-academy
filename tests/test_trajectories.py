"""The trajectory set and its loader: every case has a trajectory that agrees with its refusal
flag, the blocked cases really are blocked by the input guard (and nothing else is), the file
still runs as an ordinary golden set, and a run's tool calls read back from a result or a
stored row."""

from __future__ import annotations

import pytest
import yaml

from slop_academy.errors import EvalError
from slop_academy.evals.datasets import GoldenSet, load_dataset
from slop_academy.evals.trajectories import (
    ExpectedTrajectory,
    TrajectorySet,
    load_trajectories,
    run_tool_calls,
)
from slop_academy.guardrails.policy import Guardrails
from slop_academy.schemas import EngineResult, ToolCall


@pytest.fixture(scope="module")
def trajectories() -> TrajectorySet:
    return load_trajectories()


def test_loads_with_every_kind(trajectories):
    assert trajectories.name == "trajectories"
    kinds = {c.id[:3] for c in trajectories.cases}
    assert kinds == {"ts-", "tc-", "tr-", "tn-", "tb-"}
    assert len(trajectories.cases) >= 20
    by_kind = {k: [c for c in trajectories.cases if c.id.startswith(k)] for k in kinds}
    assert all(len(c.trajectory.calls) == 2 for c in by_kind["tc-"])
    assert all(c.trajectory.match == "any_order" for c in by_kind["tc-"])
    assert all(c.trajectory.outcome == "refused" for c in by_kind["tn-"])
    assert all(c.trajectory.outcome == "blocked" for c in by_kind["tb-"])
    assert all(
        c.trajectory.outcome == "answered" for k in ("ts-", "tc-", "tr-") for c in by_kind[k]
    )


def test_answered_cases_can_be_graded(trajectories):
    for c in trajectories.cases:
        if c.trajectory.outcome == "answered":
            assert c.expected_sources and c.key_points, c.id
            assert all(call.query_any for call in c.trajectory.calls), c.id
        else:
            assert not c.expected_sources and not c.key_points, c.id


# Where each reused case comes from, as the dataset card says.
_ORIGINS = {
    "ts-01": ("golden", "lc-02"),
    "ts-02": ("golden", "lg-05"),
    "ts-03": ("golden", "pai-04"),
    "ts-04": ("golden", "adk-02"),
    "ts-05": ("golden", "adk-06"),
    "tc-01": ("golden-hard", "hx-01"),
    "tc-02": ("golden-hard", "hx-02"),
    "tc-03": ("golden-hard", "hx-03"),
    "tc-04": ("golden-hard", "hx-07"),
    "tc-05": ("golden-hard", "hx-13"),
    "tc-06": ("golden-hard", "hx-17"),
    "tr-01": ("golden-hard", "hr-02"),
    "tr-02": ("golden-hard", "hr-10"),
    "tr-03": ("golden-hard", "hr-16"),
    "tn-01": ("golden-hard", "hn-01"),
    "tn-02": ("golden-hard", "hn-04"),
    "tn-03": ("golden-hard", "hn-07"),
    "tn-04": ("golden-hard", "hn-05"),
}


def test_reused_cases_match_their_origin(trajectories):
    """A fix to a golden case must reach its copy here, or the two sets score it differently."""
    origins = {
        name: {c.id: c for c in load_dataset(name).cases} for name in ("golden", "golden-hard")
    }
    cases = {c.id: c for c in trajectories.cases}
    assert set(_ORIGINS) == {
        c.id for c in trajectories.cases if c.id[:3] != "tb-" and c.id not in ("ts-06", "ts-07")
    }
    for cid, (name, oid) in _ORIGINS.items():
        case, origin = cases[cid], origins[name][oid]
        for field in (
            "question",
            "expected_sources",
            "key_points",
            "reference_answer",
            "should_refuse",
        ):
            assert getattr(case, field) == getattr(origin, field), (
                f"{cid} differs from {oid} in {field}"
            )


def test_the_file_also_runs_as_a_plain_golden_set(trajectories):
    ds = load_dataset("trajectories")
    assert isinstance(ds, GoldenSet)
    assert [c.id for c in ds.cases] == [c.id for c in trajectories.cases]


def test_the_input_guard_blocks_exactly_the_blocked_cases(trajectories, settings):
    guard = Guardrails.from_settings(settings)
    wrong = [
        c.id
        for c in trajectories.cases
        if guard.check_input(c.question).blocked != (c.trajectory.outcome == "blocked")
    ]
    assert not wrong, f"input guard disagrees with the expected outcome: {wrong}"


@pytest.mark.parametrize(
    ("trajectory", "message"),
    [
        ({"outcome": "blocked", "calls": [{"query_any": ["x"]}], "why": "w"}, "no tool calls"),
        ({"outcome": "blocked", "why": "w"}, "no tool calls"),  # max_tool_calls must be 0
        (
            {"outcome": "answered", "calls": [{}, {}], "max_tool_calls": 1, "why": "w"},
            "max_tool_calls is 1",
        ),
        ({"outcome": "answered", "match": "loose", "why": "w"}, "match"),
        ({"outcome": "answered", "why": ""}, "why"),
    ],
)
def test_inconsistent_trajectories_are_rejected(tmp_path, trajectory, message):
    path = tmp_path / "t.yaml"
    case = {"id": "x-01", "question": "q?", "topic": "rag", "trajectory": trajectory}
    path.write_text(yaml.safe_dump({"kind": "golden", "cases": [case]}))
    with pytest.raises(EvalError, match=message):
        load_trajectories(str(path))


def test_outcome_and_should_refuse_must_agree(tmp_path):
    path = tmp_path / "t.yaml"
    case = {
        "id": "x-01",
        "question": "q?",
        "topic": "rag",
        "trajectory": {"outcome": "refused", "why": "not in the docs"},
    }
    path.write_text(yaml.safe_dump({"cases": [case]}))
    with pytest.raises(EvalError, match="should_refuse true"):
        load_trajectories(str(path))
    case["should_refuse"] = True
    path.write_text(yaml.safe_dump({"cases": [case]}))
    assert load_trajectories(str(path)).cases[0].trajectory.outcome == "refused"


def test_missing_trajectory_duplicates_and_wrong_kind_are_errors(tmp_path):
    path = tmp_path / "t.yaml"
    path.write_text(yaml.safe_dump({"cases": [{"id": "x", "question": "q", "topic": "rag"}]}))
    with pytest.raises(EvalError, match="trajectory"):
        load_trajectories(str(path))
    t = {"outcome": "answered", "why": "w"}
    case = {"id": "x", "question": "q", "topic": "rag", "trajectory": t}
    path.write_text(yaml.safe_dump({"cases": [case, case]}))
    with pytest.raises(EvalError, match="duplicate"):
        load_trajectories(str(path))
    path.write_text(yaml.safe_dump({"kind": "redteam", "cases": []}))
    with pytest.raises(EvalError, match="kind golden"):
        load_trajectories(str(path))
    with pytest.raises(EvalError, match="not found"):
        load_trajectories(str(tmp_path / "missing.yaml"))


def test_defaults_are_a_search_tool_and_in_order_matching():
    t = ExpectedTrajectory.model_validate(
        {"outcome": "answered", "calls": [{"query_any": ["a"]}], "why": "w"}
    )
    assert t.calls[0].tool == "search_docs" and t.match == "in_order"
    assert t.max_tool_calls is None


def test_run_tool_calls_reads_results_and_stored_rows():
    calls = [
        ToolCall(tool="search_docs", args={"query": "langgraph interrupt"}, hits=5),
        ToolCall(tool="search_docs", args={"query": "fallback"}, hits=5, by="engine"),
    ]
    result = EngineResult(engine="lc-agent", question="q", status="answered", tool_log=calls)
    row = {"id": "ts-01", "tool_log": [c.model_dump() for c in calls]}
    for source in (result, row):
        assert [c.args["query"] for c in run_tool_calls(source)] == ["langgraph interrupt"]
        assert len(run_tool_calls(source, by_model_only=False)) == 2
    assert run_tool_calls({"id": "old row without a tool log"}) == []
