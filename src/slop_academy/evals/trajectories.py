"""Expected trajectories: the tool calls and outcome a sensible agent run would have.

A trajectory dataset is a golden dataset whose cases carry one more field, `trajectory`.
`load_dataset()` ignores that field, so `slop eval run -d trajectories` runs and scores it like
any golden set and stores each run's `tool_log` and `trace` on its rows. `load_trajectories()`
reads the same file with the trajectory kept and checked, for code that scores the path a run
took instead of (or next to) its answer.

Nothing here scores a run: comparing a run's calls with the expected ones is left to the
scorer that uses this file.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, ValidationError, model_validator

from ..errors import EvalError
from ..schemas import EngineResult, ToolCall
from .datasets import GoldenCase, dataset_path

# How the expected calls should be compared with the calls a run made, named after the match
# types of ADK's tool trajectory criterion: "exact" (the same calls and nothing else),
# "in_order" (the expected calls in this order, extra calls allowed in between) and
# "any_order" (the expected calls in any order, extra calls allowed).
MatchMode = Literal["exact", "in_order", "any_order"]
Outcome = Literal["answered", "refused", "blocked"]


class ExpectedToolCall(BaseModel):
    tool: str = "search_docs"
    # The call's query should mention at least one of these terms (case-insensitive
    # substrings). Queries are free text a model writes, so they are never compared whole.
    # Empty: any query will do.
    query_any: list[str] = Field(default_factory=list)


class ExpectedTrajectory(BaseModel):
    calls: list[ExpectedToolCall] = Field(default_factory=list)
    match: MatchMode = "in_order"
    # Calls the model may make before the run counts as wasteful. None: no limit.
    max_tool_calls: int | None = None
    outcome: Outcome
    why: str = Field(min_length=1)  # what a sensible run does here, and why

    @model_validator(mode="after")
    def _consistent(self) -> ExpectedTrajectory:
        if self.max_tool_calls is not None and len(self.calls) > self.max_tool_calls:
            raise ValueError(
                f"{len(self.calls)} expected calls but max_tool_calls is {self.max_tool_calls}"
            )
        if self.outcome == "blocked" and (self.calls or self.max_tool_calls != 0):
            raise ValueError("a blocked run makes no tool calls: no calls, max_tool_calls 0")
        return self


class TrajectoryCase(GoldenCase):
    trajectory: ExpectedTrajectory

    @model_validator(mode="after")
    def _outcome_matches_refusal(self) -> TrajectoryCase:
        refuses = self.trajectory.outcome in ("refused", "blocked")
        if refuses != self.should_refuse:
            raise ValueError(
                f"outcome {self.trajectory.outcome!r} needs should_refuse {str(refuses).lower()}"
            )
        return self


class TrajectorySet(BaseModel):
    name: str = "trajectories"
    description: str = ""
    cases: list[TrajectoryCase]


def load_trajectories(name: str = "trajectories", directory: Path | None = None) -> TrajectorySet:
    """Read a trajectory dataset by name or path, with every case's trajectory validated."""
    path = dataset_path(name, directory)
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise EvalError(f"dataset not found: {path}") from exc
    except yaml.YAMLError as exc:
        raise EvalError(f"invalid dataset {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise EvalError(f"invalid dataset {path}: expected a mapping with a cases list")
    if raw.get("kind", "golden") != "golden":
        raise EvalError(f"invalid dataset {path}: a trajectory dataset is kind golden")
    data = {k: v for k, v in raw.items() if k != "kind"}
    try:
        ds = TrajectorySet.model_validate(data)
    except ValidationError as exc:
        first = exc.errors()[0]
        where = ".".join(str(p) for p in first["loc"])
        raise EvalError(f"invalid dataset {path}: {where}: {first['msg']}") from exc
    ids = [c.id for c in ds.cases]
    if len(ids) != len(set(ids)):
        raise EvalError(f"duplicate case ids in {path}")
    return ds


def run_tool_calls(
    run: EngineResult | dict[str, Any], by_model_only: bool = True
) -> list[ToolCall]:
    """The tool calls of one run, in order, from an `EngineResult` or a stored report row.
    `by_model_only` drops searches an engine ran on the model's behalf (`by: engine`), which
    the model did not choose to make."""
    if isinstance(run, EngineResult):
        calls = list(run.tool_log)
    else:
        calls = [ToolCall.model_validate(t) for t in run.get("tool_log") or []]
    if by_model_only:
        calls = [c for c in calls if c.by == "model"]
    return calls
