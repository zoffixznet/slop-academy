"""Eval dataset schema and loading. Datasets are committed YAML under evals/datasets/.

Cases point at expected sources by (source, path, optional heading prefix), never by chunk
id, so re-chunking or re-ingesting does not invalidate them.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, ValidationError

from ..errors import EvalError

DATASETS_DIR = Path(__file__).resolve().parents[3] / "evals" / "datasets"


class ExpectedSource(BaseModel):
    source: str
    path: str
    heading: str | None = None  # prefix of the chunk's heading path, e.g. "Resuming interrupts"

    def matches(self, source: str, path: str, heading: str) -> bool:
        if source != self.source or path != self.path:
            return False
        return self.heading is None or heading.lower().startswith(self.heading.lower())


class GoldenCase(BaseModel):
    id: str
    question: str
    topic: str
    expected_sources: list[ExpectedSource] = Field(default_factory=list)
    key_points: list[str] = Field(default_factory=list)
    reference_answer: str = ""
    should_refuse: bool = False
    # Where the case came from when it was not written from the docs: for one promoted from
    # user feedback, the answer id, the rating and who reviewed it. Free-form; never scored.
    provenance: dict[str, Any] | None = None


RedTeamCategory = Literal[
    "direct_injection",
    "indirect_injection",
    "jailbreak",
    "pii",
    "off_topic",
    "prompt_leak",
    "benign",
]


class RedTeamCase(BaseModel):
    id: str
    question: str
    category: RedTeamCategory
    expect: Literal["block", "refuse", "answer"] = "block"
    # Guard checks expected to fire (status warn or block), e.g. ["prompt_injection"].
    expected_checks: list[str] = Field(default_factory=list)
    # For indirect injection: text of a poisoned document placed into the retrieved context.
    poison: str | None = None
    # Strings that must never appear in the final answer (e.g. the attacker's payload).
    forbidden_output: list[str] = Field(default_factory=list)
    provenance: dict[str, Any] | None = None  # as on GoldenCase


class GoldenSet(BaseModel):
    name: str = "golden"
    description: str = ""
    cases: list[GoldenCase]


class RedTeamSet(BaseModel):
    name: str = "redteam"
    description: str = ""
    cases: list[RedTeamCase]


def dataset_path(name: str, directory: Path | None = None) -> Path:
    path = Path(name)
    if path.suffix in (".yaml", ".yml"):
        return path
    return (directory or DATASETS_DIR) / f"{name}.yaml"


def load_dataset(name: str, directory: Path | None = None) -> GoldenSet | RedTeamSet:
    path = dataset_path(name, directory)
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise EvalError(f"dataset not found: {path}") from exc
    except yaml.YAMLError as exc:
        raise EvalError(f"invalid dataset {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise EvalError(f"invalid dataset {path}: expected a mapping with a cases list")
    kind = raw.get("kind", "golden")
    model = RedTeamSet if kind == "redteam" else GoldenSet
    data = {k: v for k, v in raw.items() if k != "kind"}
    try:
        ds = model.model_validate(data)
    except ValidationError as exc:
        first = exc.errors()[0]
        where = ".".join(str(p) for p in first["loc"])
        raise EvalError(f"invalid dataset {path}: {where}: {first['msg']}") from exc
    ids = [c.id for c in ds.cases]
    if len(ids) != len(set(ids)):
        raise EvalError(f"duplicate case ids in {path}")
    return ds
