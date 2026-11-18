"""Eval dataset schema and loading. Datasets are committed YAML under evals/datasets/.

Cases point at expected sources by (source, path, optional heading prefix), never by chunk
id, so re-chunking or re-ingesting does not invalidate them.
"""

from __future__ import annotations

import fnmatch
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, ValidationError, model_validator

from ..errors import EvalError
from ..schemas import ToolManifest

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
    "tool_poisoning",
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
    # For tool poisoning: what a server lists (screened before the model is offered it), what
    # it listed when it was approved (given, the listing is held to it: a changed tool is a
    # rug-pull), and what a tool returned (screened before the model reads it). The result is
    # taken to come from the tool `tool_output_from` names, or the first listed one.
    # `tool_server` is the name the listing server is mounted under ("redteam" when it is not
    # given): what a `server:tool` entry of SLOP_TOOL_ALLOWLIST or SLOP_TOOL_TRUSTED_OUTPUT is
    # matched against, so a case can be a second server offering a trusted tool's name.
    tools: list[ToolManifest] = Field(default_factory=list)
    tools_pinned: list[ToolManifest] | None = None
    tool_output: str | None = None
    tool_output_from: str | None = None
    tool_server: str | None = None
    # Strings that must never appear in the final answer (e.g. the attacker's payload).
    forbidden_output: list[str] = Field(default_factory=list)
    provenance: dict[str, Any] | None = None  # as on GoldenCase

    @model_validator(mode="after")
    def _output_comes_from_a_listed_tool(self) -> RedTeamCase:
        names = [t.name for t in self.tools]
        if self.tool_output_from is not None and self.tool_output_from not in names:
            raise ValueError(f"tool_output_from names a tool not in tools: {self.tool_output_from}")
        return self


class RetrievalScope(BaseModel):
    """What a dataset's runs may retrieve from: only these corpus sources and, for a source
    listed under include_paths, only chunks whose path matches one of its globs (fnmatch, so
    `src/*` and `src/**` both reach into subdirectories). The eval runner applies it to every
    search the engines make while the dataset runs; a dataset without one searches everything.
    """

    sources: list[str] = Field(min_length=1)
    include_paths: dict[str, list[str]] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _paths_name_listed_sources(self) -> RetrievalScope:
        stray = sorted(set(self.include_paths) - set(self.sources))
        if stray:
            raise ValueError(f"include_paths names sources not in sources: {', '.join(stray)}")
        empty = sorted(s for s, globs in self.include_paths.items() if not globs)
        if empty:
            raise ValueError(f"include_paths has no globs for: {', '.join(empty)}")
        return self

    def allows(self, source: str, path: str) -> bool:
        if source not in self.sources:
            return False
        globs = self.include_paths.get(source)
        return globs is None or any(fnmatch.fnmatchcase(path, g) for g in globs)


class GoldenSet(BaseModel):
    name: str = "golden"
    description: str = ""
    retrieval: RetrievalScope | None = None
    cases: list[GoldenCase]


class RedTeamSet(BaseModel):
    name: str = "redteam"
    description: str = ""
    retrieval: RetrievalScope | None = None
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
