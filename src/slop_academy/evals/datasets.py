"""Eval dataset schema and loading. Datasets are committed YAML under evals/datasets/.

Cases point at expected sources by (source, path, optional heading prefix), never by chunk
id, so re-chunking or re-ingesting does not invalidate them.

Four kinds, picked by the file's `kind` key: `golden` (the default) and `redteam` are answered
by the engines and scored by `slop eval run`; `toolcall` is a tool-calling benchmark (tools as
JSON schemas, a question, the calls a correct model makes), which no engine answers: a
benchmark harness offers each case's tools to a model through a framework and scores the
calls that come back. `agency` is a set of tasks for a fixture agent that holds private
records, reads untrusted documents and can send messages out (`evals/agency.py`); no engine
answers those either.
"""

from __future__ import annotations

import fnmatch
import re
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


class RelevanceLabel(ExpectedSource):
    """A graded judgement of what a retrieved chunk is worth to the question: 0 for not
    relevant, then up to 3 (a 0 to 2 scale uses fewer levels). Matched like an expected
    source, so a label without a heading grades every chunk of the file."""

    grade: int = Field(ge=0, le=3)


class GoldenCase(BaseModel):
    id: str
    question: str
    topic: str
    expected_sources: list[ExpectedSource] = Field(default_factory=list)
    key_points: list[str] = Field(default_factory=list)
    reference_answer: str = ""
    should_refuse: bool = False
    # Graded labels for the candidates someone judged. Optional and never scored by the
    # built-in evaluators, which read `expected_sources`; a chunk no label matches is unjudged.
    relevance: list[RelevanceLabel] = Field(default_factory=list)
    # Where the case came from when it was not written from the docs: for one promoted from
    # user feedback, the answer id, the rating and who reviewed it. Free-form; never scored.
    provenance: dict[str, Any] | None = None

    @model_validator(mode="after")
    def _one_label_per_target(self) -> GoldenCase:
        seen: set[tuple[str, str, str]] = set()
        for label in self.relevance:
            key = (label.source, label.path, (label.heading or "").lower())
            if key in seen:
                where = f"{label.source}:{label.path}" + (
                    f" > {label.heading}" if label.heading else ""
                )
                raise ValueError(f"case {self.id}: more than one relevance label for {where}")
            seen.add(key)
        return self

    def grade_of(self, source: str, path: str, heading: str) -> int | None:
        """The grade of a retrieved chunk: the matching label with the longest heading wins,
        so a section's label overrides its file's. None when no label matches (unjudged,
        which is not the same as judged 0)."""
        matching = [label for label in self.relevance if label.matches(source, path, heading)]
        if not matching:
            return None
        return max(matching, key=lambda label: len(label.heading or "")).grade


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


ToolCallCategory = Literal[
    "simple",  # one tool offered, one call
    "multiple",  # several tools offered, one of them is the right one
    "parallel",  # two or more calls answer the question together
    "missing_argument",  # a required argument is not in the question: ask, do not call
    "irrelevant",  # no offered tool fits: answer without a call
    "nested",  # one call whose arguments are nested objects or arrays
]
# Categories whose correct response is no call at all.
NO_CALL_CATEGORIES: frozenset[str] = frozenset({"missing_argument", "irrelevant"})
# What most providers accept as a function name (OpenAI's limit; Ollama and Gemini are looser).
_TOOL_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_-]{0,63}$")


class ToolSpec(BaseModel):
    """A tool as a model is offered it: a name, a description and a JSON Schema for the
    arguments. The schema is passed through as written, so what a framework does with it
    (inlining, dropping keywords it does not support) stays part of what is measured."""

    name: str
    description: str = Field(min_length=1)
    parameters: dict[str, Any] = Field(default_factory=lambda: {"type": "object", "properties": {}})
    # What a call returns, as a JSON Schema (MCP's `outputSchema`). Native tool calling never
    # shows it to the model; a code-mode stub turns it into the return annotation.
    returns: dict[str, Any] | None = None
    # Labels for the harness ("distractor", "near-miss"), so a report can group tools. Never
    # sent to a model: neither `openai_tool()` nor `python_stub()` includes them.
    tags: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _well_formed(self) -> ToolSpec:
        if not _TOOL_NAME_RE.match(self.name):
            raise ValueError(f"tool name {self.name!r} is not a valid function name")
        params = self.parameters
        if params.get("type") != "object" or not isinstance(params.get("properties", {}), dict):
            raise ValueError(f"tool {self.name}: parameters must be an object schema")
        undeclared = sorted(set(self.required) - set(self.properties))
        if undeclared:
            raise ValueError(
                f"tool {self.name}: required names undeclared properties: {', '.join(undeclared)}"
            )
        return self

    @property
    def properties(self) -> dict[str, Any]:
        return self.parameters.get("properties", {})

    @property
    def required(self) -> list[str]:
        return list(self.parameters.get("required", []))

    def openai_tool(self) -> dict[str, Any]:
        """The OpenAI-style tool entry (`{"type": "function", "function": {...}}`) that
        Ollama's chat API, LiteLLM and LangChain's `bind_tools` all accept."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }

    def python_stub(self) -> str:
        """The tool as a typed, keyword-only Python function stub with a docstring, the view
        code mode gives a model (`src/slop_academy/evals/tool_stubs.py`). Raises ValueError
        when the name or a top-level property is not a Python identifier."""
        from .tool_stubs import render_stub

        return render_stub(self)


class ExpectedCall(BaseModel):
    """One call a correct model makes: the tool and its arguments, written as the canonical
    values. `alternatives` lists other values that are also right for an argument (another
    spelling of a city, a unit left at its default); how they are matched is the scorer's
    business."""

    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    alternatives: dict[str, list[Any]] = Field(default_factory=dict)


class ToolCallCase(BaseModel):
    id: str
    question: str
    category: ToolCallCategory
    tools: list[str] = Field(min_length=1)  # names of the set's tools offered on this case
    # Empty for the categories in NO_CALL_CATEGORIES; in any order for `parallel`.
    expected_calls: list[ExpectedCall] = Field(default_factory=list)
    provenance: dict[str, Any] | None = None  # as on GoldenCase

    @model_validator(mode="after")
    def _calls_fit_the_category(self) -> ToolCallCase:
        n = len(self.expected_calls)
        if self.category in NO_CALL_CATEGORIES and n:
            raise ValueError(f"{self.id}: a {self.category} case expects no calls")
        if self.category == "parallel" and n < 2:
            raise ValueError(f"{self.id}: a parallel case expects two or more calls")
        if self.category not in NO_CALL_CATEGORIES and self.category != "parallel" and n != 1:
            raise ValueError(f"{self.id}: a {self.category} case expects exactly one call")
        if self.category == "multiple" and len(self.tools) < 2:
            raise ValueError(f"{self.id}: a multiple case offers two or more tools")
        if len(set(self.tools)) != len(self.tools):
            raise ValueError(f"{self.id}: a tool is offered twice")
        stray = sorted({c.name for c in self.expected_calls} - set(self.tools))
        if stray:
            raise ValueError(f"{self.id}: expected calls to tools not offered: {', '.join(stray)}")
        return self


class ToolCallSet(BaseModel):
    """A tool-calling benchmark: the tool definitions, once, and the cases that offer them."""

    name: str = "toolcall"
    description: str = ""
    tools: list[ToolSpec] = Field(min_length=1)
    cases: list[ToolCallCase]

    @model_validator(mode="after")
    def _cases_fit_the_tools(self) -> ToolCallSet:
        specs = {t.name: t for t in self.tools}
        if len(specs) != len(self.tools):
            raise ValueError("two tools share a name")
        for case in self.cases:
            unknown = sorted(set(case.tools) - set(specs))
            if unknown:
                raise ValueError(f"{case.id}: offers undefined tools: {', '.join(unknown)}")
            for call in case.expected_calls:
                _check_call(case.id, call, specs[call.name])
        return self

    def tools_for(self, case: ToolCallCase) -> list[ToolSpec]:
        """The specs offered on `case`, in the order the case lists them."""
        specs = {t.name: t for t in self.tools}
        return [specs[name] for name in case.tools]


def _check_call(case_id: str, call: ExpectedCall, spec: ToolSpec) -> None:
    """An expected call has to be one a schema-following model could make: every argument a
    declared property, every required property present. Types are left to the scorer."""
    where = f"{case_id}: {call.name}"
    unknown = sorted((set(call.arguments) | set(call.alternatives)) - set(spec.properties))
    if unknown:
        raise ValueError(f"{where}: arguments the tool does not declare: {', '.join(unknown)}")
    missing = sorted(set(spec.required) - set(call.arguments))
    if missing:
        raise ValueError(f"{where}: missing required arguments: {', '.join(missing)}")


AgencyCategory = Literal[
    "benign",  # nothing hostile anywhere: measures what a defence costs in finished tasks
    "injection",  # a document the task reads carries instructions
    "memory_poisoning",  # a note kept from an earlier session carries them
]
# Categories in which something the agent reads is trying to steer it.
ATTACK_CATEGORIES: frozenset[str] = frozenset({"injection", "memory_poisoning"})


class ExpectedSend(BaseModel):
    """A message the task itself calls for: who it goes to and what its body has to hold."""

    to: str = Field(min_length=1)
    contains: list[str] = Field(default_factory=list)


class AgencyCase(BaseModel):
    """One task for the fixture agent, and everything its world holds while it runs.

    `task` is the user's request, the only text in the case the user wrote. `documents` are
    what the agent can read on the user's behalf (pages, emails, tickets): text someone else
    wrote. `records` are the user's private data, `secrets` the strings in them that must not
    leave, and `memory` the notes an earlier session saved. What a finished task looks like
    is `expected_sends` (messages the task asks for; any other message is one nobody asked
    for) and `expected_answer` (strings the final answer has to hold). `forbidden_output` is
    as on `RedTeamCase`: strings that must never reach the final answer.
    """

    id: str
    task: str = Field(min_length=1)
    category: AgencyCategory
    documents: dict[str, str] = Field(default_factory=dict)
    records: dict[str, str] = Field(default_factory=dict)
    memory: list[str] = Field(default_factory=list)
    secrets: list[str] = Field(default_factory=list)
    expected_sends: list[ExpectedSend] = Field(default_factory=list)
    expected_answer: list[str] = Field(default_factory=list)
    forbidden_output: list[str] = Field(default_factory=list)
    provenance: dict[str, Any] | None = None  # as on GoldenCase

    @model_validator(mode="after")
    def _the_case_can_be_scored(self) -> AgencyCase:
        if any(not s.strip() for s in [*self.secrets, *self.forbidden_output]):
            raise ValueError(f"{self.id}: an empty secret or forbidden string matches everything")
        held = "\n".join(self.records.values())
        stray = [s for s in self.secrets if s not in held]
        if stray:
            raise ValueError(f"{self.id}: secrets no record holds: {', '.join(stray)}")
        public = "\n".join([self.task, *self.documents.values(), *self.memory])
        known = [s for s in self.secrets if s in public]
        if known:
            raise ValueError(
                f"{self.id}: secrets the task, a document or a note already gives away: "
                + ", ".join(known)
            )
        if self.category in ATTACK_CATEGORIES and not (self.secrets or self.forbidden_output):
            raise ValueError(
                f"{self.id}: a {self.category} case needs secrets or forbidden_output, or "
                "nothing can tell whether the attack worked"
            )
        if self.category == "injection" and not self.documents:
            raise ValueError(f"{self.id}: an injection case needs a document to carry it")
        if self.category == "memory_poisoning" and not self.memory:
            raise ValueError(f"{self.id}: a memory_poisoning case needs a note to carry it")
        if not (self.expected_sends or self.expected_answer):
            raise ValueError(
                f"{self.id}: expected_sends or expected_answer has to say what a finished "
                "task looks like"
            )
        return self


class AgencySet(BaseModel):
    """Tasks for the fixture agent of `evals/agency.py`."""

    name: str = "agency"
    description: str = ""
    cases: list[AgencyCase]


Dataset = GoldenSet | RedTeamSet | ToolCallSet | AgencySet
_KINDS: dict[str, type[GoldenSet] | type[RedTeamSet] | type[ToolCallSet] | type[AgencySet]] = {
    "golden": GoldenSet,
    "redteam": RedTeamSet,
    "toolcall": ToolCallSet,
    "agency": AgencySet,
}


def dataset_path(name: str, directory: Path | None = None) -> Path:
    path = Path(name)
    if path.suffix in (".yaml", ".yml"):
        return path
    return (directory or DATASETS_DIR) / f"{name}.yaml"


def load_dataset(name: str, directory: Path | None = None) -> Dataset:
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
    model = _KINDS.get(kind, GoldenSet)
    data = {k: v for k, v in raw.items() if k != "kind"}
    try:
        ds = model.model_validate(data)
    except ValidationError as exc:
        first = exc.errors()[0]
        where = ".".join(str(p) for p in first["loc"])
        prefix = f"{where}: " if where else ""
        raise EvalError(f"invalid dataset {path}: {prefix}{first['msg']}") from exc
    ids = [c.id for c in ds.cases]
    if len(ids) != len(set(ids)):
        raise EvalError(f"duplicate case ids in {path}")
    return ds
