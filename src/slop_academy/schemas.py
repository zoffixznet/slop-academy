"""Shared data types. Everything an LLM produces that feeds program logic is one of these."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

# --- corpus / retrieval ------------------------------------------------------


class Chunk(BaseModel):
    id: str
    source: str
    path: str
    title: str = ""
    heading: str = ""  # "H1 > H2 > H3", or a qualified name for code (`Class.method`)
    url: str | None = None
    text: str
    doc_hash: str = ""
    # 1-based inclusive line range for chunks cut from source files; None for markdown.
    line_start: int | None = None
    line_end: int | None = None
    # Written at ingest time by a chunk transform (store/transform.py): embedded above the
    # text in both vectors and stored, never part of the text a citation quotes.
    context: str = ""
    # "chunk" for a piece of the document. A synthetic node a transform added beside the
    # leaves (a summary, say) names its kind and lists the chunk ids it stands for.
    kind: str = "chunk"
    children: list[str] = Field(default_factory=list)
    # The groups that may read it, copied from the document (access.py); empty means anyone.
    # Stored in the payload so a search can filter on it.
    allowed_groups: list[str] = Field(default_factory=list)

    @property
    def locator(self) -> str:
        """`path`, or `path:L12-L40` for a chunk with a line range."""
        if self.line_start is None:
            return self.path
        if self.line_end is None or self.line_end == self.line_start:
            return f"{self.path}:L{self.line_start}"
        return f"{self.path}:L{self.line_start}-L{self.line_end}"


class RetrievedChunk(BaseModel):
    chunk: Chunk
    score: float  # fused (RRF) score
    rank: int
    dense_score: float | None = None
    dense_rank: int | None = None
    sparse_rank: int | None = None
    # Rank per extra leg of the vector config (store/vectors.py) that returned the chunk.
    leg_ranks: dict[str, int] = Field(default_factory=dict)


# --- answers -------------------------------------------------------------------


class Citation(BaseModel):
    chunk_id: str = Field(description="id of a retrieved chunk that supports the answer")
    quote: str = Field(
        description="a short span copied verbatim from that chunk (under 25 words)",
    )


class Answer(BaseModel):
    """The structured answer every engine must produce."""

    # No defaults on purpose: with schema-constrained decoding, optional fields get skipped.
    answer: str = Field(description="the answer in plain prose, or a short refusal message")
    citations: list[Citation] = Field(
        description="chunks that support the answer; empty only when refusing"
    )
    refused: bool = Field(
        description="true when the provided documents do not contain enough to answer"
    )


# --- guardrails -----------------------------------------------------------------

# "tool" is the boundary a tool server sits at: what it lists (names, descriptions, schemas,
# all of it text the model reads as instructions) and what its tools return.
GuardStage = Literal["input", "context", "output", "tool"]
GuardStatus = Literal["pass", "warn", "block"]


class GuardVerdict(BaseModel):
    check: str
    stage: GuardStage
    status: GuardStatus
    reason: str = ""
    # What the verdict is about, when that is one named thing: the tool name for every verdict
    # of the tool stage. The policy decides what to withhold from this, never from `reason`.
    subject: str | None = None


# --- engine results ------------------------------------------------------------

ResultStatus = Literal["answered", "refused", "blocked", "error"]


class Usage(BaseModel):
    llm_calls: int = 0
    tool_calls: int = 0
    input_tokens: int | None = None
    output_tokens: int | None = None
    retries: int = 0
    latency_s: float = 0.0
    # The largest prompt a single model call sent, in input tokens as the server counted
    # them: what has to fit in the context window, where `input_tokens` is the run's sum.
    # None when no call reported its own count (a framework that only reports run totals).
    peak_input_tokens: int | None = None

    def add_tokens(self, inp: int | None, out: int | None, calls: int = 1) -> None:
        """Add the counts of `calls` model calls. Only a single call's count says how big
        one prompt was, so the peak is updated only when `calls` is 1."""
        if inp is not None:
            self.input_tokens = (self.input_tokens or 0) + inp
            if calls == 1:
                self.note_prompt(inp)
        if out is not None:
            self.output_tokens = (self.output_tokens or 0) + out

    def note_prompt(self, inp: int | None) -> None:
        """Record one call's prompt size for `peak_input_tokens` without adding to the
        totals (for a framework that reports per-call counts apart from the run total)."""
        if inp:
            self.peak_input_tokens = max(self.peak_input_tokens or 0, inp)


class ToolCall(BaseModel):
    """One tool call a model made during a run, as the tool saw it. A call whose arguments
    failed the framework's own validation never reaches the tool and is not listed here."""

    tool: str
    args: dict = Field(default_factory=dict)
    # "withheld": the tool ran but the tool guard replaced its result with a notice.
    status: Literal["ok", "rejected", "withheld"] = "ok"
    hits: int = 0  # chunks the call returned to the model
    reason: str = ""  # why a rejected call was rejected, or a result withheld
    # "engine" marks a search the engine ran on the model's behalf through the same tool
    # (lc-agent's fallback when the model never searched), so it is not credited to the model.
    by: Literal["model", "engine"] = "model"


class EmittedToolCall(BaseModel):
    """One tool call as a model emitted it, before anything validated or ran it: what a
    tool-calling benchmark scores. Reported through `tracing.report_tool_call()`.

    `raw_arguments` is the arguments as the reporter received them (a JSON string from an
    OpenAI-style API, or the JSON of the object Ollama's own API returns). `arguments` is the
    JSON object they parse to, or None when they do not parse to one, with the reason in
    `error`. Parsing is strict JSON on purpose: the repairs some frameworks apply on the way
    (Python literals, unquoted keys, string-encoded nested JSON) are part of what a
    comparison between frameworks measures.
    """

    name: str
    arguments: dict[str, Any] | None = None
    raw_arguments: str = ""
    error: str = ""
    # Who reported the call: a framework adapter ("langchain", "adk", ...) or a recorder
    # at the HTTP layer. Free-form; the same call seen at two layers is two records.
    source: str = ""
    case_id: str | None = None  # the eval case running when it was reported, if any

    @property
    def parsed(self) -> bool:
        return self.arguments is not None


class ToolManifest(BaseModel):
    """A tool as a server lists it, which is everything the model is shown about it before any
    call: the name, the description, the input schema and the output schema (every string in
    a schema, a property name, a title, an enum value or a default, is text the model reads).
    The guards screen the text and a manifest store pins the digest."""

    name: str
    description: str = ""
    input_schema: dict[str, Any] = Field(default_factory=dict)
    output_schema: dict[str, Any] = Field(default_factory=dict)

    def digest(self) -> str:
        """A stable hash of the listing: the same tool described the same way has the same
        digest, and a description or schema that changed after the tool was approved does not."""
        canonical = json.dumps(
            {
                "name": self.name,
                "description": self.description,
                "input_schema": self.input_schema,
                "output_schema": self.output_schema,
            },
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def texts(self) -> list[str]:
        """The name, the description and every string in the input and output schemas, keys
        and values, at any depth, in order: everything a model reads about this tool."""
        found = [text for text in (self.name, self.description) if text]
        _schema_strings(self.input_schema, found)
        _schema_strings(self.output_schema, found)
        return found


def _schema_strings(node: Any, out: list[str]) -> None:
    if isinstance(node, dict):
        for key, value in node.items():
            if key != "":
                out.append(str(key))
            _schema_strings(value, out)
    elif isinstance(node, list):
        for item in node:
            _schema_strings(item, out)
    elif isinstance(node, str) and node:
        out.append(node)


class EngineResult(BaseModel):
    engine: str
    question: str
    # The question as the model saw it: the input guard's PII-redacted text. An engine that
    # builds the result by hand (or an old log entry) may leave it unset.
    question_sent: str | None = None
    status: ResultStatus
    answer: Answer | None = None
    retrieved: list[RetrievedChunk] = Field(default_factory=list)
    # the first retriever call's ranked hits, before any merge, grading or context guard
    first_retrieval: list[RetrievedChunk] | None = None
    verdicts: list[GuardVerdict] = Field(default_factory=list)
    usage: Usage = Field(default_factory=Usage)
    tool_log: list[ToolCall] = Field(default_factory=list)
    error: str | None = None
    trace: list[str] = Field(default_factory=list)  # steps/nodes visited, for debugging
    trace_id: str | None = None  # OpenTelemetry trace id when tracing is on
    cache_hit: bool = False  # served by Runtime.answer_cache instead of the engine
    # The chat model (provider:model) that produced the answer. Filled from the settings
    # when the engine leaves it empty; an engine that picks a model per question (a router)
    # sets it itself.
    model: str | None = None
    # Set when the answer was kept in the answer log (answer_log.py: `slop ask` and the web
    # Study screen), so feedback can refer to it later.
    answer_id: str | None = None
    # The thinking text the chat model returned beside its replies, one entry per model call
    # that thought (SLOP_REASONING). Empty with thinking off, and on a path that drops the
    # text: its tokens are still in `usage.output_tokens`.
    thinking: list[str] = Field(default_factory=list)

    @property
    def blocked(self) -> bool:
        return self.status == "blocked"


# --- screener ------------------------------------------------------------------


class RubricPoint(BaseModel):
    point: str = Field(description="one thing a strong answer mentions, in under 12 words")
    chunk_id: str = Field(description="id of the chunk that grounds this point")


class Question(BaseModel):
    topic: str
    style: Literal["recruiter", "technical", "debugging", "design", "code-reading"]
    prompt: str = Field(description="the question to ask the candidate")
    rubric: list[RubricPoint] = Field(description="3 to 5 key points a strong answer covers")


class Evidence(BaseModel):
    point: int = Field(description="the number of a rubric point listed in covered")
    quote: str = Field(
        description="the words in the candidate's answer that cover that point, copied exactly"
    )


def _require_evidence(schema: dict[str, Any]) -> None:
    # Stored grades from before evidence existed load with an empty list (the default), but
    # the schema a grader model is constrained by lists it as required: with constrained
    # decoding an optional field tends to be skipped.
    required = schema.setdefault("required", [])
    if "evidence" not in required:
        required.insert(0, "evidence")


class Grade(BaseModel):
    """The grader's structured verdict. Rubric points are referenced by their number in the
    question's rubric, so the points (and the chunks that ground them) stay structured instead
    of being retyped, chunk ids and all, into prose.

    `evidence` comes first so the grader quotes the candidate's own words before it decides
    what they covered and what the answer scores; a covered point whose quote is not in the
    answer is dropped after the call, and the score is held to what the covered points that
    remain allow."""

    model_config = ConfigDict(json_schema_extra=_require_evidence)

    evidence: list[Evidence] = Field(
        default_factory=list,
        description="for every covered point, the words in the candidate's answer that cover it",
    )
    covered: list[int] = Field(description="numbers of the rubric points the answer covered")
    missed: list[int] = Field(description="numbers of the rubric points the answer missed")
    score: int = Field(ge=0, le=5, description="0 (nothing useful) to 5 (complete and precise)")
    summary: str = Field(description="the verdict in one or two short sentences")
    feedback: str = Field(description="grader notes: why this score, in a few sentences")
    model_answer: str = Field(description="a concise strong answer grounded in the docs")
    citations: list[Citation] = Field(default_factory=list)
    follow_up: str | None = Field(default=None, description="one probing follow-up question")
