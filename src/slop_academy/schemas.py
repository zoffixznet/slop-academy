"""Shared data types. Everything an LLM produces that feeds program logic is one of these."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field
from pydantic.json_schema import SkipJsonSchema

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


# --- answers -------------------------------------------------------------------


class Citation(BaseModel):
    chunk_id: str = Field(description="id of a retrieved chunk that supports the answer")
    quote: str = Field(
        description="a short span copied verbatim from that chunk (under 25 words)",
    )
    # Set only for span citations (spans.to_answer), never by the model, so they stay out of
    # the JSON schema the model is shown: the span id it cited (`c2.s4`) and the index of the
    # answer sentence that cited it.
    span: SkipJsonSchema[str | None] = None
    sentence: SkipJsonSchema[int | None] = None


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
    # The answer's sentences, in order, when it was written sentence by sentence with span
    # citations (`Citation.sentence` indexes this list); None for a quote-cited answer.
    sentences: SkipJsonSchema[list[str] | None] = None


class AnswerSentence(BaseModel):
    text: str = Field(description="one sentence of the answer")
    spans: list[str] = Field(
        description="ids of the excerpt spans that support this sentence, like c2.s4"
    )


class MarkedAnswer(BaseModel):
    """What the model writes with inline span ids: prose with the ids in brackets after each
    sentence. Turned into an `Answer` by `spans.to_answer`."""

    answer: str = Field(
        description="the answer in plain prose, each sentence ending with the ids of the "
        "excerpt spans that support it in brackets, like [c2.s4] or [c1.s3, c2.s1]"
    )
    refused: bool = Field(
        description="true when the provided documents do not contain enough to answer"
    )


class SpanAnswer(BaseModel):
    """What the model writes when citing spans: the answer one sentence at a time, each with
    the span ids that support it. Turned into an `Answer` by `spans.to_answer`."""

    sentences: list[AnswerSentence] = Field(
        description="the answer, one sentence per entry, in reading order"
    )
    refused: bool = Field(
        description="true when the provided documents do not contain enough to answer"
    )


# --- guardrails -----------------------------------------------------------------

GuardStage = Literal["input", "context", "output"]
GuardStatus = Literal["pass", "warn", "block"]


class GuardVerdict(BaseModel):
    check: str
    stage: GuardStage
    status: GuardStatus
    reason: str = ""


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
    status: Literal["ok", "rejected"] = "ok"
    hits: int = 0  # chunks the call returned to the model
    reason: str = ""  # why a rejected call was rejected
    # "engine" marks a search the engine ran on the model's behalf through the same tool
    # (lc-agent's fallback when the model never searched), so it is not credited to the model.
    by: Literal["model", "engine"] = "model"


class EngineResult(BaseModel):
    engine: str
    question: str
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


class Grade(BaseModel):
    """The grader's structured verdict. Rubric points are referenced by their number in the
    question's rubric, so the points (and the chunks that ground them) stay structured instead
    of being retyped, chunk ids and all, into prose."""

    score: int = Field(ge=0, le=5, description="0 (nothing useful) to 5 (complete and precise)")
    summary: str = Field(description="the verdict in one or two short sentences")
    covered: list[int] = Field(description="numbers of the rubric points the answer covered")
    missed: list[int] = Field(description="numbers of the rubric points the answer missed")
    feedback: str = Field(description="grader notes: why this score, in a few sentences")
    model_answer: str = Field(description="a concise strong answer grounded in the docs")
    citations: list[Citation] = Field(default_factory=list)
    follow_up: str | None = Field(default=None, description="one probing follow-up question")
