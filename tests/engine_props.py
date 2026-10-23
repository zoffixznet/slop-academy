"""Shared pieces for the property and scenario tests of the LangChain engines (`chain` and
`lc-agent`): a counting fake chat model, scripted replies of every kind a model sends back,
and an oracle for what the engine must make of a script.

Every reply carries its own random token counts, so a test can check the run's usage against
the replies the fake actually handed out.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from hypothesis import HealthCheck, settings
from hypothesis import strategies as st
from langchain_core.messages import AIMessage
from pydantic import Field

from fakes import FakeStructuredChat
from slop_academy.citations import citation_issues, normalise_quote, quote_in_chunk
from slop_academy.guardrails.policy import REFUSAL_NO_CONTEXT
from slop_academy.schemas import Answer, EngineResult, RetrievedChunk

# Questions the fixture corpus answers: each passes the input guard and retrieves chunks
# whose dense score clears the test settings' grounding floor.
QUESTIONS = [
    "How does interrupt and Command resume work in LangGraph?",
    "How do output validators work in PydanticAI?",
    "How do you compose runnables with LCEL in LangChain?",
    "How does reciprocal rank fusion combine dense and sparse retrieval?",
]

STATUSES = {"answered", "refused", "blocked", "error"}

PROPS = settings(
    max_examples=40,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture, HealthCheck.too_slow],
)

# Answer prose that no output check rewrites: no digits (phone and card patterns), no "@"
# (emails), no backticks or tildes (code-fence tidying), no dashes (API-key shapes).
prose = st.text(alphabet="abcdefghijklmnopqrstuvwxyz ABCDEFGHIJ.,;:'", min_size=1, max_size=200)
token_counts = st.tuples(st.integers(0, 4000), st.integers(0, 800))
whitespace = st.sampled_from([" ", "  ", "\n", "\t", " \n "])
unknown_ids = st.text(alphabet="0123456789abcdef", min_size=4, max_size=16).map(
    lambda s: "missing-" + s
)


class CountingChat(FakeStructuredChat):
    """`FakeStructuredChat` that remembers every reply it handed out, in order."""

    handed_out: list = Field(default_factory=list)

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        result = super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)
        self.handed_out.append(result.generations[0].message)
        return result

    @property
    def calls(self) -> int:
        return len(self.handed_out)

    def token_totals(self) -> tuple[int | None, int | None, int | None]:
        """(input, output, peak input) over the replies handed out, the way `Usage` adds
        them up: None when no reply reported a count."""
        metas = [m.usage_metadata for m in self.handed_out if m.usage_metadata]
        if not metas:
            return None, None, None
        peak = max((m["input_tokens"] for m in metas), default=0)
        return (
            sum(m["input_tokens"] for m in metas),
            sum(m["output_tokens"] for m in metas),
            peak or None,
        )


def usage_meta(tokens: tuple[int, int]) -> dict[str, int]:
    return {"input_tokens": tokens[0], "output_tokens": tokens[1], "total_tokens": sum(tokens)}


def kept_chunks(runtime, question: str) -> list[RetrievedChunk]:
    """What the engine keeps from one search: the hits that pass the context guard."""
    kept, _ = runtime.guardrails.check_context(runtime.retriever.search(question))
    return kept


# --- replies ------------------------------------------------------------------------------

# How a single structured reply relates to the retrieved chunks.
VALID_KINDS = ("good", "unknown_id", "bad_quote", "refused")
KINDS = (*VALID_KINDS, "malformed")

MALFORMED = [
    "not json at all",
    "{",
    "[]",
    '{"answer": "x", "citations": []}',
    '{"answer": "x", "citations": "chunk-1", "refused": false}',
    '{"answer": ["x"], "citations": [], "refused": false}',
    '```json\n{"answer": "x"}\n```',
]


@dataclass
class Reply:
    """One scripted structured reply: its kind, the Answer it parses to (None if malformed),
    the raw text, and its token counts."""

    kind: str
    answer: Answer | None
    raw: str
    tokens: tuple[int, int]

    def message(self) -> AIMessage:
        return AIMessage(content=self.raw, usage_metadata=usage_meta(self.tokens))


@st.composite
def verbatim_quote(draw, chunk_text: str) -> str:
    """A run of whole words copied from the chunk, re-spaced with arbitrary whitespace."""
    words = chunk_text.split()
    start = draw(st.integers(0, len(words) - 1))
    # Words with square brackets are left out: the normaliser reads them as markdown link
    # syntax, and quotes cut through a link have their own test in the chain property tests.
    while start < len(words) and _bracketed(words[start]):
        start += 1
    if start == len(words):
        start = next(i for i, w in enumerate(words) if not _bracketed(w))
    end = start + 1
    limit = start + draw(st.integers(1, 12))
    while end < min(limit, len(words)) and not _bracketed(words[end]):
        end += 1
    span = words[start:end]
    gaps = draw(st.lists(whitespace, min_size=len(span), max_size=len(span)))
    return "".join(w + g for w, g in zip(span, gaps, strict=True)).rstrip(" \n\t")


@st.composite
def foreign_quote(draw, chunk_text: str) -> str:
    """A quote that is not in the chunk under any normalisation."""
    word = draw(st.text(alphabet="qxzjv", min_size=6, max_size=10))
    quote = f"{word} {draw(prose)}".strip()
    if quote_in_chunk(quote, chunk_text):
        quote = "qxzjvqxzjv " + quote
    return quote


def _bracketed(word: str) -> bool:
    # Also skips words with nothing left after normalisation ("." or a lone quotation
    # mark): a quote made of those verifies nothing and is rejected on purpose.
    return "[" in word or "]" in word or not normalise_quote(word)


@st.composite
def reply(draw, kept: list[RetrievedChunk], kind: str | None = None) -> Reply:
    kind = kind or draw(st.sampled_from(KINDS))
    tokens = draw(token_counts)
    if kind == "malformed":
        return Reply(kind, None, draw(st.sampled_from(MALFORMED)), tokens)
    text = draw(prose)
    if kind == "refused":
        answer = Answer(answer=text, citations=[], refused=True)
    else:
        picks = draw(st.lists(st.sampled_from(kept), min_size=1, max_size=3))
        citations = [
            {"chunk_id": r.chunk.id, "quote": draw(verbatim_quote(r.chunk.text))} for r in picks
        ]
        if kind == "unknown_id":
            at = draw(st.integers(0, len(citations)))
            citations.insert(at, {"chunk_id": draw(unknown_ids), "quote": draw(prose)})
        elif kind == "bad_quote":
            at = draw(st.integers(0, len(citations) - 1))
            chunk_text = next(r.chunk.text for r in kept if r.chunk.id == citations[at]["chunk_id"])
            citations[at]["quote"] = draw(foreign_quote(chunk_text))
        answer = Answer.model_validate({"answer": text, "citations": citations, "refused": False})
    return Reply(kind, answer, answer.model_dump_json(), tokens)


# --- the oracle -----------------------------------------------------------------------------


@dataclass
class Expected:
    calls: int  # structured replies consumed
    status: str
    kept: Reply | None  # the reply whose answer reaches the output guard


def expected_outcome(kinds: list[Reply], retries: int) -> Expected:
    """What a guarded run with a bounded retry must make of a sequence of structured replies:
    stop at the first reply that needs no retry, otherwise use the last schema-valid reply,
    otherwise fail with a schema error."""
    last_valid: Reply | None = None
    for i, r in enumerate(kinds[: retries + 1]):
        if r.kind == "malformed":
            continue
        last_valid = r
        if r.kind in ("good", "refused"):
            return Expected(i + 1, "answered" if r.kind == "good" else "refused", r)
    calls = min(len(kinds), retries + 1)
    if last_valid is None:
        return Expected(calls, "error", None)
    # Unknown ids block at the output guard (a refusal); bad quotes are dropped with a warning.
    status = "refused" if last_valid.kind == "unknown_id" else "answered"
    return Expected(calls, status, last_valid)


def check_final_answer(result: EngineResult, expected: Expected) -> None:
    """The answer the engine hands back for the reply the oracle says reaches the guard."""
    assert result.status == expected.status, (result.status, result.error, result.trace)
    if expected.kept is None:
        assert result.answer is None
        assert result.error and "failed validation" in result.error
        assert any(v.check == "schema" and v.status == "block" for v in result.verdicts)
        return
    sent = expected.kept.answer
    if expected.kept.kind in ("good", "refused"):
        assert result.answer == sent  # passes through untouched
        return
    cite = next(v for v in result.verdicts if v.check == "citations")
    if expected.kept.kind == "unknown_id":
        assert cite.status == "block"
        assert result.answer == Answer(answer=REFUSAL_NO_CONTEXT, citations=[], refused=True)
    else:  # bad_quote: same citations, only the unverifiable quotes blanked
        assert cite.status == "warn"
        assert result.answer.answer == sent.answer
        assert [c.chunk_id for c in result.answer.citations] == [c.chunk_id for c in sent.citations]
        for got, orig in zip(result.answer.citations, sent.citations, strict=True):
            assert got.quote in ("", orig.quote)


# --- the Engine contract --------------------------------------------------------------------


def check_contract(result: Any, engine: str, question: str, retries: int, calls: int) -> None:
    """What every `Engine.answer()` result must satisfy, whatever the question and replies."""
    assert isinstance(result, EngineResult)
    assert result.engine == engine and result.question == question
    assert result.status in STATUSES
    usage = result.usage
    assert math.isfinite(usage.latency_s) and usage.latency_s >= 0
    assert usage.llm_calls == calls
    assert 0 <= usage.retries <= retries
    assert usage.tool_calls >= 0
    assert result.model  # filled from the settings when the engine leaves it empty
    assert not result.cache_hit
    # The input guard always runs first and always leaves its verdicts.
    assert result.verdicts and result.verdicts[0].stage == "input"
    assert result.trace and result.trace[0] == "input_guard"
    if result.status == "error":
        assert result.answer is None and result.error
        return
    assert result.answer is not None and result.error is None
    if result.status == "answered":
        assert not result.answer.refused and result.answer.citations
        # Every id was retrieved and every quote is verbatim, except the ones the output guard
        # blanked: an empty quote verifies nothing, so those still read as bad quotes.
        issues = citation_issues(result.answer, result.retrieved)
        blanked = {c.chunk_id for c in result.answer.citations if not c.quote}
        assert all(i.kind == "bad_quote" and i.chunk_id in blanked for i in issues)
        assert {v.check for v in result.verdicts if v.stage == "output"} >= {
            "schema",
            "prompt_leak",
            "citations",
            "grounding",
            "pii",
        }
        assert all(v.status != "block" for v in result.verdicts if v.stage in ("output", "input"))
    else:
        assert result.answer.refused
    if result.status == "blocked" and result.trace == ["input_guard"]:
        assert usage.llm_calls == 0
        assert any(v.status == "block" for v in result.verdicts if v.stage == "input")
