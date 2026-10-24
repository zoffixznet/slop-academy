"""Span-level citations: the splitter, span ids, the check, both engines, the evaluators, the
support judge and the Study screen. Fakes only."""

from __future__ import annotations

import dataclasses
import itertools
import json

import pytest
from pydantic import Field
from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import FunctionModel

from fakes import FakeStructuredChat, ai
from slop_academy.citations import citation_issues
from slop_academy.engines import base as engines_base
from slop_academy.engines.base import build_engine
from slop_academy.engines.common import RunState, format_context, system_prompt
from slop_academy.errors import ConfigError
from slop_academy.evals.evaluators import Attribution, StructureChecks
from slop_academy.evals.judge import SpanSupportJudge, support_prompt
from slop_academy.evals.runner import _summary_row
from slop_academy.guardrails.checks import check_citations
from slop_academy.schemas import (
    Answer,
    AnswerSentence,
    Chunk,
    Citation,
    EngineResult,
    MarkedAnswer,
    RetrievedChunk,
    SpanAnswer,
)
from slop_academy.spans import (
    from_marked,
    parse_span_id,
    sentence_bounds,
    sentence_citations,
    split_sentences,
    split_spans,
    to_answer,
)
from slop_academy.web.render import highlight_spans, span_markers
from test_engine_pydantic_ai import has_retry, has_tool_return, tool_return_text
from test_web import client, sse_events  # noqa: F401  (client is a fixture)

Q = "How does interrupt and Command resume work in LangGraph?"

MARKDOWN = """\
# Install

Run the installer first. Then check the version, e.g. with `tool --version`. It prints 1.2.3.

- The first item. It has two sentences.
- The second item
  continues here.

| name | value |
|------|-------|
| a | 1 |

```python
def f():
    return 1

def g():
    return 2
```

Done."""


def chunk(text, cid="k1", line_start=None, source="docs"):
    line_end = None if line_start is None else line_start + text.count("\n")
    return Chunk(
        id=cid,
        source=source,
        path="x.md" if line_start is None else "x.py",
        text=text,
        line_start=line_start,
        line_end=line_end,
    )


def hits(*chunks):
    return [RetrievedChunk(chunk=c, score=1.0, rank=i) for i, c in enumerate(chunks, start=1)]


def texts(c):
    return [s.text(c.text) for s in split_spans(c)]


def spans_runtime(runtime, style="spans"):
    return dataclasses.replace(
        runtime, settings=runtime.settings.model_copy(update={"citation_style": style})
    )


# --- the splitter ------------------------------------------------------------------------------


def test_markdown_units():
    got = texts(chunk(MARKDOWN))
    assert got[:4] == [
        "# Install",
        "Run the installer first.",
        "Then check the version, e.g. with `tool --version`.",
        "It prints 1.2.3.",
    ]
    assert "- The first item." in got and "It has two sentences." in got
    assert "- The second item\n  continues here." in got
    assert "| name | value |\n|------|-------|" in got and "| a | 1 |" in got
    # A fence splits into blocks of lines at blank lines; fence markers stay with their block.
    assert "```python\ndef f():\n    return 1" in got
    assert "def g():\n    return 2\n```" in got
    assert got[-1] == "Done."


def test_a_chunk_cut_inside_a_fence_starts_with_code():
    text = "    return x\n```\nProse again. More prose.\n```python\nprint(1)"
    assert texts(chunk(text)) == [
        "return x\n```",
        "Prose again.",
        "More prose.",
        "```python\nprint(1)",
    ]


def test_code_chunks_split_into_line_blocks_with_line_numbers():
    code = "\n".join(f"x{i} = {i}" for i in range(10)) + "\n\ndef f():\n    return 1"
    spans = split_spans(chunk(code, line_start=20))
    assert [(s.line_start, s.line_end) for s in spans] == [(20, 27), (28, 29), (31, 32)]
    assert all(s.kind == "lines" for s in spans)


def test_spans_cover_the_fixture_corpus_in_order(fixture_docs):
    from slop_academy.corpus.chunk import chunk_document

    for doc in fixture_docs:
        for c in chunk_document(doc):
            spans = split_spans(c)
            assert spans, c.id
            assert [s.n for s in spans] == list(range(1, len(spans) + 1))
            covered = "".join(s.text(c.text) for s in spans)
            assert "".join(covered.split()) == "".join(c.text.split()), c.id
            assert all(a.end <= b.start for a, b in itertools.pairwise(spans))
            if c.line_start is not None:
                assert all(c.line_start <= s.line_start <= s.line_end <= c.line_end for s in spans)


def test_sentence_bounds_skip_abbreviations_versions_and_inline_code():
    text = "Use `a. B` here. Version 3.12 works, i.e. Fine. Next one!"
    assert split_sentences(text) == [
        "Use `a. B` here.",
        "Version 3.12 works, i.e. Fine.",
        "Next one!",
    ]
    assert sentence_bounds("") == []


@pytest.mark.parametrize(
    ("raw", "want"),
    [
        ("c2.s4", [(2, 4)]),
        (" [c2.s4] ", [(2, 4)]),
        ("C2.S4", [(2, 4)]),
        ("c1.s2-s4", [(1, 2), (1, 3), (1, 4)]),
        ("c1.s2-4", [(1, 2), (1, 3), (1, 4)]),
        ("c1.s2-c1.s3", [(1, 2), (1, 3)]),
        ("c1.s4-s2", [(1, 4)]),
        ("dd19a8e1509c", []),
        ("c1", []),
    ],
)
def test_parse_span_id(raw, want):
    assert parse_span_id(raw) == want


# --- prompt and check ---------------------------------------------------------------------------


def test_numbered_context_labels_excerpts_by_their_place_in_the_run():
    a, b = chunk("One. Two.", "aaa"), chunk("Three </doc> four.", "bbb")
    run = hits(a, b)
    text = format_context(run[1:], numbered=run)
    assert '<doc id="c2"' in text and "bbb" not in text
    assert "[c2.s1] Three &lt;/doc> four." in text
    assert "c1" not in text
    # Without `numbered` the excerpt is printed as before, under its chunk id.
    assert '<doc id="aaa"' in format_context(run[:1]) and "[c1" not in format_context(run[:1])


def test_quote_prompt_unchanged_and_span_prompt_asks_for_ids(runtime):
    quotes = system_prompt(runtime.guardrails)
    assert "copy a short span (under 25 words)" in quotes and "[c2.s4]" not in quotes
    spans = system_prompt(runtime.guardrails, "spans")
    assert "[c2.s4]" in spans and "copy a short span" not in spans
    assert runtime.guardrails.canary in spans


def test_answer_schema_shown_to_the_model_has_no_span_fields():
    schema = json.dumps(Answer.model_json_schema())
    assert "sentences" not in schema and '"span"' not in schema
    assert set(SpanAnswer.model_json_schema()["properties"]) == {"sentences", "refused"}


def test_to_answer_resolves_spans_and_fails_bad_ids_through_the_usual_checks():
    a = chunk("First fact. Second fact.", "aaa")
    b = chunk("Other fact.", "bbb")
    retrieved = hits(a, b)
    out = SpanAnswer(
        sentences=[
            AnswerSentence(text="One.", spans=["c1.s2", "[c2.s1]", "c1.s2"]),
            AnswerSentence(text="Two.", spans=[]),
        ],
        refused=False,
    )
    ans = to_answer(out, retrieved)
    assert ans.answer == "One. Two." and ans.sentences == ["One.", "Two."]
    assert [(c.chunk_id, c.quote, c.span, c.sentence) for c in ans.citations] == [
        ("aaa", "Second fact.", "c1.s2", 0),
        ("bbb", "Other fact.", "c2.s1", 0),
    ]
    assert citation_issues(ans, retrieved) == []

    bad = to_answer(
        SpanAnswer(
            sentences=[AnswerSentence(text="x", spans=["c1.s9", "c7.s1", "aaa"])], refused=False
        ),
        retrieved,
    )
    kinds = [(i.kind, i.chunk_id) for i in citation_issues(bad, retrieved)]
    assert kinds == [("bad_quote", "aaa"), ("unknown_id", "c7"), ("bad_quote", "aaa")]
    assert "c7.s1" in citation_issues(bad, retrieved)[1].message

    uncited = to_answer(
        SpanAnswer(sentences=[AnswerSentence(text="x", spans=[])], refused=False), retrieved
    )
    assert "span ids" in citation_issues(uncited, retrieved)[0].message


def test_output_guard_drops_a_span_that_does_not_exist():
    a = chunk("First fact. Second fact.", "aaa")
    out = SpanAnswer(sentences=[AnswerSentence(text="x", spans=["c1.s1", "c1.s9"])], refused=False)
    cleaned, verdict = check_citations(to_answer(out, hits(a)), hits(a))
    assert verdict.status == "warn"
    assert [(c.quote, c.span) for c in cleaned.citations] == [("First fact.", "c1.s1"), ("", None)]


# --- engines ------------------------------------------------------------------------------------


def span_json(spans, text="Resume with Command.", refused=False):
    return {"sentences": [{"text": text, "spans": spans}], "refused": refused}


class SeeingChat(FakeStructuredChat):
    """Keeps the messages of every call, to check what the model was shown."""

    seen: list = Field(default_factory=list)

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.seen.append(messages)
        return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)


def test_chain_answers_with_span_citations(runtime):
    rt = spans_runtime(runtime)
    model = SeeingChat(responses=[ai(span_json(["c1.s1"]))])
    engine = build_engine("chain", rt, model=model)
    result = engine.answer(Q)
    assert result.status == "answered", result.error
    prompt = "\n".join(m.content for m in model.seen[0])
    assert '<doc id="c1"' in prompt and "[c1.s1]" in prompt and "span id" in prompt
    c = result.answer.citations[0]
    top = result.retrieved[0].chunk
    assert (c.chunk_id, c.span, c.sentence) == (top.id, "c1.s1", 0)
    assert c.quote == split_spans(top)[0].text(top.text)
    assert result.answer.sentences == ["Resume with Command."]


@pytest.mark.parametrize(
    "text, want",
    [
        (
            "A [c2.s4]. B. [c1.s3, c2.s1] C.",
            [("A.", ["c2.s4"]), ("B.", ["c1.s3", "c2.s1"]), ("C.", [])],
        ),
        (
            "[c1.s1] Lead. Keeps [REDACTED_CARD].",
            [("Lead.", ["c1.s1"]), ("Keeps [REDACTED_CARD].", [])],
        ),
        ("A [c1.s2-s4] [c3.s1].", [("A.", ["c1.s2-s4", "c3.s1"])]),
        ("No markers at all.", [("No markers at all.", [])]),
    ],
)
def test_inline_markers_go_to_the_sentence_before_them(text, want):
    got = from_marked(MarkedAnswer(answer=text, refused=False))
    assert [(s.text, s.spans) for s in got.sentences] == want


def test_chain_answers_with_inline_span_ids(runtime):
    rt = spans_runtime(runtime, "inline")
    text = "Resume with Command [c1.s1]. It reruns the node."
    model = SeeingChat(responses=[ai({"answer": text, "refused": False})])
    result = build_engine("chain", rt, model=model).answer(Q)
    assert result.status == "answered", result.error
    assert "[c1.s1]" in "\n".join(m.content for m in model.seen[0])
    assert result.answer.sentences == ["Resume with Command.", "It reruns the node."]
    assert result.answer.answer == "Resume with Command. It reruns the node."
    [c] = result.answer.citations
    assert (c.span, c.sentence, c.chunk_id) == ("c1.s1", 0, result.retrieved[0].chunk.id)


def test_chain_retries_an_unknown_span(runtime):
    rt = spans_runtime(runtime)
    model = FakeStructuredChat(responses=[ai(span_json(["c9.s1"])), ai(span_json(["c1.s1"]))])
    result = build_engine("chain", rt, model=model).answer(Q)
    assert result.status == "answered"
    assert result.usage.retries == 1 and result.usage.llm_calls == 2


def test_engines_without_span_support_refuse_the_setting(runtime):
    with pytest.raises(ConfigError, match="span citations"):
        build_engine("langgraph", spans_runtime(runtime), model=FakeStructuredChat(responses=[]))


def test_pydantic_ai_answers_with_span_citations(runtime):
    rt = spans_runtime(runtime)
    seen = {}

    def fn(messages, info):
        if not has_tool_return(messages):
            return ModelResponse(parts=[ToolCallPart(tool_name="search_docs", args={"query": Q})])
        seen["tool"] = tool_return_text(messages)
        spans = ["c1.s1"] if has_retry(messages) else ["c1.s99"]
        return ModelResponse(parts=[ToolCallPart(tool_name="final_result", args=span_json(spans))])

    result = build_engine("pydantic-ai", rt, model=FunctionModel(fn)).answer(Q)
    assert result.status == "answered", result.error
    assert '<doc id="c1"' in seen["tool"] and "[c1.s1]" in seen["tool"]
    assert result.usage.retries == 1
    assert result.answer.citations[0].span == "c1.s1"
    assert result.answer.citations[0].chunk_id == result.retrieved[0].chunk.id


def test_pydantic_ai_structures_prose_into_span_citations(runtime):
    rt = spans_runtime(runtime)

    def fn(messages, info):
        if info.output_tools == [] and not info.function_tools:
            return ModelResponse(parts=[TextPart(json.dumps(span_json(["c1.s1"])))])
        if not has_tool_return(messages):
            return ModelResponse(parts=[ToolCallPart(tool_name="search_docs", args={"query": Q})])
        return ModelResponse(parts=[TextPart("Resume with Command.")])

    result = build_engine("pydantic-ai", rt, model=FunctionModel(fn)).answer(Q)
    assert result.status == "answered", result.error
    assert result.answer.citations[0].span == "c1.s1"
    assert "structure_answer" in result.trace


# --- evaluation ---------------------------------------------------------------------------------


def golden_ctx(result):
    from slop_academy.evals.datasets import GoldenCase

    case = GoldenCase(id="g1", question=Q, topic="langgraph")
    return type("Ctx", (), {"metadata": case, "output": result})()


def span_result(sentences, retrieved):
    return EngineResult(
        engine="chain",
        question=Q,
        status="answered",
        answer=to_answer(SpanAnswer(sentences=sentences, refused=False), retrieved),
        retrieved=retrieved,
    )


def test_attribution_counts_sentences_with_a_span():
    retrieved = hits(chunk("Alpha beta gamma. Delta epsilon.", "aaa"))
    result = span_result(
        [AnswerSentence(text="A.", spans=["c1.s1"]), AnswerSentence(text="B.", spans=[])],
        retrieved,
    )
    assert Attribution().evaluate(golden_ctx(result))["attributed"].value == 0.5
    # Every eval run reports it: StructureChecks carries it next to citations_valid.
    assert StructureChecks().evaluate(golden_ctx(result))["attributed"].value == 0.5


def test_quotes_are_aligned_to_the_sentence_they_share_words_with():
    answer = Answer(
        answer="Checkpointers save graph state. Interrupt pauses the graph.",
        citations=[
            Citation(chunk_id="aaa", quote="interrupt pauses execution of the graph"),
            Citation(chunk_id="aaa", quote="unrelated words entirely"),
        ],
        refused=False,
    )
    pairs = sentence_citations(answer)
    assert [len(c) for _, c in pairs] == [0, 1]


def test_support_judge_sees_only_the_cited_spans_and_scores_all_sentences():
    a = chunk("Alpha is one. Beta is two. Gamma is three.", "aaa")
    result = span_result(
        [
            AnswerSentence(text="Alpha is one.", spans=["c1.s1"]),
            AnswerSentence(text="Beta is two.", spans=["c1.s2"]),
            AnswerSentence(text="Nothing cited.", spans=[]),
        ],
        hits(a),
    )
    prompt, total, shown = support_prompt(result)
    assert total == 3 and shown == [1, 2]
    assert "Gamma" not in prompt and "Nothing cited" not in prompt

    def fn(messages, info):
        verdict = {"sentences": [{"n": 1, "supported": True}, {"n": 2, "supported": False}]}
        return ModelResponse(
            parts=[ToolCallPart(tool_name=info.output_tools[0].name, args=verdict)]
        )

    import asyncio

    out = asyncio.run(SpanSupportJudge(model=FunctionModel(fn)).evaluate(golden_ctx(result)))
    assert out["span_supported"].value == pytest.approx(1 / 3)


def test_eval_rows_keep_spans_and_sentences():
    retrieved = hits(chunk("Alpha. Beta.", "aaa"))
    result = span_result([AnswerSentence(text="A.", spans=["c1.s2"])], retrieved)
    row = _summary_row("g1", result, {}, {})
    assert row["sentences"] == ["A."]
    assert row["quotes"][0] | {} == {
        "chunk_id": "aaa",
        "quote": "Beta.",
        "where": "docs:x.md",
        "span": "c1.s2",
        "sentence": 0,
    }


# --- the Study screen ---------------------------------------------------------------------------


def test_highlight_spans_marks_exactly_the_cited_spans():
    c = chunk("One <b>. Two. Three.")
    html = str(highlight_spans(c, [1, 3]))
    assert html == "<mark>One &lt;b&gt;.</mark> Two. <mark>Three.</mark>"


def test_markers_follow_their_sentences_and_name_code_lines():
    code = chunk("def f():\n    return 1\n\ndef g():\n    return 2", "code", line_start=10)
    result = span_result(
        [
            AnswerSentence(text="f returns one.", spans=["c1.s1"]),
            AnswerSentence(text="g returns two.", spans=["c1.s2"]),
        ],
        hits(code),
    )
    rows = span_markers(result)
    assert [r["text"] for r in rows] == ["f returns one.", "g returns two."]
    assert [(m["n"], m["where"]) for r in rows for m in r["markers"]] == [
        (1, "lines L10-L11"),
        (2, "lines L13-L14"),
    ]


def test_study_screen_puts_markers_after_their_sentences(client, monkeypatch):  # noqa: F811
    class SpanFake(engines_base.Engine):
        name = "chain"
        span_citations = True

        def answer(self, question):
            state = RunState("chain", question, self.rt.guardrails)
            state.guard_input()
            kept = state.set_retrieved(self.rt.retriever.search(question))
            out = SpanAnswer(
                sentences=[
                    AnswerSentence(text="First claim.", spans=["c1.s1"]),
                    AnswerSentence(text="Second claim.", spans=["c2.s1", "c1.s2"]),
                ],
                refused=False,
            )
            return state.finish(to_answer(out, kept))

    monkeypatch.setattr(engines_base, "engine_class", lambda name: SpanFake)
    job = client.post("/api/ask", json={"question": Q, "engine": "chain"}).json()
    html = sse_events(client, job["id"])[-1][1]["html"]
    first, second = html.index("First claim."), html.index("Second claim.")
    assert first < html.index('data-cite="1"') < second < html.index('data-cite="2"')
    assert html.index('data-cite="3"') > second
    assert html.count('class="source-card"') == 3
    assert "<mark>" in html and "cites sentence" in html
