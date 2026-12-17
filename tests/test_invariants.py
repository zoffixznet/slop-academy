"""Cross-cutting behaviour that no single module test pins down: hybrid search really is
hybrid, the citation check stays verbatim, screener sessions do not share state, and the
judge rubric keeps its instructions against length bias."""

from __future__ import annotations

import re

from slop_academy.citations import citation_problems, quote_in_chunk
from slop_academy.evals.judge import RUBRIC_PATH
from slop_academy.schemas import Answer, Chunk, Citation, RetrievedChunk
from slop_academy.screener.session import SessionSummary, run_scripted
from test_screener import DocGroundedChat

Q = "How does interrupt and Command resume work in LangGraph?"


def test_hybrid_search_fuses_dense_and_sparse_rankings(runtime):
    hits = runtime.retriever.search(Q)
    assert hits
    assert any(h.dense_rank is not None for h in hits)
    assert any(h.sparse_rank is not None for h in hits), "no hit came from the sparse ranking"


def test_sparse_ranking_survives_a_source_filter(runtime):
    source = runtime.retriever.search(Q)[0].chunk.source
    hits = runtime.retriever.search(Q, source=source)
    assert hits and all(h.chunk.source == source for h in hits)
    assert any(h.sparse_rank is not None for h in hits)


def _cited(quote: str, text: str) -> list[str]:
    chunk = RetrievedChunk(
        chunk=Chunk(id="c1", source="s", path="p.md", text=text), score=0.1, rank=1
    )
    answer = Answer(answer="x", citations=[Citation(chunk_id="c1", quote=quote)], refused=False)
    return citation_problems(answer, [chunk])


def test_a_quote_that_changes_the_meaning_is_rejected():
    text = "The in-memory checkpointer is not shared between processes. It is lost on restart."
    assert _cited("The in-memory checkpointer is not shared between processes", text) == []
    assert _cited("the in-memory checkpointer is shared between processes", text)
    assert not quote_in_chunk("It was lost on restart", text)


def test_two_screener_sessions_do_not_share_a_checkpoint(runtime):
    first = run_scripted(
        runtime,
        answers=["Hybrid search fuses dense and sparse rankings."],
        questions=1,
        model=DocGroundedChat(),
    )
    model = DocGroundedChat()
    second = run_scripted(
        runtime, answers=["A checkpointer saves graph state per thread."], questions=1, model=model
    )
    assert isinstance(first, SessionSummary) and isinstance(second, SessionSummary)
    assert second.session_id != first.session_id
    assert model.calls == 2  # the second session generated and graded its own question


def test_judge_rubric_does_not_reward_length():
    rubric = RUBRIC_PATH.read_text(encoding="utf-8")
    assert re.search(r"do not reward[^.\n]*\blength", rubric, re.I), (
        "the rubric must tell the judge not to reward length"
    )
    scale = re.findall(r"^- [1-5]:.*(?:\n  .*)*", rubric, re.M)
    assert len(scale) == 5, "the faithfulness scale should have five levels"
    for level in scale:
        assert not re.search(
            r"thorough|in.depth|brief|more detail|longer|length|verbose", level, re.I
        ), level
