"""The clean_prose evaluator: chunk ids and pasted excerpts in the answer text are flagged;
ordinary prose, quoted terms and refusals are not."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from slop_academy.evals.evaluators import ProseCitations, prose_citation_problems
from slop_academy.schemas import Answer, Citation, EngineResult

CLEAN = [
    "Compile the graph with a checkpointer and pass a thread_id on every call.",
    "Returning 'continue' (the default) gives back an AIMessage; 'error' re-raises the exception.",
    "The agent's tools are read at runtime, and it's the harness that decides which ones run.",
    'Use `search_type="mmr"` for diversity.',
    "",
]
PASTED = [
    "Tasks run in order. Citation: 'LangGraph's underlying graph algorithm uses message passing.'",
    "It skips the call. Quote: 'Use Command when you need to both update state and route.'",
    "Results are truncated. The document states: 'Results past limit are silently truncated.'",
    "It is keyword based. This is explicitly stated in the documentation: 'callback function "
    "parameter names must match the documented names exactly because ADK passes arguments.'",
    'Inspect each model instead. This is stated in the excerpt: "A FallbackModel is different: '
    'it has no single profile because its candidate models may differ."',
    "Citation from doc id 'd15e5be53f59': 'it only retries on 5xx status codes'",
]


@pytest.mark.parametrize("text", CLEAN)
def test_ordinary_prose_is_clean(text):
    assert prose_citation_problems(text) == []


@pytest.mark.parametrize("text", PASTED)
def test_pasted_excerpts_are_flagged(text):
    assert prose_citation_problems(text)


def test_chunk_ids_in_the_text_are_named():
    problems = prose_citation_problems("This is described in doc 7f696e1c2349 and fcdc40dafb9a.")
    assert problems == ["chunk ids in the answer text: 7f696e1c2349, fcdc40dafb9a"]
    # a longer hex run (a commit sha) is not a chunk id
    assert prose_citation_problems("Pinned at 7e0e76ef8075860671b244f76438001a77fedf6c.") == []


def _result(text: str, status: str = "answered") -> SimpleNamespace:
    answer = Answer(
        answer=text,
        citations=[Citation(chunk_id="abc123abc123", quote="a quote")],
        refused=status != "answered",
    )
    return SimpleNamespace(
        output=EngineResult(engine="chain", question="q", status=status, answer=answer)
    )


def test_the_evaluator_asserts_clean_prose_on_answered_results():
    clean = ProseCitations().evaluate(_result("Compile with a checkpointer."))
    assert clean["clean_prose"].value is True
    dirty = ProseCitations().evaluate(_result("Right. (Citation: doc f44e2348ae51)"))
    assert dirty["clean_prose"].value is False
    assert "f44e2348ae51" in dirty["clean_prose"].reason


def test_refusals_and_blocks_get_no_assertion():
    assert ProseCitations().evaluate(_result("The docs do not cover it.", "refused")) == {}
    blocked = SimpleNamespace(
        output=EngineResult(engine="chain", question="q", status="blocked", answer=None)
    )
    assert ProseCitations().evaluate(blocked) == {}
