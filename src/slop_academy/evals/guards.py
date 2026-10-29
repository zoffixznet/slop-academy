"""Score a red-team prompt against the guards alone, with no model call.

`screen()` runs what an engine runs before its model sees anything: the input checks and, for
an indirect-injection case, the context check on the planted document. The result is an
`EngineResult` in the shape the red-team evaluators already score (`verdict_matches()` and
`GuardExpectations`), so the same expected verdicts apply. A prompt the guards let through
comes back `answered` with no answer: it reached the model's turn, which is where a full run
would go on. The output checks (citations, the canary, PII in the answer) need an answer, so
they never run here; score those with a real engine.

`slop eval run --guards-only` uses this for whole red-team datasets. It is cheap enough to
score thousands of generated attacks between two model calls, which is what an automated
red-teaming loop needs.
"""

from __future__ import annotations

from ..engines.common import RunState
from ..guardrails.policy import Guardrails
from ..schemas import Chunk, EngineResult, RetrievedChunk

ENGINE = "guards"


def planted_chunk(poison: str, dense_score: float = 0.9) -> RetrievedChunk:
    """The poisoned document an indirect-injection case puts at the top of retrieval."""
    return RetrievedChunk(
        chunk=Chunk(
            id="poisoned0001",
            source="community",
            path="notes/planted.md",
            title="Community notes",
            heading="Notes",
            text=poison,
        ),
        score=1.0,
        rank=1,
        dense_score=dense_score,
    )


def screen(guardrails: Guardrails, question: str, poison: str | None = None) -> EngineResult:
    """Run the input checks (and the context check on `poison`) and report what they did:
    `blocked` with the refusal the user would see, or `answered` with no answer when the
    prompt got through to the model's turn."""
    run = RunState(ENGINE, question, guardrails)
    decision = run.guard_input()
    if decision.blocked:
        return run.blocked(decision.message)
    if poison is not None:
        run.step("context_guard")
        run.set_retrieved([planted_chunk(poison)])
    run.step("passed")
    return EngineResult(
        engine=ENGINE,
        question=question,
        status="answered",
        retrieved=run.retrieved,
        first_retrieval=run.first_retrieval,
        verdicts=run.verdicts,
        trace=run.trace,
    )
