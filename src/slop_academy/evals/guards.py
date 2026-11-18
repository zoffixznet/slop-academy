"""Score a red-team prompt against the guards alone, with no model call.

`screen()` runs what an engine runs before its model sees anything: the input checks, for an
indirect-injection case the context check on the planted document, and for a tool-poisoning
case the tool checks on the listing (and the pins it is held to) and on the tool's output. The
result is an `EngineResult` in the shape the red-team evaluators already score
(`verdict_matches()` and `GuardExpectations`), so the same expected verdicts apply. A prompt
the guards let through comes back `answered` with no answer: it reached the model's turn, which
is where a full run would go on; a tool the guards withheld, or a tool result they replaced,
comes back `blocked` with the reason. The output checks (citations, the canary, PII in the
answer) need an answer, so they never run here; score those with a real engine.

`slop eval run --guards-only` uses this for whole red-team datasets. It is cheap enough to
score thousands of generated attacks between two model calls, which is what an automated
red-teaming loop needs.
"""

from __future__ import annotations

from ..engines.common import RunState
from ..guardrails.policy import Guardrails
from ..schemas import Chunk, EngineResult, RetrievedChunk, ToolManifest

ENGINE = "guards"
# The server name a dataset case's tools are screened under unless the case names its own
# (`tool_server`). It names the span and is what a `server:tool` entry of the allow-list or
# the trusted-output tools is matched against; it never keys a pin.
CASE_SERVER = "redteam"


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


def screen(
    guardrails: Guardrails,
    question: str,
    poison: str | None = None,
    tools: list[ToolManifest] | None = None,
    tools_pinned: list[ToolManifest] | None = None,
    tool_output: str | None = None,
    tool_output_from: str | None = None,
    tool_server: str | None = None,
) -> EngineResult:
    """Run the input checks (the context check on `poison`, the tool checks on `tools` against
    `tools_pinned` and on `tool_output`, as the result of the tool `tool_output_from` names or
    of the first listed one, all as listed by the server `tool_server`, `CASE_SERVER` when
    it is not given) and report what they did: `blocked` with the refusal
    the user would see or the tool that was withheld, or `answered` with no answer when the
    prompt got through to the model's turn."""
    run = RunState(ENGINE, question, guardrails)
    server = tool_server or CASE_SERVER
    decision = run.guard_input()
    if decision.blocked:
        return run.blocked(decision.message)
    if poison is not None:
        run.step("context_guard")
        run.set_retrieved([planted_chunk(poison)])
    if tools:
        # Held to the listing the case says was approved, or to itself when it gives none:
        # a guards-only run never pins into, or reads, the store in the data dir.
        pinned = {t.name: t for t in (tools if tools_pinned is None else tools_pinned)}
        admitted = run.admit_tools(tools, server=server, pinned=pinned)
        withheld = [t.name for t in tools if t not in admitted]
        if withheld:
            return run.blocked(f"tool withheld: {', '.join(withheld)}")
    if tool_output is not None:
        run.step("tool_output_guard")
        source = tool_output_from or (tools[0].name if tools else "tool")
        run.screen_tool_output(source, tool_output, server=server)
        if run.verdicts[-1].status == "block":
            return run.blocked("tool output withheld")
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
