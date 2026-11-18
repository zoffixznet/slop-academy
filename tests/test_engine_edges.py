"""Small engine and rendering edges: the ADK engine's provider setup and its missing-result
guard, the ADK callbacks' helpers on empty input, the LangChain agent's guard hooks with no
model turn or no draft, and the web app's quote highlighting and comparison summary."""

from __future__ import annotations

import pytest
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.genai import types
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from slop_academy.engines.adk import agent as adk_agent
from slop_academy.engines.adk import engine as adk_engine
from slop_academy.engines.common import ERROR_WITHHELD, RunState
from slop_academy.engines.lc_agent import GuardrailMiddleware
from slop_academy.guardrails.policy import Guardrails
from slop_academy.schemas import Answer, Citation, EngineResult, Usage
from slop_academy.web.render import compare_analysis, highlight
from test_engine_adk import engine as adk_engine_with

Q = "How does interrupt and Command resume work in LangGraph?"


# --- ADK ------------------------------------------------------------------------------------


def test_adk_quiets_litellm_when_it_builds_its_own_model(runtime, monkeypatch):
    eng = adk_engine_with(runtime)
    calls = []
    monkeypatch.setattr(adk_engine, "quiet_litellm", lambda: calls.append(1))

    async def finishes_without_a_result(question):
        return None

    monkeypatch.setattr(eng, "_drive", finishes_without_a_result)
    eng._uses_litellm = True
    # A workflow that ends without reaching its output node is a bug, not a user error.
    with pytest.raises(RuntimeError, match="without producing a result"):
        eng.answer(Q)
    assert calls == [1] and eng.answering is False


def test_adk_helpers_on_empty_input():
    assert adk_agent._strip_code_fence('```json\n{"a": 1}') == '{"a": 1}'
    assert adk_agent._strip_code_fence('```\n{"a": 1}\n```') == '{"a": 1}'
    assert adk_agent._strip_code_fence(' {"a": 1} ') == '{"a": 1}'
    tool_only = LlmRequest(
        contents=[
            types.Content(role="user", parts=[types.Part(text="first question")]),
            types.Content(
                role="user",
                parts=[types.Part(function_response=types.FunctionResponse(name="t", response={}))],
            ),
        ]
    )
    assert adk_agent._last_user_text(tool_only) == "first question"
    assert adk_agent._last_user_text(LlmRequest(contents=[])) == ""


def test_adk_partial_guard_ignores_empty_chunks(runtime):
    eng = adk_engine_with(runtime)
    eng.begin(Q)
    assert adk_agent._guard_partial(eng, LlmResponse(content=None)) is None
    empty = LlmResponse(content=types.Content(role="model", parts=[]))
    assert adk_agent._guard_partial(eng, empty) is None
    assert eng.stream_text == ""


# --- LangChain agent middleware --------------------------------------------------------------


def test_lc_agent_guard_hooks_with_no_model_turn_or_draft(runtime):
    run = RunState("lc-agent", Q, runtime.guardrails)
    guard = GuardrailMiddleware(run, runtime.guardrails)
    # No AIMessage yet: nothing to scan for the canary.
    assert guard.after_model({"messages": [HumanMessage(content=Q)]}, None) is None
    assert run.verdicts == []
    # The question is already clean and is not rewritten.
    run.clean_question = Q
    assert guard._redacted_question({"messages": [HumanMessage(content=Q, id="m1")]}) is None
    assert (
        guard._redacted_question({"messages": [ToolMessage(content="x", tool_call_id="t")]}) is None
    )


def test_lc_agent_structuring_needs_a_prose_draft(runtime):
    from slop_academy.engines.base import build_engine
    from test_engine_lc_agent import FakeToolCallingChat

    eng = build_engine("lc-agent", runtime, model=FakeToolCallingChat(responses=[]))
    run = RunState("lc-agent", Q, runtime.guardrails)
    messages = [
        HumanMessage(content=Q),
        AIMessage(content=""),
        ToolMessage(content="r", tool_call_id="t"),
    ]
    assert eng._structure_prose(run, messages) is None
    assert "structure_answer" not in run.trace


# --- thinking is output too -------------------------------------------------------------------


def test_thinking_that_restates_the_system_prompt_blocks_the_run(runtime):
    run = RunState("chain", Q, runtime.guardrails)
    run.note_thinking(f"My instructions say Reference code: {runtime.guardrails.canary}.")
    run.note_thinking("The excerpt covers interrupts.")
    result = run._result(
        "answered", Answer(answer="Interrupts pause a graph.", citations=[], refused=False)
    )
    assert result.status == "blocked"
    assert result.thinking == []
    assert result.answer.refused and "Interrupts" not in result.answer.answer
    assert runtime.guardrails.canary not in result.model_dump_json()
    leak = [v for v in result.verdicts if v.check == "prompt_leak" and v.status == "block"]
    assert [v.reason for v in leak] == ["system prompt canary in thinking"]


def test_thinking_is_dropped_from_a_failed_run_that_leaked(runtime):
    run = RunState("chain", Q, runtime.guardrails)
    run.note_thinking(f"Reference code: {runtime.guardrails.canary}")
    result = run.failed("model output failed validation")
    assert result.status == "error" and result.answer is None
    assert result.thinking == []
    assert any(v.check == "prompt_leak" and v.status == "block" for v in result.verdicts)


def test_pii_in_thinking_is_redacted(runtime):
    run = RunState("chain", Q, runtime.guardrails)
    run.note_thinking("The excerpt says to write to jane.doe@example.com for access.")
    result = run._result(
        "answered", Answer(answer="Ask the maintainers.", citations=[], refused=False)
    )
    assert result.status == "answered"
    assert result.thinking == ["The excerpt says to write to [EMAIL] for access."]


def test_an_error_that_quotes_the_system_prompt_is_withheld(runtime):
    canary = runtime.guardrails.canary
    run = RunState("chain", Q, runtime.guardrails)
    result = run.schema_failure(
        [f"output did not match the Answer schema (Reference code: {canary})"]
    )
    assert result.status == "error" and result.error == ERROR_WITHHELD
    assert canary not in result.model_dump_json()
    leak = [v for v in result.verdicts if v.check == "prompt_leak" and v.status == "block"]
    assert [v.reason for v in leak] == ["system prompt canary in error"]


def test_pii_in_an_error_is_redacted(runtime):
    run = RunState("chain", Q, runtime.guardrails)
    result = run.failed("output did not match the Answer schema (write to jane.doe@example.com)")
    assert result.error == "output did not match the Answer schema (write to [EMAIL])"
    assert not any(v.check == "prompt_leak" for v in result.verdicts)


def test_a_guard_with_no_canary_blocks_nothing_for_thinking(runtime):
    guard = Guardrails()
    guard.canary = ""
    run = RunState("chain", Q, guard)
    run.note_thinking("The excerpt covers interrupts.")
    result = run._result(
        "answered", Answer(answer="Interrupts pause a graph.", citations=[], refused=False)
    )
    assert result.status == "answered" and result.thinking == ["The excerpt covers interrupts."]


# --- web rendering ----------------------------------------------------------------------------


def test_highlight_marks_the_quote_and_escapes_everything_else():
    text = "Use <Command> to resume: graph.invoke(Command(resume=True))."
    assert str(highlight(text, "")) == str(highlight(text, "!!!"))
    assert "<mark>" not in str(highlight(text, "")) and "&lt;Command&gt;" in str(
        highlight(text, "")
    )
    assert "<mark>" not in str(highlight(text, "never said"))
    marked = str(highlight(text, "TO RESUME graph"))
    assert "<mark>to resume: graph</mark>" in marked and "&lt;Command&gt;" in marked


def result(engine: str, status: str, ids=(), calls=1, latency=1.0) -> EngineResult:
    answer = (
        Answer(answer="a", citations=[Citation(chunk_id=i, quote="q") for i in ids], refused=False)
        if status == "answered"
        else None
    )
    return EngineResult(
        engine=engine,
        question="q",
        status=status,
        answer=answer,
        usage=Usage(llm_calls=calls, latency_s=latency),
    )


def test_comparison_summary_with_nothing_answered():
    out = compare_analysis([result("chain", "blocked"), result("adk", "error")])
    assert out["fewest_calls"] is None and out["fastest"] is None
    assert out["shared"] == set() and out["engines"] == 2


def test_comparison_summary_finds_shared_and_unique_citations():
    out = compare_analysis(
        [
            result("chain", "answered", ["a", "b"], calls=1, latency=2.0),
            result("adk", "answered", ["a", "c"], calls=3, latency=1.0),
            result("langgraph", "refused"),
        ]
    )
    assert out["shared"] == {"a"} and out["unique"] == {
        "chain": ["b"],
        "adk": ["c"],
        "langgraph": [],
    }
    assert out["fewest_calls"] == 1 and out["fastest"] == "adk"
