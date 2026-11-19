"""The hooks lab 61 builds on, and the lab page itself.

`SLOP_REASONING` (Settings.reasoning) is the engines' thinking mode. Each model factory in
llm.py turns it into its own path's option (Ollama's `think` on the LangChain and ADK paths,
`reasoning_effort` on PydanticAI's OpenAI-compatible one), every engine passes it, and every
engine keeps the thinking text its model returned on `EngineResult.thinking`, which the
eval rows and the `engine.answer` span record. The judge and the other helpers keep thinking
off whatever the setting says. Thinking stays off by default, so nothing changes until a lab
switches it on."""

from __future__ import annotations

import json
import re
from pathlib import Path

import httpx
import pytest
from google.adk.models.llm_response import LlmResponse
from google.genai import types
from langchain_core.messages import AIMessage
from pydantic import ValidationError
from pydantic_ai import Agent
from pydantic_ai.messages import ModelResponse, TextPart, ThinkingPart, ToolCallPart
from pydantic_ai.models.function import FunctionModel

import test_lab_pages_27_38 as base
from fakes import FakeStructuredChat, answer_json
from slop_academy import llm
from slop_academy.config import Settings
from slop_academy.engines.base import build_engine
from slop_academy.errors import ConfigError
from slop_academy.evals.experiments import SETTING_KEYS
from slop_academy.evals.runner import run_eval
from test_adk_idioms import _generate, ollama_wire  # noqa: F401  (a fixture)
from test_engine_adk import ScriptedAdkModel, fc
from test_engine_lc_agent import FakeToolCallingChat, answer_call, search_call
from test_engine_pydantic_ai import answer_args, has_tool_return
from test_lab_hooks_49_51 import Recorder
from test_tracing import exporter, span  # noqa: F401  (a fixture)

ROOT = Path(__file__).resolve().parents[1]
LAB = ROOT / "docs" / "labs" / "61-reasoning-mode-control.md"
GUIDE = ROOT / "docs" / "field-guide" / "reasoning-models.md"
Q = "How does interrupt and Command resume work in LangGraph?"
ENGINES = ["chain", "langgraph", "lc-agent", "pydantic-ai", "adk"]
MODES = ["off", "on", "low", "medium", "high", "unset"]


# --- the setting and what each path sends ---------------------------------------------------


def test_reasoning_is_off_by_default_and_validated(monkeypatch):
    assert Settings().reasoning == "off"
    monkeypatch.setenv("SLOP_REASONING", "on")
    assert Settings().reasoning == "on"
    with pytest.raises(ValidationError):
        Settings(reasoning="maybe")


@pytest.mark.parametrize(
    "mode, think, effort",
    [
        ("off", False, "none"),
        ("on", True, "medium"),
        ("low", "low", "low"),
        ("medium", "medium", "medium"),
        ("high", "high", "high"),
        ("unset", None, None),
    ],
)
def test_each_mode_maps_to_each_wire_format(mode, think, effort):
    assert llm.ollama_think(mode) == think
    assert llm.openai_reasoning_effort(mode) == effort


def _ollama_reply(content: str, thinking: str = "") -> httpx.Response:
    message = {"role": "assistant", "content": content}
    if thinking:
        message["thinking"] = thinking
    line = {
        "model": "slop-qwen3-4b-instruct",
        "created_at": "2026-01-01T00:00:00Z",
        "message": message,
        "done": True,
        "done_reason": "stop",
        "prompt_eval_count": 120,
        "eval_count": 30,
    }
    return httpx.Response(200, text=json.dumps(line) + "\n")


def _chat_completion(content: str, reasoning: str = "") -> httpx.Response:
    message = {"role": "assistant", "content": content}
    if reasoning:
        message["reasoning"] = reasoning  # the field Ollama's /v1 uses for thinking
    return httpx.Response(
        200,
        json={
            "id": "cmpl-1",
            "object": "chat.completion",
            "created": 0,
            "model": "slop-qwen3-4b-instruct",
            "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 12, "completion_tokens": 40, "total_tokens": 52},
        },
    )


@pytest.mark.parametrize("mode", MODES)
def test_langchain_sends_think_and_keeps_the_thinking(mode):
    s = Settings()
    recorder = Recorder(lambda request: _ollama_reply("391", thinking="17 times 23 is 391."))
    with llm.model_transport(recorder):
        model = llm.langchain_chat_model(s.chat, s, reasoning=mode)
    reply = model.invoke("What is 17 * 23?")
    body = json.loads(recorder.requests[0].content)
    assert body.get("think") == llm.ollama_think(mode)
    assert ("think" in body) == (mode != "unset")
    assert reply.content == "391"
    # ChatOllama keeps the text only when it asked for thinking itself.
    kept = "17 times 23 is 391." if mode not in ("off", "unset") else ""
    assert llm.thinking_from_langchain(reply) == kept


@pytest.mark.parametrize("mode", MODES)
def test_pydantic_ai_sends_reasoning_effort_and_keeps_the_thinking(monkeypatch, mode):
    import pydantic_ai.models

    monkeypatch.setattr(pydantic_ai.models, "ALLOW_MODEL_REQUESTS", True)
    s = Settings()
    recorder = Recorder(lambda request: _chat_completion("391", reasoning="Multiply."))
    with llm.model_transport(recorder):
        model = llm.pydantic_ai_model(s.chat, s, reasoning=mode)
    result = Agent(model).run_sync("What is 17 * 23?")
    body = json.loads(recorder.requests[0].content)
    assert body.get("reasoning_effort") == llm.openai_reasoning_effort(mode)
    assert ("reasoning_effort" in body) == (mode != "unset")
    parts = [p for m in result.all_messages() for p in getattr(m, "parts", [])]
    assert [p.content for p in parts if isinstance(p, ThinkingPart)] == ["Multiply."]


@pytest.mark.parametrize("mode", MODES)
def test_litellm_sends_think_for_adk(ollama_wire, mode):  # noqa: F811
    calls, _ = ollama_wire
    s = Settings()
    _generate(llm.adk_model(s.chat, s, reasoning=mode))
    body = calls[0]["body"]
    body = json.loads(body) if isinstance(body, str) else body
    assert body.get("think") == llm.ollama_think(mode)
    assert ("think" in body) == (mode != "unset")


def test_the_factories_default_to_off_whatever_the_setting(ollama_wire):  # noqa: F811
    """The judge, the screener, `slop eval synth` and `slop explain` build their models
    without passing a mode, so SLOP_REASONING never reaches them."""
    s = Settings(reasoning="on")
    recorder = Recorder(lambda request: _ollama_reply("ok"))
    with llm.model_transport(recorder):
        llm.langchain_chat_model(s.chat, s).invoke("hi")
    assert json.loads(recorder.requests[0].content)["think"] is False
    assert llm.pydantic_ai_model(s.judge, s).settings["openai_reasoning_effort"] == "none"
    calls, _ = ollama_wire
    _generate(llm.adk_model(s.chat, s))
    body = calls[0]["body"]
    assert (json.loads(body) if isinstance(body, str) else body)["think"] is False


def test_a_mode_other_than_off_is_reported_ignored_on_other_providers(monkeypatch, caplog):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-FAKE-0000")
    s = Settings(chat_model="anthropic:claude-x", reasoning="on")
    with caplog.at_level("WARNING"):
        llm.adk_model(s.chat, s, reasoning="on")
    assert "llm.settings_ignored" in caplog.text and "reasoning" in caplog.text


def test_a_model_without_thinking_is_a_config_error():
    s = Settings(reasoning="on")
    exc = httpx.HTTPStatusError(
        '"slop-llama-guard3" does not support thinking',
        request=httpx.Request("POST", "http://x/api/chat"),
        response=httpx.Response(400),
    )
    mapped = llm.classify_error(exc, s)
    assert isinstance(mapped, ConfigError)
    assert "does not support thinking" in str(mapped) and "SLOP_REASONING" in mapped.hint


# --- every engine passes the setting and keeps the thinking ---------------------------------


def _with(runtime, **update):
    rt = runtime
    rt.settings = runtime.settings.model_copy(update=update)
    return rt


@pytest.mark.parametrize(
    "engine_name, module, factory",
    [
        ("chain", "slop_academy.engines.chain", "langchain_chat_model"),
        ("langgraph", "slop_academy.engines.langgraph_rag", "langchain_chat_model"),
        ("lc-agent", "slop_academy.engines.lc_agent", "langchain_chat_model"),
        ("pydantic-ai", "slop_academy.engines.pydantic_ai", "pydantic_ai_model"),
        ("adk", "slop_academy.engines.adk.engine", "adk_model"),
    ],
)
def test_every_engine_builds_its_model_with_the_setting(
    runtime, monkeypatch, engine_name, module, factory
):
    import importlib

    asked: list[str] = []

    def fake(spec, settings, *args, reasoning="off", **kwargs):
        asked.append(reasoning)
        if factory == "pydantic_ai_model":
            return FunctionModel(lambda messages, info: ModelResponse(parts=[TextPart("x")]))
        if factory == "adk_model":
            return ScriptedAdkModel(model="fake-adk", script=[])
        return FakeStructuredChat(responses=[])

    monkeypatch.setattr(importlib.import_module(module), factory, fake)
    build_engine(engine_name, _with(runtime, reasoning="high"))
    assert asked == ["high"]


def _ai(payload, thinking: str) -> AIMessage:
    return AIMessage(
        content=json.dumps(payload),
        additional_kwargs={"reasoning_content": thinking},
        usage_metadata={"input_tokens": 100, "output_tokens": 60, "total_tokens": 160},
    )


def _thinking_fake(engine_name: str, runtime, thought: str | None = None):
    """A scripted model for `engine_name` that answers Q with one valid citation and returns
    thinking text with every reply: "t1", "t2", ... in call order, or `thought` every time."""
    c = runtime.retriever.search(Q)[0].chunk
    t1, t2 = (thought, thought) if thought else ("t1", "t2")
    if engine_name == "chain":
        return FakeStructuredChat(responses=[_ai(answer_json(c), t1)])
    if engine_name == "langgraph":
        return FakeStructuredChat(
            responses=[_ai({"relevant_ids": [c.id]}, t1), _ai(answer_json(c), t2)]
        )
    if engine_name == "lc-agent":
        calls = [search_call(Q), answer_call(c)]
        for i, m in enumerate(calls, 1):
            m.additional_kwargs["reasoning_content"] = (t1, t2)[i - 1]
        return FakeToolCallingChat(responses=calls)
    if engine_name == "adk":
        final = LlmResponse(
            content=types.Content(
                role="model",
                parts=[
                    types.Part(text=t2, thought=True),
                    types.Part(text=json.dumps(answer_json(c))),
                ],
            )
        )
        first = fc("search_docs", {"query": Q})
        first.content.parts.insert(0, types.Part(text=t1, thought=True))
        return ScriptedAdkModel(model="fake-adk", script=[first, final])

    def fn(messages, info):
        if not has_tool_return(messages):
            call = ToolCallPart(tool_name="search_docs", args={"query": Q})
            return ModelResponse(parts=[ThinkingPart(content=t1), call])
        call = ToolCallPart(tool_name="final_result", args=answer_args(c))
        return ModelResponse(parts=[ThinkingPart(content=t2), call])

    return FunctionModel(fn)


@pytest.mark.parametrize("engine_name", ENGINES)
def test_every_engine_keeps_the_thinking_of_each_call(runtime, engine_name):
    fake = _thinking_fake(engine_name, runtime)
    result = build_engine(engine_name, runtime, model=fake).answer(Q)
    assert result.status == "answered", result.error
    # One entry per model call, in order (the scripted langgraph model replays its two
    # replies until the graph is satisfied, so it makes more than two calls).
    assert len(result.thinking) == result.usage.llm_calls
    assert result.thinking[:2] == (["t1"] if engine_name == "chain" else ["t1", "t2"])


@pytest.mark.parametrize("engine_name", ENGINES)
def test_no_thinking_is_an_empty_list(runtime, engine_name):
    from test_tracing import fake_for

    result = build_engine(engine_name, runtime, model=fake_for(engine_name, runtime)).answer(Q)
    assert result.status == "answered" and result.thinking == []


def test_the_engine_span_records_the_mode_and_the_thinking(runtime, exporter):  # noqa: F811
    rt = _with(runtime, reasoning="on")
    fake = _thinking_fake("langgraph", rt)
    exporter.clear()
    result = build_engine("langgraph", rt, model=fake).answer(Q)
    attrs = span(exporter, "engine.answer").attributes
    assert attrs["reasoning"] == "on"
    calls = result.usage.llm_calls
    assert attrs["thinking_calls"] == calls and attrs["thinking_chars"] == 2 * calls
    assert list(attrs["thinking"]) == result.thinking
    assert attrs["output_tokens"] == 60 * calls


def test_thinking_is_pii_redacted_on_the_result_and_the_span(runtime, exporter):  # noqa: F811
    c = runtime.retriever.search(Q)[0].chunk
    fake = FakeStructuredChat(responses=[_ai(answer_json(c), "mail jane.doe@example.com")])
    result = build_engine("chain", runtime, model=fake).answer(Q)
    assert result.thinking == ["mail [EMAIL]"]  # redacted before it leaves the run
    [text] = span(exporter, "engine.answer").attributes["thinking"]
    assert "jane.doe@example.com" not in text


def test_eval_rows_count_thinking_and_records_name_the_mode(runtime, tmp_path):
    from test_evals import Q1, golden

    top = runtime.retriever.search(Q1)[0].chunk
    fake = FakeStructuredChat(responses=[_ai(answer_json(top), "thought for a while")])
    report = run_eval(runtime, "chain", golden(tmp_path), case_ids=["lg-01"], engine_model=fake)
    [row] = report["cases"]
    assert row["status"] == "answered" and row["thinking_chars"] == len("thought for a while")
    assert "reasoning" in SETTING_KEYS


# --- the lab page and the field-guide page --------------------------------------------------


def test_lab_layout_and_pointers():
    base.test_sections_in_order(LAB)
    base.test_links_and_anchors_resolve(LAB)
    base.test_reading_list_quotes_name_real_sections(LAB)
    base.test_checkpoint_questions_are_numbered(LAB)
    base.test_eval_commands_name_the_lab(LAB)


def test_lab_states_time_and_requirements():
    part = base.section(base.read(LAB), "Time and requirements")
    assert re.search(r"About \d+ hours hands-on", part)
    assert "GPU" in part and "Dependenc" in part


def test_call_forms_in_the_lab_are_defined():
    source = "\n".join(
        base.read(p) for d in ("src", "tests") for p in sorted((ROOT / d).rglob("*.py"))
    )
    defined = set(re.findall(r"^\s*(?:async\s+)?def\s+(\w+)|^\s*class\s+(\w+)", source, re.M))
    names = {a or b for a, b in defined}
    missing = [
        f"{a or b}()" for a, b in base.CALL_RE.findall(base.read(LAB)) if (a or b) not in names
    ]
    assert not missing, missing


@pytest.mark.parametrize(
    "path",
    [
        "src/slop_academy/llm.py",
        "src/slop_academy/config.py",
        "src/slop_academy/engines/common.py",
        "src/slop_academy/engines/base.py",
        "src/slop_academy/evals/runner.py",
        "src/slop_academy/ollama_api.py",
    ],
)
def test_the_lab_names_files_that_exist(path):
    assert path in base.read(LAB)
    assert (ROOT / path).is_file()


def test_the_lab_names_the_extension_points_it_gives():
    text = base.read(LAB)
    for name in (
        "SLOP_REASONING",
        "ollama_think",
        "openai_reasoning_effort",
        "thinking_from_langchain",
        "note_thinking",
        "EngineResult.thinking",
        "thinking_chars",
    ):
        assert name in text, name
    assert "reasoning-models.md" in text
