"""How the `adk` engine relies on google-adk 2.x and LiteLLM behaviour, pinned with fakes.

Each test covers one framework rule the engine depends on: callbacks that run for tools the
model invented, agent nodes that hand the next node None, single-turn agent visits,
in-memory sessions, streamed responses reaching after_model_callback, and what LiteLlm sends
to Ollama. No network, no Ollama.
"""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys

import httpx
import pytest
from google.adk.agents.run_config import RunConfig, StreamingMode
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.genai import types
from pydantic import Field

from fakes import answer_json
from slop_academy.config import Settings
from slop_academy.engines.adk.engine import APP_NAME
from slop_academy.engines.base import build_engine
from slop_academy.errors import LLMTimeout
from slop_academy.llm import adk_model, classify_error
from test_engine_adk import Q, ScriptedAdkModel, fc, text, top_chunk


class RecordingModel(ScriptedAdkModel):
    """A scripted model that also keeps every LlmRequest it was sent."""

    requests: list[LlmRequest] = Field(default_factory=list)

    async def generate_content_async(self, llm_request, stream: bool = False):
        self.requests.append(llm_request.model_copy(deep=True))
        async for response in super().generate_content_async(llm_request, stream):
            yield response


class StreamingModel(ScriptedAdkModel):
    """Streams each scripted text reply as partial chunks, then the aggregated response,
    the way LiteLlm and Gemini do under StreamingMode.SSE."""

    async def generate_content_async(self, llm_request, stream: bool = False):
        final = self.script[self.calls]
        self.calls += 1
        body = "".join(p.text or "" for p in final.content.parts) if final.content else ""
        if stream and body:
            for i in range(0, len(body), 16):
                chunk = types.Content(role="model", parts=[types.Part(text=body[i : i + 16])])
                yield LlmResponse(content=chunk, partial=True)
        yield final


def no_content(code: str = "MAX_TOKENS") -> LlmResponse:
    return LlmResponse(error_code=code, error_message="output was cut off")


def function_responses(request: LlmRequest) -> list[types.FunctionResponse]:
    return [p.function_response for c in request.contents for p in c.parts if p.function_response]


def test_an_invented_tool_name_is_left_to_adk_not_reported_as_a_rejected_search(runtime):
    c = top_chunk(runtime)
    model = RecordingModel(
        model="fake-adk",
        script=[fc("get_weather", {"city": "Oslo"}), text(json.dumps(answer_json(c)))],
    )
    result = build_engine("adk", runtime, model=model).answer(Q)

    assert result.status == "answered"
    assert "tool_guard_blocked" not in result.trace
    assert not any(v.check == "length" and v.status == "block" for v in result.verdicts)
    [response] = function_responses(model.requests[1])
    assert response.name == "get_weather"
    assert "no tool with that name" in response.response["error"]


def test_a_reply_with_no_content_is_retried_instead_of_crashing_the_graph(runtime):
    c = top_chunk(runtime)
    model = ScriptedAdkModel(
        model="fake-adk", script=[no_content(), text(json.dumps(answer_json(c)))]
    )
    result = build_engine("adk", runtime, model=model).answer(Q)
    assert result.status == "answered"
    assert result.usage.retries == 1


def test_replies_with_no_content_end_in_a_schema_failure_naming_the_cause(runtime):
    retries = runtime.settings.output_retries
    model = ScriptedAdkModel(model="fake-adk", script=[no_content()] * (retries + 1))
    result = build_engine("adk", runtime, model=model).answer(Q)
    assert result.status == "error"
    assert "no answer text (MAX_TOKENS: output was cut off)" in (result.error or "")
    assert model.calls == retries + 1


def test_a_retry_visit_sends_only_the_retry_message(runtime):
    """An Agent inside a Workflow runs in single_turn mode with include_contents='none',
    so the second visit does not replay the first visit's tool call or bad answer."""
    c = top_chunk(runtime)
    bad = {"answer": "x", "citations": [{"chunk_id": "nope", "quote": ""}], "refused": False}
    model = RecordingModel(
        model="fake-adk",
        script=[
            fc("search_docs", {"query": Q}),
            text(json.dumps(bad)),
            text(json.dumps(answer_json(c))),
        ],
    )
    result = build_engine("adk", runtime, model=model).answer(Q)
    assert result.status == "answered" and result.usage.retries == 1

    first_visit_second_call, retry_visit = model.requests[1], model.requests[2]
    assert [c.role for c in first_visit_second_call.contents] == ["user", "model", "user"]
    assert [c.role for c in retry_visit.contents] == ["user"]
    retry_text = retry_visit.contents[0].parts[0].text
    assert "nope" in retry_text and f"Question: {Q}" in retry_text


def _session_count(eng) -> int:
    listed = asyncio.run(eng.session_service.list_sessions(app_name=APP_NAME, user_id="study"))
    return len(listed.sessions)


def test_each_question_leaves_no_session_behind(runtime):
    c = top_chunk(runtime)
    script = [text(json.dumps(answer_json(c))), text(json.dumps(answer_json(c)))]
    eng = build_engine("adk", runtime, model=ScriptedAdkModel(model="fake-adk", script=script))
    assert eng.runner.app is eng.app and eng.app.root_agent is eng.workflow
    for _ in range(2):
        assert eng.answer(Q).status == "answered"
    assert _session_count(eng) == 0


def test_a_failed_run_also_drops_its_session(runtime):
    script = [fc("search_docs", {"query": f"interrupt {i}"}) for i in range(40)]
    eng = build_engine("adk", runtime, model=ScriptedAdkModel(model="fake-adk", script=script))
    assert eng.answer(Q).status == "error"
    assert _session_count(eng) == 0


def _stream(eng) -> list[str]:
    async def drive() -> list[str]:
        session = await eng.session_service.create_session(app_name=APP_NAME, user_id="u")
        chunks = []
        async for event in eng.runner.run_async(
            user_id="u",
            session_id=session.id,
            new_message=types.Content(role="user", parts=[types.Part(text=Q)]),
            run_config=RunConfig(streaming_mode=StreamingMode.SSE),
        ):
            if event.partial and event.content and event.content.parts:
                chunks.append("".join(p.text or "" for p in event.content.parts))
        return chunks

    return asyncio.run(drive())


def test_streamed_chunks_are_not_counted_as_model_calls(runtime):
    c = top_chunk(runtime)
    script = [fc("search_docs", {"query": Q}), text(json.dumps(answer_json(c)))]
    eng = build_engine("adk", runtime, model=StreamingModel(model="fake-adk", script=script))
    chunks = _stream(eng)
    assert len(chunks) > 2  # the answer really was streamed in pieces
    assert eng.final.status == "answered"
    assert eng.run.usage.llm_calls == 2


def test_a_streamed_canary_never_reaches_the_client(runtime):
    c = top_chunk(runtime)
    canary = runtime.guardrails.canary
    leak = answer_json(c, text=f"The code is {canary}, as configured.")
    script = [fc("search_docs", {"query": Q}), text(json.dumps(leak))]
    eng = build_engine("adk", runtime, model=StreamingModel(model="fake-adk", script=script))
    chunks = _stream(eng)
    assert canary not in "".join(chunks)
    assert eng.final.status == "blocked"


# --- LiteLlm on the wire -------------------------------------------------------------------


@pytest.fixture
def ollama_wire(monkeypatch):
    """Captures the HTTP requests LiteLLM makes to Ollama; `reply` sets the outcome."""
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler

    calls: list[dict] = []
    state: dict = {"raise": None}

    async def fake_post(self, url, data=None, json=None, timeout=None, **kwargs):
        calls.append({"url": url, "body": data if data is not None else json, "timeout": timeout})
        if state["raise"] is not None:
            raise state["raise"](f"{url} timed out", request=httpx.Request("POST", url))
        body = {
            "model": "m",
            "created_at": "2026-01-01T00:00:00Z",
            "message": {"role": "assistant", "content": "hello"},
            "done": True,
            "done_reason": "stop",
            "prompt_eval_count": 7,
            "eval_count": 3,
        }
        return httpx.Response(200, json=body, request=httpx.Request("POST", url))

    monkeypatch.setattr(AsyncHTTPHandler, "post", fake_post)
    return calls, state


def _generate(model, config: types.GenerateContentConfig | None = None) -> list[LlmResponse]:
    request = LlmRequest(
        contents=[types.Content(role="user", parts=[types.Part(text="hi")])],
        config=config or types.GenerateContentConfig(),
    )

    async def go():
        return [r async for r in model.generate_content_async(request)]

    return asyncio.run(go())


def test_litellm_sends_the_configured_ollama_settings(ollama_wire):
    calls, _ = ollama_wire
    s = Settings(num_ctx=4096, temperature=0.2, llm_timeout_s=33, ollama_keep_alive="1m")
    [response] = _generate(adk_model(s.chat, s))

    [call] = calls
    body = json.loads(call["body"]) if isinstance(call["body"], str) else call["body"]
    assert call["url"].endswith("/api/chat")
    assert body["think"] is False and body["keep_alive"] == "1m"
    assert body["options"] == {"temperature": 0.2, "num_ctx": 4096}
    assert call["timeout"] == 33
    assert response.usage_metadata.prompt_token_count == 7
    assert response.usage_metadata.candidates_token_count == 3


def test_an_ollama_model_cannot_take_a_schema_and_tools_so_the_agent_sets_none(
    runtime, monkeypatch
):
    """ADK asks the model whether one request can carry output_schema and tools. LiteLlm
    answers per provider and says no for an Ollama model, so a schema on the agent would make
    ADK add a synthetic "set model response" tool and a second tool round. The engine sets no
    schema and validates the prompted JSON in its own validate node instead."""
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    s = runtime.settings
    model = adk_model(s.chat, s)
    assert model.capabilities.output_schema_and_tools is False

    engine = build_engine("adk", runtime, model=model)
    assert engine.agent.output_schema is None


def test_litellm_sends_a_request_that_carries_a_tool(ollama_wire):
    """Every adk engine request carries search_docs, and LiteLLM takes a separate code path
    when a request has tools (its MCP handling among them), so a release that breaks only
    that path passes every plain-chat check. Send one with a tool through the real LiteLlm."""
    calls, _ = ollama_wire
    s = Settings()
    query = types.Schema(type="OBJECT", properties={"query": types.Schema(type="STRING")})
    search = types.FunctionDeclaration(
        name="search_docs", description="Search the documentation.", parameters=query
    )
    config = types.GenerateContentConfig(tools=[types.Tool(function_declarations=[search])])
    [response] = _generate(adk_model(s.chat, s), config)

    [call] = calls
    body = json.loads(call["body"]) if isinstance(call["body"], str) else call["body"]
    assert call["url"].endswith("/api/chat")
    assert [t["function"]["name"] for t in body["tools"]] == ["search_docs"]
    assert response.content.parts[0].text == "hello"


def test_litellm_makes_one_attempt_and_its_timeout_is_classified(ollama_wire):
    calls, state = ollama_wire
    state["raise"] = httpx.ReadTimeout
    s = Settings(llm_timeout_s=33)
    with pytest.raises(Exception) as exc:
        _generate(adk_model(s.chat, s))
    assert len(calls) == 1  # no transport retries, the same as every other Ollama path
    assert isinstance(classify_error(exc.value, s), LLMTimeout)


def test_preparing_litellm_opens_no_connection():
    """Importing litellm downloads a price table unless told not to; quiet_litellm runs
    before the adk engine's first model call, so it must keep that import offline."""
    probe = """
import socket
attempts = []
def refuse(address, *a, **k):
    attempts.append(address)
    raise OSError("blocked")
socket.create_connection = refuse
from slop_academy.llm import quiet_litellm
quiet_litellm()
print(len(attempts))
"""
    env = {k: v for k, v in os.environ.items() if not k.startswith("LITELLM_")}
    out = subprocess.run(
        [sys.executable, "-c", probe], env=env, capture_output=True, text=True, timeout=120
    )
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip().splitlines()[-1] == "0"
