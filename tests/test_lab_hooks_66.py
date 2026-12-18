"""The hooks lab 66 builds a hand-written agent loop on, and the lab page itself.

`llm.ollama_http_client()` is the HTTP client for code that calls Ollama's API with no
framework in between: the settings' base URL and timeout, and the transport `model_transport()`
installed, so tests and recorders see its requests. App spans named `llm.*` and `tool.*` get the
OpenInference LLM and TOOL kinds the framework instrumentors give their model calls and tool
runs. `tests/fake_ollama.py` answers such code the way Ollama 0.32 does, streaming included.
None of it is an engine: the loop, its registry entry and its tests are the lab's work."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import re
from pathlib import Path

import httpx
import pytest

import test_lab_pages_27_38 as base
from fake_ollama import (
    ScriptedOllama,
    chat_reply,
    function_call_item,
    message_item,
    reasoning_item,
    responses_reply,
    tool_call,
)
from slop_academy import llm, tracing
from slop_academy.config import Settings
from slop_academy.engines.base import REGISTRY
from slop_academy.errors import LLMTimeout, ModelNotPulled, OllamaUnavailable
from test_tracing import exporter, span  # noqa: F401  (a fixture)

ROOT = Path(__file__).resolve().parents[1]

# --- the HTTP client ------------------------------------------------------------------------


def test_the_client_uses_the_settings_base_url_and_timeout():
    s = Settings(ollama_base_url="http://ollama.example:11434", llm_timeout_s=42)
    with llm.ollama_http_client(s) as client:
        assert str(client.base_url) == "http://ollama.example:11434"
        assert client.timeout == httpx.Timeout(42)
        assert client.build_request("POST", "/api/chat").url == (
            "http://ollama.example:11434/api/chat"
        )


def test_a_base_url_with_a_path_keeps_it():
    s = Settings(ollama_base_url="http://proxy.example/ollama/")
    with llm.ollama_http_client(s) as client:
        url = client.build_request("POST", "/v1/responses").url
    assert url == "http://proxy.example/ollama/v1/responses"


def test_inside_model_transport_the_requests_reach_the_installed_transport():
    fake = ScriptedOllama(chat_reply("hello"), path="/api/chat")
    with llm.model_transport(fake):
        client = llm.ollama_http_client(Settings())
    outside = llm.ollama_http_client(Settings())
    with client:
        resp = client.post("/api/chat", json={"model": "m", "messages": [], "stream": False})
    assert resp.json()["message"]["content"] == "hello"
    assert fake.calls == 1 and fake.bodies[0]["model"] == "m"
    # Built outside the block, a client keeps httpx's own transport.
    assert outside._transport is not fake
    outside.close()


def test_the_client_does_not_raise_for_an_error_status():
    missing = httpx.Response(404, json={"error": "model 'nope' not found"})
    with llm.model_transport(ScriptedOllama(missing)):
        client = llm.ollama_http_client(Settings())
    with client:
        resp = client.post("/api/chat", json={"model": "nope", "stream": False})
    assert resp.status_code == 404 and "not found" in resp.json()["error"]


@pytest.mark.parametrize(
    "exc, mapped",
    [
        (httpx.ConnectError("All connection attempts failed"), OllamaUnavailable),
        (httpx.ReadTimeout("timed out"), LLMTimeout),
        (RuntimeError("model 'nope' not found"), ModelNotPulled),
    ],
)
def test_translate_errors_maps_what_the_client_raises(exc, mapped):
    def refuse(request):
        raise exc

    with llm.model_transport(httpx.MockTransport(refuse)):
        client = llm.ollama_http_client(Settings())
    with pytest.raises(mapped), llm.translate_errors(Settings()), client:
        client.post("/api/chat", json={})


# --- span kinds -----------------------------------------------------------------------------


def test_llm_and_tool_spans_get_their_openinference_kinds():
    assert tracing._span_kind("llm.chat") == "LLM"
    assert tracing._span_kind("tool.search_docs") == "TOOL"
    assert tracing._span_kind("llmish") == "CHAIN"
    assert tracing._span_kind("tools") == "CHAIN"


def test_an_llm_span_nests_in_the_span_open_around_it(exporter):  # noqa: F811
    with tracing.span("engine.answer"), tracing.span("llm.chat", model="m") as s:
        tracing.set_attributes(s, **{"llm.token_count.prompt": 120})
    llm_span = span(exporter, "llm.chat")
    assert llm_span.attributes["openinference.span.kind"] == "LLM"
    assert llm_span.attributes["llm.token_count.prompt"] == 120
    assert llm_span.parent.span_id == span(exporter, "engine.answer").context.span_id


# --- the scripted server ---------------------------------------------------------------------


def _post(fake: ScriptedOllama, path: str, body: dict) -> httpx.Response:
    with httpx.Client(transport=fake, base_url="http://ollama") as client:
        return client.post(path, json=body)


def test_replies_come_in_order_and_the_requests_are_kept():
    fake = ScriptedOllama(
        chat_reply(tool_calls=[tool_call("search_docs", {"query": "rrf"})]),
        chat_reply("done"),
    )
    first = _post(fake, "/api/chat", {"messages": [1], "stream": False}).json()
    second = _post(fake, "/api/chat", {"messages": [1, 2, 3], "stream": False}).json()
    call = first["message"]["tool_calls"][0]
    assert call["function"] == {"index": 0, "name": "search_docs", "arguments": {"query": "rrf"}}
    assert call["id"] and first["message"]["content"] == ""
    assert second["message"]["content"] == "done" and second["done_reason"] == "stop"
    assert [len(b["messages"]) for b in fake.bodies] == [1, 3]


def test_one_request_too_many_fails_the_test():
    fake = ScriptedOllama(chat_reply("only one"))
    _post(fake, "/api/chat", {"stream": False})
    with pytest.raises(AssertionError, match="request 2 to /api/chat has no scripted reply"):
        _post(fake, "/api/chat", {"stream": False})


def test_a_request_to_another_path_fails_the_test():
    fake = ScriptedOllama(chat_reply("x"), path="/api/chat")
    with pytest.raises(AssertionError, match="went to /v1/chat/completions"):
        _post(fake, "/v1/chat/completions", {})


def test_a_chat_request_that_does_not_turn_streaming_off_gets_a_stream():
    reply = chat_reply("streamed", thinking="hmm", prompt_eval_count=7, eval_count=3)
    resp = _post(ScriptedOllama(reply), "/api/chat", {"messages": []})
    with pytest.raises(json.JSONDecodeError):
        resp.json()
    lines = [json.loads(line) for line in resp.text.splitlines()]
    assert lines[0]["done"] is False
    assert lines[0]["message"] == {"role": "assistant", "content": "streamed", "thinking": "hmm"}
    assert lines[-1]["done"] is True and lines[-1]["done_reason"] == "stop"
    assert (lines[-1]["prompt_eval_count"], lines[-1]["eval_count"]) == (7, 3)


def test_a_reply_can_depend_on_the_request():
    def echo(body):
        return chat_reply(f"{len(body['messages'])} messages")

    resp = _post(ScriptedOllama(echo), "/api/chat", {"messages": [1, 2], "stream": False})
    assert resp.json()["message"]["content"] == "2 messages"


def test_a_cut_off_reply_and_a_bad_call_are_scripted_as_the_server_sends_them():
    cut = chat_reply(done_reason="length", eval_count=2048)
    bad = chat_reply(tool_calls=[tool_call("search_docs", '{"query": "rrf"')])
    fake = ScriptedOllama(cut, bad)
    first = _post(fake, "/api/chat", {"stream": False}).json()
    second = _post(fake, "/api/chat", {"stream": False}).json()
    assert first["done_reason"] == "length" and first["message"]["content"] == ""
    assert isinstance(second["message"]["tool_calls"][0]["function"]["arguments"], str)


def test_responses_replies_carry_items_and_do_not_stream():
    reply = responses_reply(
        reasoning_item("I should search first."),
        function_call_item("search_docs", '{"query":"rrf"}', call_id="c1"),
        input_tokens=157,
    )
    fake = ScriptedOllama(reply, responses_reply(message_item("RRF sums 1/(k+rank).")))
    out = _post(fake, "/v1/responses", {"input": "q"}).json()
    assert [i["type"] for i in out["output"]] == ["reasoning", "function_call"]
    assert out["output"][1]["call_id"] == "c1"
    assert json.loads(out["output"][1]["arguments"]) == {"query": "rrf"}
    assert out["usage"]["input_tokens"] == 157
    assert out["output"][0]["summary"][0]["text"] == "I should search first."
    with pytest.raises(AssertionError, match="does not stream /v1/responses"):
        _post(fake, "/v1/responses", {"input": "q", "stream": True})


def test_the_fake_answers_async_clients_too():
    fake = ScriptedOllama(chat_reply("async"))

    async def go():
        async with httpx.AsyncClient(transport=fake, base_url="http://ollama") as client:
            return await client.post("/api/chat", json={"stream": False})

    assert asyncio.run(go()).json()["message"]["content"] == "async"


# --- the lab stays a lab ------------------------------------------------------------------------


def test_no_hand_written_engine_ships():
    assert "raw" not in REGISTRY
    assert importlib.util.find_spec("slop_academy.engines.raw") is None


# --- the lab page -------------------------------------------------------------------------------

LAB = ROOT / "docs" / "labs" / "66-agent-loop-by-hand.md"
# Library calls the page names in call form: pydantic's schema export.
LIBRARY_CALLS = {"model_json_schema"}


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


def test_the_bounds_the_lab_says_to_match_are_the_engines():
    """The hint names which engines carry which bound: all three agent engines stop at 12
    model calls, and only lc-agent and pydantic-ai count tool calls."""
    from slop_academy.engines import lc_agent, pydantic_ai
    from slop_academy.engines.adk import engine as adk_engine

    assert lc_agent._REQUEST_LIMIT == pydantic_ai._REQUEST_LIMIT == adk_engine._REQUEST_LIMIT == 12
    assert lc_agent._TOOL_CALLS_LIMIT == pydantic_ai._TOOL_CALLS_LIMIT == 6
    assert not hasattr(adk_engine, "_TOOL_CALLS_LIMIT")
    hint = " ".join(base.section(base.read(LAB), "Hints").split())
    assert (
        "12 model calls in `lc-agent`, `pydantic-ai` and `adk`, and 6 tool calls in the first two"
        in hint
    )


def test_reading_guide_items_the_lab_names_exist():
    text = base.read(LAB)
    links = list(base.GUIDE_LINK_RE.finditer(text))
    refs, bad = 0, []
    for i, link in enumerate(links):
        end = links[i + 1].start() if i + 1 < len(links) else len(text)
        segment = text[link.end() : end].split("\n- ")[0]
        for kind, numbers in base.NUMBERS_RE.findall(segment):
            for n in re.findall(r"\d+", numbers):
                refs += 1
                if int(n) > base.guide_count(link.group(1), kind):
                    bad.append(f"{link.group(1)} {kind} {n}")
    assert refs >= 5 and not bad, bad


def test_call_forms_in_the_lab_are_defined():
    source = "\n".join(
        base.read(p) for d in ("src", "tests") for p in sorted((ROOT / d).rglob("*.py"))
    )
    defined = {
        a or b
        for a, b in re.findall(r"^\s*(?:async\s+)?def\s+(\w+)|^\s*class\s+(\w+)", source, re.M)
    }
    names = {a or b for a, b in base.CALL_RE.findall(base.read(LAB))}
    assert names, "the lab names the functions it builds on"
    assert not names - defined - LIBRARY_CALLS, sorted(names - defined - LIBRARY_CALLS)


@pytest.mark.parametrize(
    "path, symbols",
    [
        ("src/slop_academy/engines/base.py", ["REGISTRY", "Engine"]),
        ("src/slop_academy/engines/common.py", ["RunState", "retry_feedback", "user_prompt"]),
        ("src/slop_academy/llm.py", ["ollama_http_client", "translate_errors", "ollama_think"]),
        ("src/slop_academy/tracing.py", ["span", "report_tool_call"]),
        ("src/slop_academy/citations.py", ["citation_problems"]),
        ("src/slop_academy/evals/trajectories.py", ["load_trajectories", "run_tool_calls"]),
        ("src/slop_academy/web/app.py", ["ENGINE_NOTES"]),
        ("tests/fake_ollama.py", ["ScriptedOllama", "chat_reply", "responses_reply"]),
    ],
)
def test_files_and_symbols_the_lab_points_at_exist(path: str, symbols: list[str]):
    page = base.read(LAB)
    assert f"`{path}" in page, path
    text = (ROOT / path).read_text(encoding="utf-8")
    for symbol in symbols:
        assert re.search(rf"^(?:def|class|async def)? ?{symbol}\b", text, re.M), (path, symbol)


def test_the_lab_asks_for_the_engine_it_measures():
    """The eval commands run an engine named `raw`, which the lab adds: the command check
    lets them through only for this page."""
    from test_docs_commands import ADDS

    assert ADDS[str(LAB.relative_to(ROOT))] == {"engine:raw"}
    block = base.section(base.read(LAB), "Eval command")
    assert "-e raw" in block and "./slop eval diff" in block
