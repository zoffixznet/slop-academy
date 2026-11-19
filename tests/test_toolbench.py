"""The benchmark's six paths against a fake Ollama (an httpx MockTransport answering both the
native `/api/chat` and the OpenAI-compatible `/v1/chat/completions`), the JSON-mode reply
format, the wire parser, and the harness's tables."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import httpx
import pytest

from slop_academy.config import Settings
from slop_academy.evals.datasets import ToolSpec
from slop_academy.evals.toolbench import (
    PATHS,
    SYSTEM_PROMPT,
    Exchange,
    Response,
    json_mode_prompt,
    parse_exchange,
    reply_schema,
    report_json_reply,
    run_case,
    wire_calls,
)
from slop_academy.tracing import capture_tool_calls

ROOT = Path(__file__).resolve().parents[1]
WEATHER = ToolSpec(
    name="get_weather",
    description="Weather for a city.",
    parameters={
        "type": "object",
        "properties": {"city": {"type": "string"}},
        "required": ["city"],
    },
)
STOCK = ToolSpec(
    name="get_stock_price",
    description="Price of a stock.",
    parameters={"type": "object", "properties": {"symbol": {"type": "string"}}},
)
TOOLS = [WEATHER, STOCK]


class FakeOllama:
    """Answers each chat request with the next scripted turn: `(calls, text)`, where calls are
    `(name, arguments)` pairs. Native requests get the calls as tool calls; JSON-mode requests
    (`format` or `response_format`) get them inside the reply object."""

    def __init__(self, *turns):
        self.turns = list(turns) or [([("get_weather", {"city": "Paris"})], "")]
        self.requests: list[tuple[str, dict]] = []
        self.transport = httpx.MockTransport(self.handle)

    def _next(self):
        return self.turns.pop(0) if len(self.turns) > 1 else self.turns[0]

    def handle(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content or b"{}")
        self.requests.append((request.url.path, body))
        calls, text = self._next()
        json_mode = "format" in body or "response_format" in body
        if json_mode:
            reply = {"calls": [{"name": n, "arguments": a} for n, a in calls], "message": text}
            text, calls = json.dumps(reply), []
        if request.url.path == "/v1/chat/completions":
            message = {"role": "assistant", "content": text or None}
            if calls:
                message["tool_calls"] = [
                    {
                        "id": f"call_{i}",
                        "type": "function",
                        "function": {
                            "name": n,
                            "arguments": a if isinstance(a, str) else json.dumps(a),
                        },
                    }
                    for i, (n, a) in enumerate(calls)
                ]
            return httpx.Response(
                200,
                json={
                    "id": "chatcmpl-1",
                    "object": "chat.completion",
                    "created": 0,
                    "model": body.get("model", "m"),
                    "choices": [
                        {
                            "index": 0,
                            "message": message,
                            "finish_reason": "tool_calls" if calls else "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 11, "completion_tokens": 3, "total_tokens": 14},
                },
            )
        message = {"role": "assistant", "content": text}
        if calls:
            message["tool_calls"] = [{"function": {"name": n, "arguments": a}} for n, a in calls]
        payload = {
            "model": body.get("model", "m"),
            "created_at": "2026-01-01T00:00:00Z",
            "message": message,
            "done": True,
            "done_reason": "stop",
            "prompt_eval_count": 11,
            "eval_count": 3,
        }
        if body.get("stream"):
            return httpx.Response(200, content=json.dumps(payload) + "\n")
        return httpx.Response(200, json=payload)


@pytest.fixture
def allow_pydantic_ai(monkeypatch):
    import pydantic_ai.models

    monkeypatch.setattr(pydantic_ai.models, "ALLOW_MODEL_REQUESTS", True)


@pytest.fixture
def bench_settings(settings) -> Settings:
    return settings.model_copy(
        update={"temperature": 0.0, "ollama_base_url": "http://ollama.invalid:11434"}
    )


def _run(path_name, settings, fake, style="native", question="Weather in Paris?", tools=TOOLS):
    path = PATHS[path_name](settings, 7, transport=fake.transport)
    calls, response, _ = run_case(path, question, tools, style, lambda: 0.0)
    return calls, response


@pytest.mark.parametrize("style", ["native", "json"])
@pytest.mark.parametrize("path_name", list(PATHS))
def test_every_path_reports_the_call_it_was_handed(
    path_name, style, bench_settings, allow_pydantic_ai
):
    fake = FakeOllama()
    calls, response = _run(path_name, bench_settings, fake, style)
    assert response.error == ""
    assert [(c.name, c.arguments, c.source) for c in calls] == [
        ("get_weather", {"city": "Paris"}, path_name)
    ]
    path, body = fake.requests[0]
    assert path == ("/v1/chat/completions" if path_name == "pydantic-ai" else "/api/chat")
    # The same prompt, temperature and seed on every path.
    system = SYSTEM_PROMPT if style == "native" else json_mode_prompt(TOOLS)
    first = body["messages"][0]
    assert (first["role"], first["content"]) == ("system", system)
    assert body["messages"][-1]["content"] == "Weather in Paris?"
    options = body.get("options", body)
    assert options["temperature"] == 0 and options["seed"] == 7
    if path != "/v1/chat/completions":
        assert body.get("think") is False
    sent_tools = [t["function"]["name"] for t in body.get("tools") or []]
    assert sent_tools == (["get_weather", "get_stock_price"] if style == "native" else [])


@pytest.mark.parametrize("path_name", list(PATHS))
def test_a_question_back_is_a_reply_without_calls(path_name, bench_settings, allow_pydantic_ai):
    fake = FakeOllama(([], "Which city?"))
    calls, response = _run(path_name, bench_settings, fake)
    assert calls == [] and response.error == ""
    assert response.reply == "Which city?"


def test_json_mode_constrains_names_to_the_offered_tools(bench_settings):
    fake = FakeOllama()
    _run("raw", bench_settings, fake, "json")
    schema = fake.requests[0][1]["format"]
    assert schema == reply_schema(TOOLS)
    assert schema["properties"]["calls"]["items"]["properties"]["name"]["enum"] == [
        "get_weather",
        "get_stock_price",
    ]
    assert "message" in schema["required"]


def test_litellm_sends_the_schema_as_ollamas_format(bench_settings):
    fake = FakeOllama()
    _run("litellm", bench_settings, fake, "json")
    assert fake.requests[0][1]["format"]["properties"]["calls"]["type"] == "array"


def test_adk_repairs_python_literal_arguments_the_raw_path_reports_as_they_came(bench_settings):
    fake = FakeOllama(([("get_weather", "{'city': 'Paris'}")], ""))
    raw, _ = _run("raw", bench_settings, fake)
    adk, _ = _run("adk", bench_settings, fake)
    assert raw[0].arguments is None and "not valid JSON" in raw[0].error
    assert adk[0].arguments == {"city": "Paris"}


def test_adk_turns_a_json_object_in_the_text_into_a_call(bench_settings):
    text = json.dumps({"name": "get_weather", "arguments": {"city": "Paris"}})
    fake = FakeOllama(([], text))
    raw, _ = _run("raw", bench_settings, fake)
    adk, _ = _run("adk", bench_settings, fake)
    assert raw == []
    assert [(c.name, c.arguments) for c in adk] == [("get_weather", {"city": "Paris"})]


def test_pydantic_ai_retries_an_unknown_tool_and_reports_only_the_final_calls(
    bench_settings, allow_pydantic_ai
):
    fake = FakeOllama(
        ([("get_forecast", {"city": "Paris"})], ""), ([("get_weather", {"city": "Paris"})], "")
    )
    calls, response = _run("pydantic-ai", bench_settings, fake)
    assert [c.name for c in calls] == ["get_weather"]
    assert response.model_requests == 2 and len(fake.requests) == 2


def test_langgraph_records_the_tool_nodes_verdicts(bench_settings):
    fake = FakeOllama(
        ([("get_weather", {"city": 3}), ("get_forecast", {"city": "Paris"})], ""),
    )
    calls, response = _run("langgraph", bench_settings, fake)
    assert [c.name for c in calls] == ["get_weather", "get_forecast"]
    verdicts = {v["name"]: v for v in response.extra["tool_node"]}
    # A JSON-Schema stub is not validated, so the wrong type runs; an unknown name does not.
    assert verdicts["get_weather"]["status"] == "success"
    assert verdicts["get_forecast"]["status"] == "error"
    assert "is not a valid tool" in verdicts["get_forecast"]["content"]


def test_a_framework_failure_is_the_responses_error(bench_settings):
    path = PATHS["raw"](
        bench_settings, 1, transport=httpx.MockTransport(lambda r: httpx.Response(500))
    )
    _, response, _ = run_case(path, "q", TOOLS, "native", lambda: 0.0)
    assert response.error.startswith("HTTPStatusError")
    with pytest.raises(ValueError):
        path.run("q", TOOLS, "xml")


def test_report_json_reply_reports_calls_and_flags_bad_replies():
    with capture_tool_calls() as calls:
        ok = report_json_reply(
            '{"calls": [{"name": "f", "arguments": {"a": 1}}], "message": "x"}', "s"
        )
    assert ok == Response(reply="x") and [(c.name, c.arguments) for c in calls] == [("f", {"a": 1})]
    assert "not JSON" in report_json_reply("calls: none", "s").error
    assert "not a {calls, message}" in report_json_reply('{"calls": "f"}', "s").error
    with capture_tool_calls() as calls:
        report_json_reply({"calls": [{"name": "f", "arguments": "{'a': 1}"}], "message": ""}, "s")
    assert calls[0].arguments is None


def test_the_wire_parser_reads_both_apis():
    native = Exchange(
        "/api/chat",
        {},
        200,
        "\n".join(
            json.dumps(x)
            for x in (
                {
                    "message": {
                        "content": "",
                        "tool_calls": [{"function": {"name": "f", "arguments": {"a": 1}}}],
                    }
                },
                {"message": {"content": "ok"}, "done": True, "prompt_eval_count": 42},
            )
        ),
    )
    turn = parse_exchange(native)
    assert turn.calls == [("f", {"a": 1})] and turn.content == "ok" and turn.prompt_tokens == 42
    v1 = Exchange(
        "/v1/chat/completions",
        {},
        200,
        json.dumps(
            {
                "choices": [
                    {
                        "message": {
                            "content": None,
                            "tool_calls": [{"function": {"name": "f", "arguments": '{"a": 1}'}}],
                        }
                    }
                ],
                "usage": {"prompt_tokens": 9},
            }
        ),
    )
    turn = parse_exchange(v1)
    assert turn.calls == [("f", '{"a": 1}')] and turn.prompt_tokens == 9
    calls, response = wire_calls(turn, "native")
    assert [(c.name, c.arguments, c.source) for c in calls] == [("f", {"a": 1}, "wire")]
    json_turn = parse_exchange(
        Exchange(
            "/api/chat",
            {},
            200,
            json.dumps({"message": {"content": '{"calls": [], "message": "Which?"}'}}),
        )
    )
    calls, response = wire_calls(json_turn, "json")
    assert calls == [] and response.reply == "Which?"


def _script():
    spec = importlib.util.spec_from_file_location("tool_bench", ROOT / "scripts" / "tool_bench.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # its dataclasses look their module up while being built
    spec.loader.exec_module(module)
    return module


def test_the_harness_prints_rates_paired_differences_and_categories():
    bench = _script()
    records = []
    for path in ("raw", "adk"):
        for i in range(4):
            ok = path == "adk" or i < 2
            records.append(
                {
                    "path": path,
                    "style": "native",
                    "case_id": f"c{i}",
                    "category": "simple",
                    "repeat": 0,
                    "latency_s": 0.5,
                    "scores": {"correct": ok, "schema_valid": True},
                    "wire_scores": {"correct": i < 2},
                }
            )
    text = bench.report(records)
    assert "| raw | native | 0.50 [" in text
    assert "| adk | native | +0.50 [" in text
    assert "| simple |" in text


def test_the_harness_rescores_stored_records():
    bench = _script()
    from slop_academy.evals.datasets import load_dataset

    ds = load_dataset("toolcall")
    case = ds.cases[0]
    exp = case.expected_calls[0]
    rec = {
        "case_id": case.id,
        "calls": [
            {
                "name": exp.name,
                "arguments": exp.arguments,
                "raw_arguments": json.dumps(exp.arguments),
            }
        ],
        "reply": "",
        "error": "",
        "wire_calls": [],
        "wire_reply": "",
    }
    bench.rescore([rec], ds)
    assert rec["scores"]["correct"] is True and rec["wire_scores"]["correct"] is False


ORDER = ToolSpec(
    name="place_order",
    description="Order products.",
    parameters={
        "type": "object",
        "properties": {
            "quantity": {"type": "integer", "minimum": 1, "default": 1},
            "address": {
                "type": "object",
                "properties": {"city": {"type": "string"}, "postcode": {"type": "string"}},
                "required": ["city", "postcode"],
            },
        },
        "required": ["address"],
    },
)


@pytest.mark.parametrize("path_name", list(PATHS))
def test_every_native_path_sends_a_nested_schema_whole(
    path_name, bench_settings, allow_pydantic_ai
):
    """The `ollama` client used to drop every keyword its `Property` model does not declare,
    so `ChatOllama` sent `address` as a bare object (`keep_ollama_tool_schemas()`)."""
    fake = FakeOllama(([], "ok"))
    _run(path_name, bench_settings, fake, tools=[ORDER])
    sent = fake.requests[0][1]["tools"][0]["function"]["parameters"]
    assert sent["properties"]["address"] == ORDER.parameters["properties"]["address"]
    assert sent["properties"]["quantity"]["minimum"] == 1
