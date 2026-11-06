"""The stop-and-continue thinking budget (thinking_budget.py), against a fake Ollama.

The fake streams thinking one chunk per line, as Ollama does, and counts the lines it was
asked for, so a test can see the stream was cut at the budget rather than read to the end."""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest
from pydantic import ValidationError

from fakes import answer_json
from slop_academy import llm
from slop_academy.config import Settings
from slop_academy.engines.base import build_engine
from slop_academy.evals.experiments import SETTING_KEYS
from slop_academy.thinking_budget import (
    CLOSE,
    ThinkingBudgetTransport,
    budgeted_chat,
    render_chatml,
)

MSGS = [
    {"role": "system", "content": "Answer from the excerpts."},
    {"role": "user", "content": "What is 17 * 23?"},
]


class FakeOllama:
    """`/api/chat` streams `think` thinking chunks then the answer; `/api/generate` answers a
    raw continuation with `answer`. Everything it was sent is kept."""

    def __init__(self, think: int, answer: str = "391", raw_answer: str = "391"):
        self.think, self.answer, self.raw_answer = think, answer, raw_answer
        self.requests: list[tuple[str, dict]] = []
        self.lines_read = 0
        self.transport = httpx.MockTransport(self._handle)

    def _lines(self):
        for i in range(self.think):
            self.lines_read += 1
            yield _line({"message": {"role": "assistant", "content": "", "thinking": f"t{i} "}})
        self.lines_read += 1
        yield _line({"message": {"role": "assistant", "content": self.answer}})
        self.lines_read += 1
        yield _line(
            {
                "message": {"role": "assistant", "content": ""},
                "done": True,
                "done_reason": "stop",
                "prompt_eval_count": 50,
                "eval_count": self.think + 3,
            }
        )

    def _handle(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.read() or b"{}")
        self.requests.append((request.url.path, body))
        if request.url.path == "/api/chat":
            return httpx.Response(200, content=self._lines())
        if request.url.path == "/api/generate":
            return httpx.Response(
                200,
                json={
                    "response": self.raw_answer,
                    "done": True,
                    "done_reason": "stop",
                    "prompt_eval_count": 70,
                    "eval_count": 4,
                },
            )
        return httpx.Response(404)


def _line(obj: dict) -> bytes:
    return (
        json.dumps({"model": "slop-qwen3-4b", "created_at": "", "done": False, **obj}).encode()
        + b"\n"
    )


def _client(fake: FakeOllama) -> httpx.Client:
    return httpx.Client(transport=fake.transport, base_url="http://ollama")


def _body(**extra) -> dict:
    return {
        "model": "slop-qwen3-4b",
        "messages": MSGS,
        "think": True,
        "stream": True,
        "format": {"type": "object"},
        "options": {"temperature": 0.1, "num_predict": 2048},
        **extra,
    }


# --- the budget -----------------------------------------------------------------------------


def test_the_stream_is_cut_at_the_budget_and_the_turn_continued_raw():
    fake = FakeOllama(think=50)
    reply = budgeted_chat(_client(fake), _body(), budget=10)
    assert fake.lines_read <= 11  # stopped reading the stream at the budget
    (path1, first), (path2, second) = fake.requests
    assert path1 == "/api/chat" and first["think"] is True and first["stream"] is True
    assert path2 == "/api/generate" and second["raw"] is True and second["stream"] is False
    partial = "".join(f"t{i} " for i in range(10)).rstrip()
    assert second["prompt"] == render_chatml(MSGS) + partial + CLOSE + "</think>\n\n"
    # The answer call keeps the request's schema and options, and sends no think flag.
    assert second["format"] == {"type": "object"} and second["options"]["num_predict"] == 2048
    assert "think" not in second
    assert (reply.calls, reply.cut, reply.content) == (2, True, "391")
    assert reply.thinking == partial + CLOSE
    assert (reply.thinking_tokens, reply.answer_tokens, reply.output_tokens) == (10, 4, 14)
    assert reply.prompt_tokens == 70


def test_a_model_that_stops_thinking_early_costs_one_call():
    fake = FakeOllama(think=5)
    reply = budgeted_chat(_client(fake), _body(format=None), budget=10)
    assert [p for p, _ in fake.requests] == ["/api/chat"]
    assert (reply.calls, reply.cut, reply.content) == (1, False, "391")
    assert reply.thinking == "".join(f"t{i} " for i in range(5))
    # Without a format Ollama's eval_count is thinking and answer (5 + 3); under a format it
    # is the answer alone, and the reply adds the streamed thinking back.
    assert (reply.thinking_tokens, reply.answer_tokens, reply.prompt_tokens) == (5, 3, 50)
    fake.requests.clear()
    reply = budgeted_chat(_client(fake), _body(), budget=10)
    assert reply.answer_tokens == 8 and reply.output_tokens == 13


def test_the_renderer_follows_the_qwen3_template():
    history = [
        *MSGS,
        {"role": "assistant", "content": '{"answer": "x"}', "thinking": "dropped"},
        {"role": "user", "content": "Cite an excerpt."},
        {"role": "tool", "content": "chunk 3"},
    ]
    assert render_chatml(history) == (
        "<|im_start|>system\nAnswer from the excerpts.\n\n<|im_end|>\n"
        "<|im_start|>user\nWhat is 17 * 23?<|im_end|>\n"
        '<|im_start|>assistant\n{"answer": "x"}<|im_end|>\n'
        "<|im_start|>user\nCite an excerpt.<|im_end|>\n"
        "<|im_start|>user\n<tool_response>\nchunk 3\n</tool_response><|im_end|>\n"
        "<|im_start|>assistant\n<think>\n"
    )
    no_system = render_chatml(MSGS[1:])
    assert no_system.startswith("<|im_start|>user\n")


def test_a_budget_below_one_is_refused():
    with pytest.raises(ValueError):
        ThinkingBudgetTransport(0)


# --- the transport --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "body",
    [
        _body(think=False),
        _body(think=None),
        _body(tools=[{"type": "function", "function": {"name": "search_docs"}}]),
    ],
)
def test_requests_without_thinking_or_with_tools_pass_through(body):
    fake = FakeOllama(think=50)
    t = ThinkingBudgetTransport(10, inner=fake.transport)
    with httpx.Client(transport=t, base_url="http://ollama") as client:
        resp = client.post("/api/chat", json=body)
    assert resp.status_code == 200 and len(fake.requests) == 1
    assert fake.lines_read == 52  # read to the end: no budget


def test_the_transport_answers_in_the_shape_chatollama_reads():
    fake = FakeOllama(think=50)
    t = ThinkingBudgetTransport(10, inner=fake.transport)
    with httpx.Client(transport=t, base_url="http://ollama") as client:
        lines = [json.loads(x) for x in client.post("/api/chat", json=_body()).text.splitlines()]
        single = client.post("/api/chat", json=_body(stream=False)).json()
    assert lines[0]["message"]["content"] == "391" and not lines[0]["done"]
    assert lines[1]["done"] and lines[1]["eval_count"] == 14
    assert single["done"] and single["message"]["thinking"].endswith(CLOSE)


def _settings(**update) -> Settings:
    return Settings().model_copy(update=update)


def test_langchain_model_gets_the_budget_only_when_thinking():
    fake = FakeOllama(think=50, answer="391", raw_answer="391")
    s = _settings(thinking_budget=8)
    with llm.model_transport(fake.transport):
        on = llm.langchain_chat_model(s.chat, s, reasoning="on")
        off = llm.langchain_chat_model(s.chat, s, reasoning="off")
    reply = on.invoke("What is 17 * 23?")
    assert reply.content == "391"
    assert llm.thinking_from_langchain(reply).endswith(CLOSE)
    assert reply.usage_metadata["output_tokens"] == 8 + 4  # thinking + answer
    assert [p for p, _ in fake.requests] == ["/api/chat", "/api/generate"]

    fake.requests.clear()
    off.invoke("What is 17 * 23?")
    assert [p for p, _ in fake.requests] == ["/api/chat"]
    assert fake.requests[0][1]["think"] is False


def test_the_async_path_gets_the_budget_too():
    fake = FakeOllama(think=50)
    s = _settings(thinking_budget=8)
    with llm.model_transport(fake.transport):
        model = llm.langchain_chat_model(s.chat, s, reasoning="high")
    reply = asyncio.run(model.ainvoke("What is 17 * 23?"))
    assert reply.content == "391" and [p for p, _ in fake.requests][-1] == "/api/generate"


def test_the_chain_engine_records_the_budgeted_thinking(runtime):
    top = runtime.retriever.search("How does interrupt and Command resume work in LangGraph?")[0]
    answer = json.dumps(answer_json(top.chunk))
    fake = FakeOllama(think=40, answer=answer, raw_answer=answer)
    runtime.settings = runtime.settings.model_copy(
        update={"reasoning": "on", "thinking_budget": 16}
    )
    with llm.model_transport(fake.transport):
        engine = build_engine("chain", runtime)
    result = engine.answer("How does interrupt and Command resume work in LangGraph?")
    assert result.status == "answered", result.error
    assert len(result.thinking) == 1 and result.thinking[0].endswith(CLOSE)
    assert result.usage.output_tokens == 16 + 4
    second = fake.requests[1][1]
    assert second["raw"] and "excerpt" in second["prompt"].lower()


# --- the settings ---------------------------------------------------------------------------


def test_budget_and_judge_temperature_are_settings_the_records_carry(monkeypatch):
    assert Settings().thinking_budget is None and Settings().judge_temperature is None
    monkeypatch.setenv("SLOP_THINKING_BUDGET", "512")
    monkeypatch.setenv("SLOP_JUDGE_TEMPERATURE", "0.1")
    s = Settings()
    assert s.thinking_budget == 512 and s.judge_temperature == 0.1
    with pytest.raises(ValidationError):
        Settings(thinking_budget=0)
    assert {"thinking_budget", "judge_temperature"} <= set(SETTING_KEYS)


def test_the_judge_keeps_its_own_temperature():
    from slop_academy.cli import _judge_for

    s = _settings(temperature=0.6, judge_temperature=0.1)
    assert _judge_for(s, True).settings["temperature"] == 0.1
    assert _judge_for(_settings(temperature=0.6), True).settings["temperature"] == 0.6


def test_the_hybrid_tag_closes_an_empty_think_block_when_thinking_is_off():
    """qwen3:4b's own template always opens `<think>`, so `think: false` only stopped Ollama
    from separating the thinking. The derived tag's template closes an empty block instead,
    as Qwen's template does with enable_thinking=False, and keeps the opened block for on."""
    from slop_academy.config import checkout_root

    text = (checkout_root() / "ollama" / "optional" / "slop-qwen3-4b.Modelfile").read_text()
    assert "FROM qwen3:4b\n" in text and "PARAMETER num_ctx 8192" in text
    assert (
        "{{ if and $.IsThinkSet (not $.Think) }}<think>\n\n</think>\n\n{{ else }}<think>\n" in text
    )
    assert llm.DERIVED_TAG_BASES["slop-qwen3-4b"] == "qwen3:4b"
