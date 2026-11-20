"""The hooks lab 35's cache part builds on: the server's timings on every native call, tools
offered in a fixed order on `chat_once()`, and cache rates in a price table. The multi-turn
driver, the layouts it compares, the reuse estimate, the pricing and the payback turn are the
lab's to write. Fakes only."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
import yaml

from fake_ollama import chat_reply, tool_call
from slop_academy.errors import ConfigError
from slop_academy.evals.datasets import ToolSpec
from slop_academy.evals.prices import Price, load_prices
from slop_academy.ollama_api import Generation
from test_ollama_api import body, ollama  # noqa: F401  (a fixture)

# --- the server's timings ---------------------------------------------------------------------


def test_the_timings_come_back_in_milliseconds():
    g = Generation.from_wire(
        {
            "message": {"role": "assistant", "content": "ok"},
            "prompt_eval_count": 2087,
            "eval_count": 1,
            "done_reason": "stop",
            "prompt_eval_duration": 7_360_000,
            "eval_duration": 0,
            "load_duration": 114_600_000,
            "total_duration": 138_012_904,
        }
    )
    assert (g.prompt_tokens, g.prompt_eval_ms, g.eval_ms, g.load_ms) == (2087, 7.36, 0.0, 114.6)
    assert g.total_ms == pytest.approx(138.012904)
    assert g.tool_calls == ()


def test_a_reply_without_timings_has_none_rather_than_zero():
    g = Generation.from_wire({"response": "x", "prompt_eval_count": 3, "total_duration": True})
    assert (g.prompt_eval_ms, g.eval_ms, g.load_ms, g.total_ms) == (None, None, None, None)
    assert g == Generation("x", 3, None, None)


def test_the_fake_server_reply_carries_the_timings_the_real_one_sends():
    g = Generation.from_wire(chat_reply("hi", prompt_eval_count=500))
    assert (g.prompt_tokens, g.prompt_eval_ms, g.eval_ms) == (500, 20.0, 130.0)
    assert g.total_ms - g.eval_ms == 120.0  # the server's time before the first token


# --- tools in a fixed order -----------------------------------------------------------------

SEARCH = ToolSpec(
    name="search_docs",
    description="Search the documentation.",
    parameters={"type": "object", "properties": {"query": {"type": "string"}}},
)
NOTE = ToolSpec(
    name="save_note",
    description="Save a study note.",
    parameters={"type": "object", "properties": {"text": {"type": "string"}}},
)


def test_chat_once_sends_the_tools_in_the_order_given(ollama):  # noqa: F811
    client, log, routes = ollama
    routes["POST", "/api/chat"] = httpx.Response(200, json=chat_reply("fine"))
    messages = [{"role": "user", "content": "hi"}]
    client.chat_once("m", messages, tools=[NOTE.openai_tool(), SEARCH.openai_tool()])
    client.chat_once("m", messages, tools=[SEARCH.openai_tool(), NOTE.openai_tool()])
    first, second = (body(r)["tools"] for r in log)
    assert [t["function"]["name"] for t in first] == ["save_note", "search_docs"]
    assert [t["function"]["name"] for t in second] == ["search_docs", "save_note"]
    assert json.dumps(first, sort_keys=True) == json.dumps(second[::-1], sort_keys=True)


def test_chat_once_without_tools_sends_none(ollama):  # noqa: F811
    client, log, routes = ollama
    routes["POST", "/api/chat"] = httpx.Response(200, json=chat_reply("fine"))
    client.chat_once("m", [{"role": "user", "content": "hi"}])
    client.chat_once("m", [{"role": "user", "content": "hi"}], tools=[])
    assert all("tools" not in body(r) for r in log)


def test_a_tool_call_comes_back_on_the_generation(ollama):  # noqa: F811
    client, _log, routes = ollama
    call = tool_call("search_docs", {"query": "checkpointer"}, call_id="c1")
    routes["POST", "/api/chat"] = httpx.Response(200, json=chat_reply(tool_calls=[call]))
    g = client.chat_once("m", [{"role": "user", "content": "hi"}], tools=[SEARCH.openai_tool()])
    assert g.text == "" and g.tool_calls == (call,)
    assert g.tool_calls[0]["function"]["arguments"] == {"query": "checkpointer"}


# --- cache rates in a price table -----------------------------------------------------------


def write_table(tmp_path: Path, models: dict) -> Path:
    path = tmp_path / "prices.yaml"
    path.write_text(yaml.safe_dump({"as_of": "2026-01-01", "currency": "USD", "models": models}))
    return path


def test_a_table_can_carry_cache_rates(tmp_path):
    path = write_table(
        tmp_path,
        {
            "anthropic:claude-haiku-4-5": {
                "input": 1.0,
                "output": 5.0,
                "cache_write": 1.25,
                "cache_read": 0.1,
            },
            "openai:gpt-5-mini": {"input": 0.25, "output": 2.0, "cache_read": 0.025},
            "ollama:*": {"input": 0, "output": 0},
        },
    )
    table = load_prices(path)
    assert table.price_for("anthropic:claude-haiku-4-5") == Price(1.0, 5.0, 0.1, 1.25)
    assert table.price_for("openai:gpt-5-mini").cache_write is None  # no write surcharge
    assert table.price_for("ollama:m") == Price(0.0, 0.0)


@pytest.mark.parametrize(
    ("entry", "message"),
    [
        ({"input": 1, "output": 1, "cache_read": -0.1}, "cache_read must be a non-negative"),
        ({"input": 1, "output": 1, "cache_write": "1.25x"}, "cache_write must be a non-neg"),
        ({"input": 1, "output": 1, "cache_hours": 1}, "exactly `input` and `output`"),
        ({"input": 1, "cache_read": 0.1}, "exactly `input` and `output`"),
    ],
)
def test_bad_cache_rates_name_the_entry(tmp_path, entry, message):
    with pytest.raises(ConfigError, match=message) as exc:
        load_prices(write_table(tmp_path, {"google:gemini-2.5-flash": entry}))
    assert "google:gemini-2.5-flash" in str(exc.value)


def test_the_committed_table_has_no_cache_rates():
    """Copying the cache rates from the providers' pages, with a date, is part of the lab."""
    table = load_prices()
    assert all(p.cache_read is None and p.cache_write is None for p in table.models.values())
