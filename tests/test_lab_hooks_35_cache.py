"""The hooks lab 35's cache part builds on: the server's timings on every native call, tools
offered in a fixed order on `chat_once()`, and cache rates in a price table. The multi-turn
driver, the layouts it compares, the reuse estimate, the pricing and the payback turn are the
lab's to write. Fakes only."""

from __future__ import annotations

import json
import re
from pathlib import Path

import httpx
import pytest
import yaml

import test_lab_pages_27_38 as base
from fake_ollama import chat_reply, tool_call
from slop_academy.errors import ConfigError
from slop_academy.evals.datasets import ToolSpec
from slop_academy.evals.prices import Price, load_prices
from slop_academy.ollama_api import Generation
from test_ollama_api import body, ollama  # noqa: F401  (a fixture)

ROOT = Path(__file__).resolve().parents[1]
LAB = ROOT / "docs" / "labs" / "35-context-engineering.md"
GUIDE = ROOT / "docs" / "field-guide"
PART = "Part 2: cache-aware prompt design for multi-turn agents"
SECTION = "Prompt caching across turns"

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


# --- the lab page and the field guide -------------------------------------------------------


def part(name: str) -> str:
    text = base.read(LAB).partition(f"## {PART}\n")[2]
    m = re.search(rf"^### {re.escape(name)}\n(.*?)(?=^### |^---|\Z)", text, re.M | re.S)
    assert m, name
    return " ".join(m.group(1).split())


def test_the_second_part_has_the_lab_shape():
    text = base.read(LAB)
    assert text.index("## Checkpoint questions") < text.index(f"## {PART}")
    found = re.findall(r"^### (.+)$", text.partition(f"## {PART}\n")[2], re.M)
    assert found == [
        "Goal",
        "Background",
        "Where to work",
        "Hints",
        "Measurement",
        "Stretch goal",
        "Checkpoint questions",
    ]
    questions = re.findall(r"^(\d+)\. ", text.partition(f"## {PART}\n")[2], re.M)
    assert questions == ["1", "2", "3"]
    assert f"](#{base.github_anchor(PART)})" in base.section(text, "Goal")


def test_the_second_part_names_the_layouts_and_the_measurements():
    goal = part("Goal")
    for needle in ("conversations.yaml", "stable", "timestamp", "reordered tools", "trimmed"):
        assert needle in goal, needle
    assert "summarized" in goal and "pays back" in goal
    measurement = part("Measurement")
    for needle in ("reused share", "paired_bootstrap()", "server log", "with caching and without"):
        assert needle in measurement, needle
    assert "llama-server" in part("Stretch goal") and "extra_middleware()" in part("Stretch goal")


def test_the_second_part_points_at_the_hooks_it_builds_on():
    where = part("Background") + part("Where to work")
    for needle in (
        "`OllamaClient.chat_once()`",
        "`prompt_eval_ms`",
        "`total_ms`",
        "`tools`",
        "`ToolSpec.openai_tool()`",
        "`load_conversations()`",
        "`load_prices()`",
        "`cache_read`",
        "`cache_write`",
        "`chat_reply()`",
    ):
        assert needle in where, needle


def test_the_time_lines_cover_both_parts():
    times = " ".join(base.section(base.read(LAB), "Time and requirements").split())
    assert re.search(r"About \d+ hours hands-on: \d+ for part 1 .* \d+ for part 2", times)
    assert "Part 2 is about 30 minutes" in times and "no judge" in times


def test_the_lab_leaves_the_cache_work_to_the_learner():
    """The hooks report and accept rates; nothing drives a conversation, lays out a prompt for
    the cache, estimates reuse or prices cached tokens."""
    source = "\n".join(p.read_text(encoding="utf-8") for p in sorted((ROOT / "src").rglob("*.py")))
    for name in ("estimate_reuse", "reused_tokens", "price_turn", "payback", "cache_cost"):
        assert not re.search(rf"^\s*(?:def|class)\s+\w*{name}\w*\b", source, re.M), name
    assert not list((ROOT / "scripts").glob("lab35*"))
    assert not hasattr(Price, "cost")


def test_the_field_guide_section_and_its_questions():
    page = base.read(GUIDE / "context-engineering.md")
    assert (
        page.index("## What labs 25 and 35 add".replace("## ", "### "))
        < page.index(f"## {SECTION}")
        < page.index("## Trade-offs and alternatives")
    )
    body = " ".join(base.section(page, SECTION).split())
    for needle in (
        "prompt_eval_count",
        "cached n_tokens",
        "cache_creation_input_tokens",
        "cache_read_input_tokens",
        "cached_tokens",
        "cache-safe forking",
        "payback turn",
    ):
        assert needle in body, needle
    questions = " ".join(base.section(page, "Questions you should be able to answer").split())
    assert "prompt_eval_count" in questions and "pay for itself" in questions
    assert f"(#{base.github_anchor(SECTION)})" in page


def test_the_payback_example_adds_up():
    """The worked example in the section: K kept, R removed, reads at 0.1, writes at 1.25,
    output at five times the input rate; a summarizer that reads 6,000 cached tokens and writes
    300."""
    k, r, read, write = 1500, 4500, 0.1, 1.25
    summarizer = 6000 * read + 300 * 5
    one_off = k * (write - read) + summarizer
    saving = r * read
    assert (summarizer, saving) == (2100, 450)
    assert round(one_off, -2) == 3800 and one_off / saving == pytest.approx(8.5)
    # Turn by turn from the compaction: the first turn pays the miss and the summarizer and
    # already sends the shorter prompt; the running cost against not compacting turns
    # negative on the ninth.
    behind = [k * write + summarizer - (k + r) * read]
    while behind[-1] > 0:
        behind.append(behind[-1] - saving)
    assert len(behind) == 9
    assert 7500 / 4500 < 2  # no cache: the summarizer's 7,500 against 4,500 a turn
    body = " ".join(base.section(base.read(GUIDE / "context-engineering.md"), SECTION).split())
    assert "about 3,800u" in body and "on the ninth turn after it" in body
    assert "8.5" in body and "under two" in body


def test_the_guide_and_the_hint_price_compaction_the_same_way():
    """Both count the payback turn from the compaction, with the turn that pays the miss as the
    first turn that saves; a one-off cost net of that turn's saving would be a turn short."""
    guide = " ".join(base.section(base.read(GUIDE / "context-engineering.md"), SECTION).split())
    hints = part("Hints")
    assert "`K × (w − r) + S`" in guide and "(K + R) × r" not in guide
    assert "`M × (write price − read price) + S`" in hints
    for text in (guide, hints):
        assert "counted from the compaction" in text


def test_the_low_budget_hint_fires_on_the_third_turn_not_the_second():
    """With tools in the request the second turn is about 3,400 tokens, so a budget of 3,000
    trims the whole history on every follow-up and both trim modes do the same thing."""
    hints = part("Hints")
    assert "about 4,000" in hints and "second turn through and fires on the third" in hints
    assert "about 3,000 tokens, which the third turn" not in hints
