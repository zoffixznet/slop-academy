"""The agent-loop page of the field guide keeps the sections a field-guide page promises,
points at code that exists, and still describes the installed frameworks the way they behave.

Every `path` or `path:Symbol` pointer must exist; every `SLOP_*` variable must be a setting;
every lab it sends the reader to must exist; the questions at the end come with answers. The
page says each framework path sends a thinking model's earlier thinking back in its own field
(`thinking` from ChatOllama and from LiteLLM under ADK, `reasoning` from PydanticAI), and that
the engines bound their loops at 12 model calls and 6 tool calls; those claims are pinned here
against the installed code, so an upgrade that changes them sends the reader back to the page."""

from __future__ import annotations

import asyncio
import re
from pathlib import Path

import pytest

from fake_ollama import ScriptedOllama
from slop_academy import llm
from slop_academy.config import Settings
from test_field_guide_whole import environment_names
from test_walkthroughs import symbol_exists

ROOT = Path(__file__).resolve().parents[1]
GUIDE = ROOT / "docs" / "field-guide"
PAGE = GUIDE / "agent-loop.md"
CITE_RE = re.compile(
    r"`((?:src|tests|evals|docs|ollama|scripts)/[\w./-]+?)(?::([A-Za-z_][\w.]*))?`"
)
SECTIONS = [
    "## The concept",
    "## Where this repo uses it",
    "## Trade-offs and alternatives",
    "## Common mistakes",
    "## How to debug it",
    "## In production",
    "## Questions you should be able to answer",
]
SUBSECTIONS = ["### The two API shapes", "### Reasoning across tool turns"]


@pytest.fixture(scope="module")
def text() -> str:
    return PAGE.read_text(encoding="utf-8")


def test_sections_in_order(text):
    assert [line for line in text.splitlines() if line.startswith("## ")] == SECTIONS
    concept = text.partition("## The concept")[2].partition("\n## ")[0]
    assert [line for line in concept.splitlines() if line.startswith("### ")] == SUBSECTIONS


def test_questions_have_answers(text):
    part = text.partition("## Questions you should be able to answer")[2]
    bullets = re.split(r"\n(?=- )", part.strip())
    assert len(bullets) >= 10
    for bullet in bullets:
        flat = " ".join(bullet.split())
        assert re.fullmatch(r"- \*\*[^*]+\?\*\* \S.{40,}", flat), flat[:80]


def test_pointers_resolve(text):
    cites = CITE_RE.findall(text)
    assert sum(1 for _, symbol in cites if symbol) >= 5
    missing = []
    for rel, symbol in cites:
        path = ROOT / rel
        if not path.exists():
            missing.append(rel)
        elif symbol and path.suffix == ".py" and not symbol_exists(path, symbol):
            missing.append(f"{rel}:{symbol}")
    assert not missing, missing


def test_settings_named_exist(text):
    fields = {name.upper() for name in Settings.model_fields} | environment_names()
    named = set(re.findall(r"\bSLOP_([A-Z0-9_]+)\b", text))
    assert named and named <= fields, sorted(named - fields)


def test_labs_named_exist(text):
    labs = set(re.findall(r"\b[Ll]abs? (\d{2})\b", text))
    assert "62" in labs
    for n in labs:
        assert list((ROOT / "docs" / "labs").glob(f"{n}-*.md")), n


def test_the_lab_and_the_neighbouring_pages_link_here():
    for page in (GUIDE / "tool-protocols.md", GUIDE / "reasoning-models.md"):
        assert "](agent-loop.md" in page.read_text(encoding="utf-8"), page.name
    lab = ROOT / "docs" / "labs" / "66-agent-loop-by-hand.md"
    assert "](../field-guide/agent-loop.md)" in lab.read_text(encoding="utf-8")


# --- what the page says the code does -----------------------------------------------------------


def test_the_engines_bound_their_loops_as_the_page_says(text):
    from slop_academy.engines import lc_agent, pydantic_ai
    from slop_academy.engines.adk import engine as adk_engine

    assert lc_agent._REQUEST_LIMIT == pydantic_ai._REQUEST_LIMIT == adk_engine._REQUEST_LIMIT == 12
    assert lc_agent._TOOL_CALLS_LIMIT == pydantic_ai._TOOL_CALLS_LIMIT == 6
    assert "`_REQUEST_LIMIT` (12)" in text and "`_TOOL_CALLS_LIMIT` (6)" in text


def test_chat_ollama_sends_earlier_thinking_back_as_thinking():
    from langchain_core.messages import AIMessage
    from langchain_ollama import ChatOllama

    turn = AIMessage(
        content="",
        additional_kwargs={"reasoning_content": "search for rrf first"},
        tool_calls=[{"name": "search_docs", "args": {"query": "rrf"}, "id": "c1"}],
    )
    sent = ChatOllama(model="m")._convert_messages_to_ollama_messages([turn])
    assert sent[0]["thinking"] == "search for rrf first"
    assert sent[0]["tool_calls"][0]["function"]["arguments"] == {"query": "rrf"}


def test_adk_and_litellm_send_thought_parts_back_as_thinking():
    llm.quiet_litellm()  # before litellm is imported: no download of its price table
    from google.adk.models.lite_llm import _content_to_message_param
    from google.genai import types
    from litellm.llms.ollama.chat.transformation import OllamaChatConfig

    content = types.Content(
        role="model",
        parts=[
            types.Part(text="search for rrf first", thought=True),
            types.Part(
                function_call=types.FunctionCall(name="search_docs", args={"query": "rrf"}, id="c1")
            ),
        ],
    )
    message = asyncio.run(_content_to_message_param(content))
    assert message["reasoning_content"] == "search for rrf first"
    body = OllamaChatConfig().transform_request("m", [message], {}, {}, {})
    assert body["messages"][0]["thinking"] == "search for rrf first"
    assert body["messages"][0]["tool_calls"][0]["function"]["arguments"] == {"query": "rrf"}


def _completion(message: dict, finish: str = "stop") -> dict:
    return {
        "id": "cmpl-1",
        "object": "chat.completion",
        "created": 0,
        "model": "m",
        "choices": [{"index": 0, "message": message, "finish_reason": finish}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    }


def test_pydantic_ai_sends_earlier_thinking_back_as_reasoning(monkeypatch):
    import pydantic_ai.models
    from pydantic_ai import Agent

    monkeypatch.setattr(pydantic_ai.models, "ALLOW_MODEL_REQUESTS", True)
    call = {
        "id": "call_1",
        "index": 0,
        "type": "function",
        "function": {"name": "search_docs", "arguments": '{"query": "rrf"}'},
    }
    fake = ScriptedOllama(
        _completion(
            {"role": "assistant", "content": "", "reasoning": "search first", "tool_calls": [call]},
            "tool_calls",
        ),
        _completion({"role": "assistant", "content": "RRF sums reciprocal ranks."}),
        path="/v1/chat/completions",
    )
    s = Settings()
    with llm.model_transport(fake):
        agent = Agent(llm.pydantic_ai_model(s.chat, s, reasoning="on"))

    @agent.tool_plain
    def search_docs(query: str) -> str:
        return "RRF sums 1/(k+rank)."

    assert agent.run_sync("What is RRF?").output == "RRF sums reciprocal ranks."
    sent = [m for m in fake.bodies[1]["messages"] if m["role"] == "assistant"]
    assert sent[0]["reasoning"] == "search first"
    assert sent[0]["tool_calls"][0]["id"] == "call_1"
