"""The hooks lab 62 builds its tool-calling benchmark on, and the lab page itself.

`kind: toolcall` datasets load as a `ToolCallSet` whose cases are checked against their
category and against the tools' schemas, and `slop eval run` refuses them. `report_tool_call()`
and `capture_tool_calls()` record the calls a model emitted, parsed strictly, in every open
capture and as a span event when tracing is on. Neither changes what an engine does."""

from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path

import pytest
import yaml
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

import test_lab_pages_27_38 as base
from slop_academy import tracing
from slop_academy.config import Settings
from slop_academy.errors import EvalError
from slop_academy.evals.datasets import (
    NO_CALL_CATEGORIES,
    ToolCallSet,
    ToolSpec,
    load_dataset,
)
from slop_academy.evals.runner import run_eval
from slop_academy.schemas import EmittedToolCall

ROOT = Path(__file__).resolve().parents[1]
LAB = ROOT / "docs" / "labs" / "62-tool-calling-benchmark.md"
GUIDE = ROOT / "docs" / "field-guide"

WEATHER = {
    "name": "get_weather",
    "description": "Current weather for a city.",
    "parameters": {
        "type": "object",
        "properties": {
            "city": {"type": "string"},
            "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
        },
        "required": ["city"],
    },
}
FLIGHT = {
    "name": "book_flight",
    "description": "Book a flight.",
    "parameters": {
        "type": "object",
        "properties": {
            "origin": {"type": "string"},
            "destination": {"type": "string"},
            "date": {"type": "string"},
        },
        "required": ["origin", "destination", "date"],
    },
}
EVENT = {
    "name": "create_event",
    "description": "Create a calendar event.",
    "parameters": {
        "type": "object",
        "properties": {
            "title": {"type": "string"},
            "attendees": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {"name": {"type": "string"}, "email": {"type": "string"}},
                },
            },
        },
        "required": ["title", "attendees"],
    },
}


def weather(city: str, **more) -> dict:
    return {"name": "get_weather", "arguments": {"city": city, **more}}


def valid_cases() -> list[dict]:
    return [
        {
            "id": "s1",
            "question": "Weather in Lisbon?",
            "category": "simple",
            "tools": ["get_weather"],
            "expected_calls": [weather("Lisbon", unit="celsius")],
        },
        {
            "id": "m1",
            "question": "Book Lisbon to Rome on 2026-03-02.",
            "category": "multiple",
            "tools": ["get_weather", "book_flight"],
            "expected_calls": [
                {
                    "name": "book_flight",
                    "arguments": {"origin": "Lisbon", "destination": "Rome", "date": "2026-03-02"},
                }
            ],
        },
        {
            "id": "p1",
            "question": "Weather in Paris and Tokyo?",
            "category": "parallel",
            "tools": ["get_weather"],
            "expected_calls": [weather("Paris"), weather("Tokyo")],
        },
        {
            "id": "a1",
            "question": "Book me a flight to Rome.",
            "category": "missing_argument",
            "tools": ["book_flight"],
        },
        {
            "id": "i1",
            "question": "Who wrote Hamlet?",
            "category": "irrelevant",
            "tools": ["get_weather", "book_flight"],
        },
        {
            "id": "n1",
            "question": "Create 'Sync' with Jane Doe.",
            "category": "nested",
            "tools": ["create_event"],
            "expected_calls": [
                {
                    "name": "create_event",
                    "arguments": {
                        "title": "Sync",
                        "attendees": [{"name": "Jane Doe", "email": "jane.doe@example.com"}],
                    },
                    "alternatives": {"title": ["sync"]},
                }
            ],
        },
    ]


def write_set(tmp_path: Path, cases: list[dict] | None = None, tools: list[dict] | None = None):
    path = tmp_path / "toolcall.yaml"
    data = {
        "kind": "toolcall",
        "name": "toolcall",
        "tools": tools if tools is not None else [WEATHER, FLIGHT, EVENT],
        "cases": cases if cases is not None else valid_cases(),
    }
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return path


# --- the dataset kind -------------------------------------------------------------------------


def test_a_toolcall_set_loads_with_its_tools_and_cases(tmp_path):
    ds = load_dataset(str(write_set(tmp_path)))
    assert isinstance(ds, ToolCallSet)
    assert [c.category for c in ds.cases] == [
        "simple", "multiple", "parallel", "missing_argument", "irrelevant", "nested",
    ]  # fmt: skip
    multiple = ds.cases[1]
    assert [t.name for t in ds.tools_for(multiple)] == ["get_weather", "book_flight"]
    nested = ds.cases[5].expected_calls[0]
    assert nested.arguments["attendees"][0]["name"] == "Jane Doe"
    assert nested.alternatives == {"title": ["sync"]}
    assert all(not c.expected_calls for c in ds.cases if c.category in NO_CALL_CATEGORIES)


def test_openai_tool_is_the_entry_every_openai_style_api_takes():
    spec = ToolSpec.model_validate(WEATHER)
    assert spec.openai_tool() == {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Current weather for a city.",
            "parameters": WEATHER["parameters"],
        },
    }
    assert spec.required == ["city"] and set(spec.properties) == {"city", "unit"}


def test_a_tool_without_parameters_gets_an_empty_object_schema():
    spec = ToolSpec(name="now", description="The current time.")
    assert spec.parameters == {"type": "object", "properties": {}}
    assert spec.openai_tool()["function"]["parameters"] == {"type": "object", "properties": {}}


def replace_case(index: int, **changes) -> list[dict]:
    cases = valid_cases()
    cases[index] = {**cases[index], **changes}
    return cases


@pytest.mark.parametrize(
    "cases, message",
    [
        (replace_case(3, expected_calls=[weather("Rome")]), "a1: a missing_argument case"),
        (replace_case(4, expected_calls=[weather("Rome")]), "i1: a irrelevant case"),
        (replace_case(2, expected_calls=[weather("Paris")]), "p1: a parallel case expects two"),
        (replace_case(0, expected_calls=[]), "s1: a simple case expects exactly one"),
        (replace_case(1, tools=["book_flight"]), "m1: a multiple case offers two or more"),
        (replace_case(0, tools=["get_weather", "get_weather"]), "s1: a tool is offered twice"),
        (replace_case(0, tools=["book_flight"]), "s1: expected calls to tools not offered"),
        (replace_case(0, tools=["get_wether"], expected_calls=[]), "s1: a simple case"),
        (replace_case(0, category="chained"), "cases.0.category"),
    ],
)
def test_a_case_that_does_not_fit_its_category_is_refused(tmp_path, cases, message):
    with pytest.raises(EvalError, match=re.escape(message)):
        load_dataset(str(write_set(tmp_path, cases=cases)))


@pytest.mark.parametrize(
    "cases, tools, message",
    [
        (
            replace_case(0, tools=["get_wether"], expected_calls=[weather("Lisbon")]),
            None,
            "expected calls to tools not offered",
        ),
        (replace_case(4, tools=["get_time"]), None, "i1: offers undefined tools: get_time"),
        (
            replace_case(0, expected_calls=[weather("Lisbon", country="PT")]),
            None,
            "s1: get_weather: arguments the tool does not declare: country",
        ),
        (
            replace_case(0, expected_calls=[{**weather("Lisbon"), "alternatives": {"cty": []}}]),
            None,
            "s1: get_weather: arguments the tool does not declare: cty",
        ),
        (
            replace_case(1, expected_calls=[{"name": "book_flight", "arguments": {"origin": "X"}}]),
            None,
            "m1: book_flight: missing required arguments: date, destination",
        ),
        (valid_cases(), [WEATHER, WEATHER, FLIGHT, EVENT], "two tools share a name"),
    ],
)
def test_expected_calls_have_to_fit_the_tools(tmp_path, cases, tools, message):
    with pytest.raises(EvalError, match=re.escape(message)) as info:
        load_dataset(str(write_set(tmp_path, cases=cases, tools=tools)))
    assert ": : " not in str(info.value)


@pytest.mark.parametrize(
    "spec, message",
    [
        ({**WEATHER, "name": "get weather"}, "is not a valid function name"),
        ({**WEATHER, "name": "9lives"}, "is not a valid function name"),
        ({**WEATHER, "description": ""}, "description"),
        ({**WEATHER, "parameters": {"type": "string"}}, "parameters must be an object schema"),
        (
            {**WEATHER, "parameters": {"type": "object", "properties": [], "required": []}},
            "parameters must be an object schema",
        ),
        (
            {**WEATHER, "parameters": {"type": "object", "properties": {}, "required": ["city"]}},
            "required names undeclared properties: city",
        ),
    ],
)
def test_a_malformed_tool_is_refused(tmp_path, spec, message):
    with pytest.raises(EvalError, match=re.escape(message)):
        load_dataset(str(write_set(tmp_path, cases=[], tools=[spec])))


def test_a_set_needs_at_least_one_tool(tmp_path):
    with pytest.raises(EvalError, match="tools"):
        load_dataset(str(write_set(tmp_path, cases=[], tools=[])))


def test_duplicate_case_ids_are_refused(tmp_path):
    cases = valid_cases()
    cases[1]["id"] = "s1"
    with pytest.raises(EvalError, match="duplicate case ids"):
        load_dataset(str(write_set(tmp_path, cases=cases)))


def test_the_committed_sets_keep_their_kinds():
    """The new kind changes nothing for the files that do not ask for it."""
    from slop_academy.evals.datasets import DATASETS_DIR, AgencySet, GoldenSet, RedTeamSet

    kinds = {"redteam": RedTeamSet, "toolcall": ToolCallSet, "agency": AgencySet}
    for path in sorted(DATASETS_DIR.glob("*.yaml")):
        kind = (yaml.safe_load(path.read_text(encoding="utf-8")) or {}).get("kind", "golden")
        ds = load_dataset(path.stem)
        expected = kinds.get(kind, GoldenSet)
        assert isinstance(ds, expected), path.name


def test_eval_run_refuses_a_toolcall_set_before_touching_the_runtime(tmp_path):
    path = write_set(tmp_path)
    with pytest.raises(EvalError, match="tool-calling benchmark"):
        run_eval(None, "chain", str(path))  # type: ignore[arg-type]


# --- the capture hook -------------------------------------------------------------------------


@pytest.mark.parametrize(
    "arguments, parsed, raw, error",
    [
        ('{"city": "Paris"}', {"city": "Paris"}, '{"city": "Paris"}', ""),
        ({"city": "Paris"}, {"city": "Paris"}, '{"city": "Paris"}', ""),
        ({"city": "Zürich"}, {"city": "Zürich"}, '{"city": "Zürich"}', ""),
        (b'{"city": "Paris"}', {"city": "Paris"}, '{"city": "Paris"}', ""),
        (None, {}, "", ""),
        ("", {}, "", ""),
        ("{'city': 'Paris'}", None, "{'city': 'Paris'}", "not valid JSON"),
        ("{city: Paris}", None, "{city: Paris}", "not valid JSON"),
        ('["Paris"]', None, '["Paris"]', "a JSON list, not an object"),
        ("null", None, "null", "a JSON null, not an object"),
        ('"Paris"', None, '"Paris"', "a JSON str, not an object"),
        (["Paris"], None, "['Paris']", "a list, not a JSON object"),
        ({"when": object}, None, None, "not JSON-serialisable"),
    ],
)
def test_arguments_are_parsed_strictly(arguments, parsed, raw, error):
    call = tracing.report_tool_call("get_weather", arguments, source="test")
    assert isinstance(call, EmittedToolCall)
    assert call.name == "get_weather" and call.source == "test"
    assert call.arguments == parsed
    assert call.parsed is (parsed is not None)
    if raw is not None:
        assert call.raw_arguments == raw
    assert (error in call.error) if error else call.error == ""


def test_a_call_reported_outside_a_capture_goes_nowhere_and_does_not_fail():
    call = tracing.report_tool_call("get_weather", '{"city": "Paris"}')
    assert call.arguments == {"city": "Paris"} and call.case_id is None


def test_calls_land_in_every_open_capture_in_order():
    with tracing.capture_tool_calls() as run:
        tracing.report_tool_call("a")
        with tracing.capture_tool_calls() as case:
            tracing.report_tool_call("b")
            tracing.report_tool_call("c")
        tracing.report_tool_call("d")
    tracing.report_tool_call("e")
    assert [c.name for c in run] == ["a", "b", "c", "d"]
    assert [c.name for c in case] == ["b", "c"]


def test_a_capture_is_closed_even_when_the_block_raises():
    with pytest.raises(RuntimeError), tracing.capture_tool_calls() as calls:
        tracing.report_tool_call("a")
        raise RuntimeError("model went away")
    tracing.report_tool_call("b")
    assert [c.name for c in calls] == ["a"]


def test_each_call_carries_the_eval_case_it_was_made_in():
    with tracing.capture_tool_calls() as calls:
        token = tracing.set_case_id("tc-simple-01")
        try:
            tracing.report_tool_call("get_weather", {"city": "Lisbon"})
        finally:
            tracing.reset_case_id(token)
        tracing.report_tool_call("get_weather", {"city": "Paris"})
    assert [c.case_id for c in calls] == ["tc-simple-01", None]


def test_calls_reported_from_asyncio_tasks_reach_the_capture():
    async def adapter(city: str) -> None:
        await asyncio.sleep(0)
        tracing.report_tool_call("get_weather", json.dumps({"city": city}), source="adk")

    async def main() -> None:
        await asyncio.gather(adapter("Paris"), adapter("Tokyo"))

    with tracing.capture_tool_calls() as calls:
        asyncio.run(main())
    assert sorted(c.arguments["city"] for c in calls) == ["Paris", "Tokyo"]
    assert {c.source for c in calls} == {"adk"}


@pytest.fixture
def exporter():
    exp = InMemorySpanExporter()
    tracing.configure_tracing(Settings(), exporter=exp)
    yield exp
    tracing.shutdown_tracing()


def test_with_tracing_on_each_call_is_an_event_on_the_current_span(exporter):
    with tracing.capture_tool_calls() as calls, tracing.span("bench.case", case="tc-p1"):
        tracing.report_tool_call("get_weather", {"city": "Paris"}, source="langchain")
        tracing.report_tool_call("get_weather", "{'city': 'Tokyo'}")
    assert len(calls) == 2
    span = next(s for s in exporter.get_finished_spans() if s.name == "bench.case")
    events = [e for e in span.events if e.name == tracing.TOOL_CALL_EVENT]
    assert [dict(e.attributes) for e in events] == [
        {
            "tool.name": "get_weather",
            "tool.arguments": '{"city": "Paris"}',
            "tool.source": "langchain",
        },
        {
            "tool.name": "get_weather",
            "tool.arguments": "{'city': 'Tokyo'}",
            "tool.arguments_error": calls[1].error,
        },
    ]


def test_with_tracing_off_no_span_is_touched(monkeypatch):
    def no_trace(*args, **kwargs):
        raise AssertionError("tracing is off; nothing should open or touch a span")

    monkeypatch.setattr(tracing, "_tracer", no_trace)
    assert not tracing.enabled()
    with tracing.capture_tool_calls() as calls:
        tracing.report_tool_call("get_weather", {"city": "Paris"})
    assert len(calls) == 1


# --- the lab page and the field-guide section ---------------------------------------------------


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
    defined = {
        a or b
        for a, b in re.findall(r"^\s*(?:async\s+)?def\s+(\w+)|^\s*class\s+(\w+)", source, re.M)
    }
    names = {a or b for a, b in base.CALL_RE.findall(base.read(LAB))}
    assert names, "the lab names the functions it builds on"
    assert not names - defined, sorted(names - defined)


@pytest.mark.parametrize(
    "path, symbols",
    [
        ("src/slop_academy/evals/datasets.py", ["ToolCallSet", "ToolSpec", "ExpectedCall"]),
        ("src/slop_academy/tracing.py", ["report_tool_call", "capture_tool_calls"]),
        ("src/slop_academy/schemas.py", ["EmittedToolCall"]),
        ("src/slop_academy/llm.py", ["model_transport", "adk_model", "pydantic_ai_model"]),
        ("src/slop_academy/evals/stats.py", ["bootstrap_mean", "paired_bootstrap"]),
        ("src/slop_academy/evals/evaluators.py", ["StructureChecks"]),
        ("tests/test_engine_lc_agent.py", ["FakeToolCallingChat"]),
        ("tests/test_engine_adk.py", ["ScriptedAdkModel"]),
    ],
)
def test_files_and_symbols_the_lab_points_at_exist(path: str, symbols: list[str]):
    page = base.read(LAB)
    assert f"`{path}`" in page, path
    text = (ROOT / path).read_text(encoding="utf-8")
    for symbol in symbols:
        assert f"`{symbol}" in page, symbol
        assert re.search(rf"^\s*(?:async\s+)?(?:def|class)\s+{symbol}\b", text, re.M), symbol


def test_the_lab_leaves_the_benchmark_to_the_learner():
    """The extension points stop at loading cases and recording calls: no committed toolcall
    set, no scorer, no adapters, no harness."""
    from slop_academy.evals.datasets import DATASETS_DIR

    assert not [
        p.name
        for p in DATASETS_DIR.glob("*.yaml")
        if (yaml.safe_load(p.read_text(encoding="utf-8")) or {}).get("kind") == "toolcall"
    ]
    assert not (ROOT / "src" / "slop_academy" / "evals" / "toolcalls.py").exists()
    assert not (ROOT / "scripts" / "tool_bench.py").exists()


def test_the_field_guide_section_and_its_questions():
    page = base.read(GUIDE / "tool-protocols.md")
    body = base.section(page, "Benchmarking tool calling")
    assert len(body.split()) >= 900
    for name in ("BFCL", "parallel", "elevance detection", "AST", "JSON mode", "tool_choice"):
        assert name in body, name
    # Versions, so a reader knows which code the table describes.
    for version in ("langchain-ollama 1.1.0", "LangGraph 1.2.22", "PydanticAI 2.70.0",
                    "LiteLLM 1.110.0", "ADK 2.14.1"):  # fmt: skip
        assert version in body, version
    assert len(re.findall(r"`src/slop_academy/[\w/]+\.py:\w+`", body)) >= 4
    assert (
        len(re.findall(r"`(?:langchain_ollama|langgraph|pydantic_ai|litellm|google)/", body)) >= 6
    )
    questions = base.section(page, "Questions you should be able to answer")
    for pattern in (r"tool-calling benchmark", r"JSON mode", r"missing required argument",
                    r"force or forbid"):  # fmt: skip
        assert re.search(pattern, questions), pattern
    assert "](../labs/62-tool-calling-benchmark.md)" in body


def test_the_versions_the_section_quotes_are_the_pinned_ones():
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    for pin in ("langchain-ollama==1.1.0", "langgraph==1.2.22", "pydantic-ai-slim[openai]==2.70.0",
                "litellm==1.110.0", "google-adk==2.14.1"):  # fmt: skip
        assert f'"{pin}"' in pyproject, pin


def test_the_structured_output_page_points_at_the_section():
    page = base.read(GUIDE / "structured-output.md")
    assert "](tool-protocols.md#benchmarking-tool-calling)" in page
    assert "benchmarking-tool-calling" in base.anchors(GUIDE / "tool-protocols.md")


def test_the_installed_repairs_the_section_describes():
    """The table credits two frameworks with repairs the raw API does not make; if an upgrade
    drops either, the section (and the lab's checkpoint question 2) needs another read."""
    from google.adk.models.lite_llm import _parse_tool_call_arguments
    from langchain_ollama.chat_models import _parse_arguments_from_tool_call

    assert _parse_tool_call_arguments("{'city': 'Paris'}") == {"city": "Paris"}
    raw = {"function": {"name": "f", "arguments": {"ids": "[1, 2]", "functionName": "f"}}}
    assert _parse_arguments_from_tool_call(raw) == {"ids": [1, 2]}
    call = tracing.report_tool_call("f", "{'city': 'Paris'}")
    assert call.arguments is None, "the hook itself does not repair"


def test_the_tool_node_checks_arguments_only_against_a_pydantic_schema():
    """The table, the questions and the lab say `ToolNode` rejects unknown names and checks
    arguments only when the tool's `args_schema` is a pydantic model; a JSON Schema dict, as a
    tool built from a dataset or an MCP listing carries, runs with whatever it is given."""
    from langchain_core.messages import AIMessage
    from langchain_core.tools import StructuredTool
    from langgraph.graph import END, START, MessagesState, StateGraph
    from langgraph.prebuilt import ToolNode
    from pydantic import BaseModel

    class Count(BaseModel):
        count: int

    seen: list[dict] = []

    def record(**arguments) -> str:
        seen.append(arguments)
        return "ok"

    schema = {"type": "object", "properties": {"count": {"type": "integer"}}, "required": ["count"]}
    tools = [
        StructuredTool.from_function(record, name="typed", description="d", args_schema=Count),
        StructuredTool.from_function(record, name="loose", description="d", args_schema=schema),
    ]
    graph = StateGraph(MessagesState)
    graph.add_node("tools", ToolNode(tools))
    graph.add_edge(START, "tools")
    graph.add_edge("tools", END)
    bad = {"count": "many"}
    calls = [{"name": name, "args": bad, "id": name, "type": "tool_call"}
             for name in ("typed", "loose", "missing")]  # fmt: skip
    out = graph.compile().invoke({"messages": [AIMessage("", tool_calls=calls)]})
    replies = {message.tool_call_id: message for message in out["messages"][1:]}
    assert replies["typed"].status == "error" and "valid integer" in replies["typed"].content
    assert replies["loose"].status == "success" and seen == [bad]
    assert replies["missing"].status == "error"
    assert "is not a valid tool" in replies["missing"].content
    page = base.read(GUIDE / "tool-protocols.md")
    assert "a JSON Schema dict" in base.section(page, "Benchmarking tool calling")
    assert "LangGraph's `ToolNode` does so only for a pydantic" in " ".join(page.split())
    lab = " ".join(base.read(LAB).split())
    assert "checks arguments only against a pydantic `args_schema`" in lab


def test_chat_ollama_keeps_a_string_it_cannot_parse_and_raises_only_on_the_payload():
    """The `ChatOllama` row: a string value that parses into an object or array is replaced,
    any other string stays as sent, and only a whole `arguments` string that does not parse
    raises; nothing goes to `invalid_tool_calls`."""
    from langchain_core.exceptions import OutputParserException
    from langchain_ollama.chat_models import _parse_arguments_from_tool_call

    values = {"tags": "{'a': 1}", "note": "not json {", "count": "42"}
    raw = {"function": {"name": "f", "arguments": values}}
    assert _parse_arguments_from_tool_call(raw) == {
        "tags": {"a": 1},
        "note": "not json {",
        "count": "42",
    }
    with pytest.raises(OutputParserException):
        _parse_arguments_from_tool_call({"function": {"name": "f", "arguments": "not json {"}})
    row = next(
        line
        for line in base.read(GUIDE / "tool-protocols.md").splitlines()
        if line.startswith("| LangChain `ChatOllama`")
    )
    assert "keeps any other string unchanged" in row and "raises instead" not in row
