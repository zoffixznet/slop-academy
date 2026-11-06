"""The hooks lab 62 builds its tool-calling benchmark on.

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
    from slop_academy.evals.datasets import DATASETS_DIR, GoldenSet, RedTeamSet

    for path in sorted(DATASETS_DIR.glob("*.yaml")):
        kind = (yaml.safe_load(path.read_text(encoding="utf-8")) or {}).get("kind", "golden")
        ds = load_dataset(path.stem)
        expected = {"redteam": RedTeamSet, "toolcall": ToolCallSet}.get(kind, GoldenSet)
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
