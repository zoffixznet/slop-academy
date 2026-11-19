"""The hooks the second part of lab 62 (tool-context scaling) builds on, and its page.

A `ToolSpec` can carry a `returns` schema and harness-only `tags`, neither of which reaches a
model through `openai_tool()`. `python_stub()` and `render_stubs()` turn tools into the typed
Python stubs code mode shows a model. `context_window()` and `chat_context_window()` say how
many tokens the chat model's window holds, so `prompt_eval_count` can be read as a share of it.
None of this pads a case with distractors, retrieves tools or runs code: that is the lab."""

from __future__ import annotations

import inspect
import json
import re
import typing
from pathlib import Path

import httpx
import pytest
import yaml

import test_lab_pages_27_38 as base
from slop_academy.config import Settings
from slop_academy.errors import ModelNotPulled
from slop_academy.evals.datasets import ToolCallSet, ToolSpec, load_dataset
from slop_academy.evals.tool_stubs import IMPORTS, render_stubs
from slop_academy.ollama_api import OllamaClient
from slop_academy.vram import chat_context_window, context_window
from test_lab_hooks_62 import EVENT, FLIGHT, WEATHER, write_set

ROOT = Path(__file__).resolve().parents[1]
LAB = ROOT / "docs" / "labs" / "62-tool-calling-benchmark.md"
GUIDE = ROOT / "docs" / "field-guide"
PART = "Part 2: tool-context scaling: many tool schemas, tool search on demand, and code mode"

ORDER = {
    "name": "place_order",
    "description": "Order products for a customer and ship them.",
    "parameters": {
        "type": "object",
        "properties": {
            "customer_id": {"type": "string", "description": "The customer's id."},
            "items": {
                "type": "array",
                "minItems": 1,
                "items": {
                    "type": "object",
                    "properties": {
                        "sku": {"type": "string"},
                        "quantity": {"type": "integer", "minimum": 1},
                    },
                    "required": ["sku", "quantity"],
                },
            },
            "shipping": {
                "type": "object",
                "properties": {
                    "method": {"type": "string", "enum": ["standard", "express"]},
                    "address": {
                        "type": "object",
                        "properties": {"street": {"type": "string"}, "city": {"type": "string"}},
                        "required": ["street", "city"],
                    },
                },
                "required": ["method"],
            },
            "gift": {"type": "boolean", "default": False},
        },
        "required": ["customer_id", "items"],
    },
    "returns": {
        "type": "object",
        "properties": {"order_id": {"type": "string"}, "total": {"type": "number"}},
        "required": ["order_id"],
    },
}


def spec(data: dict) -> ToolSpec:
    return ToolSpec.model_validate(data)


def run(source: str) -> dict:
    namespace: dict = {}
    exec(compile(source, "<stubs>", "exec", dont_inherit=True), namespace)
    return namespace


# --- the tool spec: returns and tags ------------------------------------------------------------


def test_returns_and_tags_load_and_never_reach_the_model(tmp_path):
    tools = [
        {**WEATHER, "tags": ["target"]},
        {**FLIGHT, "tags": ["distractor", "near-miss"]},
        {**EVENT, "returns": {"type": "object", "properties": {"id": {"type": "string"}}}},
    ]
    ds = load_dataset(str(write_set(tmp_path, tools=tools)))
    assert isinstance(ds, ToolCallSet)
    weather, flight, event = ds.tools
    assert weather.tags == ["target"] and flight.tags == ["distractor", "near-miss"]
    assert weather.returns is None and event.returns == tools[2]["returns"]
    assert event.tags == []
    for tool in ds.tools:
        assert set(tool.openai_tool()["function"]) == {"name", "description", "parameters"}
    assert "near-miss" not in flight.python_stub() and "distractor" not in flight.python_stub()


def test_tags_have_to_be_strings(tmp_path):
    from slop_academy.errors import EvalError

    with pytest.raises(EvalError, match="tags"):
        load_dataset(str(write_set(tmp_path, tools=[{**WEATHER, "tags": [{"kind": "x"}]}])))


# --- python stubs ------------------------------------------------------------------------------


def test_a_flat_tool_becomes_a_keyword_only_function_with_its_schema_in_the_annotations():
    stub = spec(
        {
            **WEATHER,
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "City name, for example Lisbon."},
                    "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                    "days": {"type": "integer", "minimum": 1, "maximum": 7, "default": 1},
                },
                "required": ["city"],
            },
        }
    ).python_stub()
    # Past 100 characters the signature goes one parameter per line, as a formatter would.
    assert stub.startswith(
        "def get_weather(\n"
        "    *,\n"
        "    city: str,\n"
        "    unit: Literal['celsius', 'fahrenheit'] | None = None,\n"
        "    days: int = 1,\n"
        ") -> Any:\n"
    )
    assert "city: City name, for example Lisbon." in stub
    assert "days: minimum 1, maximum 7" in stub
    assert stub.rstrip().endswith("...")
    fn = run(f"{IMPORTS}\n\n{stub}")["get_weather"]
    params = inspect.signature(fn).parameters
    assert [p.kind for p in params.values()] == [inspect.Parameter.KEYWORD_ONLY] * 3
    assert params["city"].default is inspect.Parameter.empty
    assert params["unit"].default is None and params["days"].default == 1
    assert fn.__doc__.splitlines()[0] == "Current weather for a city."
    with pytest.raises(TypeError):
        fn("Lisbon")  # positional calls are refused, so every call names its arguments


def test_nested_objects_become_typed_dicts_named_after_the_tool_and_the_path():
    stub = spec(ORDER).python_stub()
    ns = run(f"{IMPORTS}\n\n{stub}")
    item, shipping, address, result = (
        ns["PlaceOrderItemsItem"],
        ns["PlaceOrderShipping"],
        ns["PlaceOrderShippingAddress"],
        ns["PlaceOrderResult"],
    )
    assert item.__required_keys__ == {"sku", "quantity"}
    assert shipping.__required_keys__ == {"method"} and shipping.__optional_keys__ == {"address"}
    assert address.__required_keys__ == {"street", "city"}
    assert result.__required_keys__ == {"order_id"} and result.__optional_keys__ == {"total"}
    assert "    quantity: int  # minimum 1" in stub
    hints = typing.get_type_hints(ns["place_order"])
    assert hints["items"] == list[item]
    assert hints["shipping"] == shipping | None
    assert hints["gift"] is bool and hints["return"] is result
    assert "items: minItems 1" in stub
    # Inner definitions come before the ones that use them.
    assert stub.index("class PlaceOrderShippingAddress") < stub.index("class PlaceOrderShipping(")
    assert stub.index("class PlaceOrderShipping(") < stub.index("def place_order(")


@pytest.mark.parametrize(
    "schema, annotation",
    [
        ({"type": ["string", "null"]}, "str | None"),
        ({"anyOf": [{"type": "integer"}, {"type": "string"}]}, "int | str"),
        ({"oneOf": [{"type": "number"}, {}]}, "Any"),
        ({"const": "v1"}, "Literal['v1']"),
        ({"enum": [1, 2, 3]}, "Literal[1, 2, 3]"),
        ({"type": "array"}, "list[Any]"),
        ({"type": "array", "items": {"type": "boolean"}}, "list[bool]"),
        ({"type": "object"}, "dict[str, Any]"),
        ({"type": "object", "additionalProperties": {"type": "number"}}, "dict[str, float]"),
        ({"description": "anything at all"}, "Any"),
    ],
)
def test_each_schema_shape_has_an_annotation(schema, annotation):
    tool = {
        "name": "f",
        "description": "d",
        "parameters": {"type": "object", "properties": {"x": schema}, "required": ["x"]},
    }
    stub = spec(tool).python_stub()
    assert stub.startswith(f"def f(*, x: {annotation}) -> Any:"), stub
    run(f"{IMPORTS}\n\n{stub}")


def test_a_tool_without_parameters_and_a_hostile_description_still_compile():
    stub = spec({"name": "now", "description": 'The time. Ends with """ and a \\ too.'})
    source = stub.python_stub()
    assert source.startswith("def now() -> Any:")
    assert run(f"{IMPORTS}\n\n{source}")["now"].__doc__ == 'The time. Ends with """ and a \\ too.'


def test_a_pattern_reads_as_written_in_the_source_and_in_the_docstring():
    pattern = r"^\d{4}-\d{2}-\d{2}$"
    tool = {
        "name": "due",
        "description": "Set a due date.",
        "parameters": {
            "type": "object",
            "properties": {
                "date": {"type": "string", "description": "As YYYY-MM-DD.", "pattern": pattern},
                "note": {"type": "string", "description": "Free text,\nmore than one line."},
            },
            "required": ["date"],
        },
    }
    source = spec(tool).python_stub()
    assert f"        date: As YYYY-MM-DD. (pattern {pattern})\n" in source
    assert "        note: Free text, more than one line.\n" in source
    assert '    r"""Set a due date.' in source
    assert (
        f"date: As YYYY-MM-DD. (pattern {pattern})" in run(f"{IMPORTS}\n\n{source}")["due"].__doc__
    )


def test_a_nested_key_that_is_not_an_identifier_uses_the_functional_form():
    tool = {
        "name": "send",
        "description": "Send a message.",
        "parameters": {
            "type": "object",
            "properties": {
                "envelope": {
                    "type": "object",
                    "properties": {"from": {"type": "string"}, "reply-to": {"type": "string"}},
                    "required": ["from"],
                }
            },
            "required": ["envelope"],
        },
    }
    source = spec(tool).python_stub()
    assert "SendEnvelope = TypedDict('SendEnvelope', {'from': str" in source
    envelope = run(f"{IMPORTS}\n\n{source}")["SendEnvelope"]
    assert envelope.__required_keys__ == {"from"} and envelope.__optional_keys__ == {"reply-to"}


@pytest.mark.parametrize(
    "tool, message",
    [
        ({**WEATHER, "name": "get-weather"}, "'get-weather' is not a Python identifier"),
        (
            {
                **FLIGHT,
                "parameters": {"type": "object", "properties": {"from": {"type": "string"}}},
            },
            "property 'from' is not a Python identifier",
        ),
    ],
)
def test_a_name_a_stub_cannot_carry_is_refused_rather_than_renamed(tool, message):
    with pytest.raises(ValueError, match=re.escape(message)):
        spec(tool).python_stub()


def test_render_stubs_is_one_module_and_refuses_clashing_names():
    source = render_stubs([spec(WEATHER), spec(FLIGHT), spec(EVENT), spec(ORDER)])
    assert source.startswith(IMPORTS + "\n") and source.count("from typing import") == 1
    ns = run(source)
    for name in ("get_weather", "book_flight", "create_event", "place_order"):
        assert callable(ns[name])
    assert ns["book_flight"](origin="a", destination="b", date="c") is None
    clash = {**WEATHER, "name": "PlaceOrderItemsItem"}  # a function named like a TypedDict
    with pytest.raises(ValueError, match="PlaceOrderItemsItem and place_order both define"):
        render_stubs([spec(ORDER), spec(clash)])
    with pytest.raises(ValueError, match="get_weather and get_weather both define get_weather"):
        render_stubs([spec(WEATHER), spec(WEATHER)])


def test_two_objects_that_would_share_a_typed_dict_name_get_their_own():
    """A property called `result` and the `returns` schema both want `<Tool>Result`, and `a_b`
    and `aB` both want `<Tool>AB`. Each object keeps its own TypedDict, so no argument is
    annotated with another object's type."""
    tool = {
        "name": "submit_review",
        "description": "Submit a review.",
        "parameters": {
            "type": "object",
            "properties": {
                "result": {
                    "type": "object",
                    "properties": {"score": {"type": "integer"}},
                    "required": ["score"],
                },
                "a_b": {"type": "object", "properties": {"x": {"type": "string"}}},
                "aB": {"type": "object", "properties": {"y": {"type": "integer"}}},
            },
            "required": ["result"],
        },
        "returns": {
            "type": "object",
            "properties": {"review_id": {"type": "string"}},
            "required": ["review_id"],
        },
    }
    source = spec(tool).python_stub()
    names = re.findall(r"^class (\w+)\(TypedDict\):", source, re.M)
    assert len(names) == len(set(names)) == 4, source
    hints = typing.get_type_hints(run(f"{IMPORTS}\n\n{source}")["submit_review"])
    assert hints["result"].__required_keys__ == {"score"}
    assert hints["return"].__required_keys__ == {"review_id"}
    assert typing.get_args(hints["a_b"])[0].__optional_keys__ == {"x"}
    assert typing.get_args(hints["aB"])[0].__optional_keys__ == {"y"}
    render_stubs([spec(tool)])  # one tool never clashes with itself


def test_local_references_render_like_the_schema_they_point_at():
    """Pydantic and most MCP servers built on it put nested models in `$defs` and point at them
    with `$ref`. The stub follows the reference instead of annotating `Any` and losing the
    model's fields; a reference that loops back stays `Any` with the `$ref` in the docstring."""
    address = {
        "type": "object",
        "properties": {"street": {"type": "string"}, "city": {"type": "string"}},
        "required": ["city"],
    }
    tool = {
        "name": "ship",
        "description": "Ship a parcel.",
        "parameters": {
            "type": "object",
            "$defs": {
                "Address": address,
                "Speed": {"type": "string", "enum": ["standard", "express"]},
                "Node": {
                    "type": "object",
                    "properties": {
                        "children": {"type": "array", "items": {"$ref": "#/$defs/Node"}}
                    },
                },
            },
            "properties": {
                "to": {"$ref": "#/$defs/Address", "description": "Where it goes."},
                "speed": {"$ref": "#/$defs/Speed"},
                "tree": {"$ref": "#/$defs/Node"},
            },
            "required": ["to", "speed"],
        },
        "returns": {
            "type": "object",
            "definitions": {
                "Label": {"type": "object", "properties": {"code": {"type": "string"}}}
            },
            "properties": {"label": {"$ref": "#/definitions/Label"}},
        },
    }
    source = spec(tool).python_stub()
    hints = typing.get_type_hints(run(f"{IMPORTS}\n\n{source}")["ship"])
    assert hints["to"].__required_keys__ == {"city"}
    assert hints["to"].__optional_keys__ == {"street"}
    assert hints["speed"] == typing.Literal["standard", "express"]
    assert typing.get_type_hints(hints["return"])["label"].__optional_keys__ == {"code"}
    assert "to: Where it goes." in source
    tree = typing.get_args(hints["tree"])[0]
    assert typing.get_type_hints(tree)["children"] == list[typing.Any]
    assert "$ref #/$defs/Node" in source
    assert "$defs" not in source.replace("$ref #/$defs/Node", "")


def test_a_tool_named_like_a_typing_import_is_refused_in_a_module():
    with pytest.raises(ValueError, match="Any and typing both define Any"):
        render_stubs([spec({**WEATHER, "name": "Any"}), spec(FLIGHT)])


def test_a_stub_keeps_what_the_native_schema_carries():
    """Every property and every constraint keyword of the schema shows up in the stub, so a
    comparison of the two views measures the format, not a lossy conversion."""
    stub = spec(ORDER).python_stub()
    text = json.dumps(ORDER["parameters"])
    for key in re.findall(r'"(\w+)": \{', text):
        if key not in ("properties", "items", "address", "shipping"):
            assert key in stub, key
    for keyword in ("minItems", "minimum"):
        assert keyword in stub, keyword


# --- the context window ------------------------------------------------------------------------


@pytest.fixture
def ollama(monkeypatch):
    routes: dict[tuple[str, str], httpx.Response] = {}
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return routes.get(
            (request.method, request.url.path), httpx.Response(500, json={"error": "unexpected"})
        )

    transport = httpx.MockTransport(handler)

    def fake_request(method, url, **kwargs):
        with httpx.Client(transport=transport) as c:
            return c.request(method, url, **kwargs)

    monkeypatch.setattr(httpx, "request", fake_request)
    return OllamaClient("http://ollama.test:11434"), routes, seen


def test_show_returns_the_payload_and_reports_a_missing_model(ollama):
    client, routes, seen = ollama
    payload = {"parameters": "num_ctx 8192\nnum_gpu 99", "capabilities": ["tools"]}
    routes["POST", "/api/show"] = httpx.Response(200, json=payload)
    assert client.show("m") == payload and json.loads(seen[-1].content) == {"model": "m"}
    routes["POST", "/api/show"] = httpx.Response(404, json={"error": "not found"})
    with pytest.raises(ModelNotPulled):
        client.show("m")


def test_the_window_of_a_loaded_model_is_what_ps_reports(ollama):
    client, routes, seen = ollama
    routes["GET", "/api/ps"] = httpx.Response(
        200,
        json={
            "models": [
                {"name": "other:latest", "context_length": 2048},
                {"name": "slop-qwen3-4b-instruct:latest", "context_length": 8192},
            ]
        },
    )
    assert context_window(client, "slop-qwen3-4b-instruct") == 8192
    assert all(r.url.path == "/api/ps" for r in seen), "no /api/show while the model is loaded"


@pytest.mark.parametrize(
    "parameters, expected",
    [("num_ctx 4096\nnum_gpu 99", 4096), ("num_gpu 99", None), (None, None)],
)
def test_an_unloaded_model_falls_back_to_the_modelfile(ollama, parameters, expected):
    client, routes, _ = ollama
    routes["GET", "/api/ps"] = httpx.Response(200, json={"models": [{"name": "m:latest"}]})
    routes["POST", "/api/show"] = httpx.Response(200, json={"parameters": parameters})
    assert context_window(client, "m") == expected


def test_chat_context_window_follows_the_configured_chat_model(ollama):
    client, routes, seen = ollama
    routes["GET", "/api/ps"] = httpx.Response(
        200, json={"models": [{"model": "my-chat:q4", "context_length": 6144}]}
    )
    assert chat_context_window(Settings(chat_model="ollama:my-chat:q4"), client) == 6144
    seen.clear()
    assert chat_context_window(Settings(chat_model="openai:gpt-4.1-mini"), client) is None
    assert not seen, "a cloud chat model needs no Ollama request"


# --- the lab page and the field-guide section --------------------------------------------------


def part(name: str) -> str:
    text = base.read(LAB)
    body = text.partition(f"## {PART}\n")[2]
    assert body, "the second part is missing"
    m = re.search(rf"^### {re.escape(name)}\n(.*?)(?=^### |^## |\Z)", body, re.M | re.S)
    assert m, name
    return m.group(1)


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
    questions = re.findall(r"^(\d+)\. ", part("Checkpoint questions"), re.M)
    assert questions == ["1", "2", "3"]
    anchor = base.github_anchor(PART)
    assert f"](#{anchor})" in text and anchor in base.anchors(LAB)


def test_the_second_part_names_the_measurements_the_lab_asks_for():
    goal = " ".join(part("Goal").split())
    for needle in ("5, 20, 50 and 100", "prompt_eval_count", "search_tools", "top-k"):
        assert needle in goal, needle
    measurement = " ".join(part("Measurement").split())
    for needle in ("share of the window", "truncated", "model calls", "paired_bootstrap()"):
        assert needle in measurement, needle
    stretch = " ".join(part("Stretch goal").split())
    assert "code mode" in stretch.lower() and "sandbox" in stretch
    for needle in ("`render_stubs()`", "model calls per task", "bytes of tool results"):
        assert needle in stretch, needle
    assert "](52-sandboxed-code-execution.md)" in stretch


def test_the_pool_is_big_enough_for_a_one_tool_case():
    """Most of part 1's cases offer a single tool, so padding one to 100 takes 99 distractors."""
    where = " ".join(part("Where to work").split())
    sizes = [int(n) for n in re.findall(r"at least (\d+) tools", where)]
    assert sizes == [99], sizes


def test_the_second_part_points_at_the_hooks_it_builds_on():
    where = " ".join(part("Where to work").split()) + " ".join(part("Background").split())
    for needle in (
        "`python_stub()`",
        "`render_stubs()`",
        "`chat_context_window()`",
        "`OllamaEncoder`",
        "`returns`",
        "`tags`",
        "`src/slop_academy/evals/tool_stubs.py`",
        "`src/slop_academy/vram.py`",
        "`src/slop_academy/store/embeddings.py`",
    ):
        assert needle in where, needle


def test_the_time_lines_cover_both_parts():
    times = " ".join(base.section(base.read(LAB), "Time and requirements").split())
    assert re.search(r"About \d+ hours hands-on: \d+ for part 1 .* \d+ for part 2", times)
    assert "part 2" in times and "embedding model" in times


def test_the_lab_leaves_the_scaling_work_to_the_learner():
    """The hooks render and measure; nothing on this branch pads cases, indexes tools, offers a
    search tool or runs a model's program."""
    source = "\n".join(p.read_text(encoding="utf-8") for p in sorted((ROOT / "src").rglob("*.py")))
    for name in ("search_tools", "pad_tools", "ToolIndex", "code_mode"):
        assert not re.search(rf"^\s*(?:def|class)\s+{name}\b", source, re.M), name
    assert not (ROOT / "src" / "slop_academy" / "sandbox.py").exists()
    assert not (ROOT / "src" / "slop_academy" / "evals" / "toolsearch.py").exists()
    stub = spec(WEATHER).python_stub()
    assert stub.rstrip().endswith("..."), "the stub body records nothing: that is the harness"
    for path in sorted((ROOT / "evals" / "datasets").glob("*.yaml")):
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        assert raw.get("kind") != "toolcall", path.name


SECTION = "Many tools: schema budgets, tool search and code mode"


def test_the_field_guide_section_and_its_questions():
    page = base.read(GUIDE / "tool-protocols.md")
    body = " ".join(base.section(page, SECTION).split())
    assert len(body.split()) >= 900
    for needle in (
        "prompt_eval_count",
        "num_ctx",
        "search_tools",
        "defer",
        "code mode",
        "outputSchema",
        "nomic-embed-text",
        "lost in the middle",
    ):
        assert needle.lower() in body.lower(), needle
    assert "](../labs/62-tool-calling-benchmark.md#" in body
    assert "`src/slop_academy/evals/tool_stubs.py:render_stub`" in body
    assert "`src/slop_academy/vram.py:context_window`" in body
    questions = " ".join(base.section(page, "Questions you should be able to answer").split())
    for pattern in (
        r"How many tool schemas fit",
        r"What does tool search",
        r"What is code mode",
        r"truncat",
    ):
        assert re.search(pattern, questions), pattern
    assert page.index(f"## {SECTION}") < page.index("## Tool poisoning")
    assert page.index("## Benchmarking tool calling") < page.index(f"## {SECTION}")


def test_the_context_engineering_page_points_at_the_section():
    page = base.read(GUIDE / "context-engineering.md")
    anchor = base.github_anchor(SECTION)
    assert f"](tool-protocols.md#{anchor})" in page
    assert anchor in base.anchors(GUIDE / "tool-protocols.md")


def test_what_ollama_does_past_the_window_reads_the_same_in_the_code_and_on_the_page():
    """Ollama 0.32 refuses a single message past the window with a 400 and older releases cut
    it; the docstring a learner reads in the editor says so too. PydanticAI files that 400 as
    a rejected request, not as the context-window error it raises for overflows it recognises,
    which is what the section tells a reader who catches that error to compact the history."""
    from pydantic_ai._model_errors import openai_compatible_category
    from pydantic_ai.exceptions import ModelRequestRejectedError

    doc = " ".join((context_window.__doc__ or "").split())
    assert "400" in doc and "instead of refusing" not in doc
    # The /v1 body Ollama 0.32 sends for a 9,000-token prompt in an 8,192-token window.
    message = json.dumps(
        {
            "error": {
                "code": 400,
                "message": "request (8847 tokens) exceeds the available context size "
                "(8192 tokens), try increasing it",
                "type": "exceed_context_size_error",
                "n_prompt_tokens": 8847,
                "n_ctx": 8192,
            }
        }
    )
    category = openai_compatible_category(400, None, "invalid_request_error", message)
    assert category is ModelRequestRejectedError
    body = " ".join(base.section(base.read(GUIDE / "tool-protocols.md"), SECTION).split())
    assert "`ModelRequestRejectedError`" in body and "`ModelContextWindowExceededError`" in body
    assert "total tokens by 53%" not in body


def test_the_pages_tell_a_refused_message_from_a_trimmed_conversation():
    """Ollama 0.32 refuses one message that cannot fit, but answers a conversation that does not
    fit with a 200 after dropping its oldest messages. Lab 35's agent loops are conversations,
    so a page that promised a 400 for every overflow would send a reader looking for an error
    that never comes."""
    ce = " ".join(base.read(GUIDE / "context-engineering.md").split())
    tp_page = base.read(GUIDE / "tool-protocols.md")
    tp = " ".join(base.section(tp_page, SECTION).split())
    questions = " ".join(base.section(tp_page, "Questions you should be able to answer").split())
    background = " ".join(part("Background").split())
    assert ce.count("oldest messages") >= 3  # the concept, the debugging list, the answer
    for text in (tp, questions, background):
        assert "oldest messages" in text
    for text in (ce, tp, questions, background):
        assert "refuses a turn that does not fit" not in text
        assert "refuses a single turn" not in text
