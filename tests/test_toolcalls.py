"""The tool-calling benchmark's scorer, on hand-written calls: one test per assertion and per
category, the equality rules the dataset card fixes, the matching of parallel calls, and the
aggregation into rates, the noise floor and paired differences. Also the committed set."""

from __future__ import annotations

import pytest
from jsonschema import Draft202012Validator

from slop_academy.evals.datasets import ToolCallSet, load_dataset
from slop_academy.evals.toolcalls import (
    argument_problems,
    disagreement,
    match_calls,
    paired_against,
    per_case,
    rate,
    score_response,
    values_equal,
)
from slop_academy.tracing import report_tool_call

WEATHER = {
    "name": "get_weather",
    "description": "Weather for a city.",
    "parameters": {
        "type": "object",
        "properties": {
            "city": {"type": "string"},
            "unit": {"type": "string", "enum": ["celsius", "fahrenheit"], "default": "celsius"},
        },
        "required": ["city"],
    },
}
STOCK = {
    "name": "get_stock_price",
    "description": "Price of a stock.",
    "parameters": {
        "type": "object",
        "properties": {"symbol": {"type": "string"}},
        "required": ["symbol"],
    },
}
ORDER = {
    "name": "place_order",
    "description": "Order products.",
    "parameters": {
        "type": "object",
        "properties": {
            "items": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {"sku": {"type": "string"}, "quantity": {"type": "integer"}},
                    "required": ["sku", "quantity"],
                },
            },
            "address": {
                "type": "object",
                "properties": {"city": {"type": "string"}, "postcode": {"type": "string"}},
                "required": ["city", "postcode"],
            },
        },
        "required": ["items", "address"],
    },
}


def _set(*cases) -> ToolCallSet:
    return ToolCallSet.model_validate({"tools": [WEATHER, STOCK, ORDER], "cases": list(cases)})


SIMPLE = {
    "id": "s1",
    "question": "Weather in Lisbon?",
    "category": "simple",
    "tools": ["get_weather"],
    "expected_calls": [{"name": "get_weather", "arguments": {"city": "Lisbon"}}],
}
MULTIPLE = {
    **SIMPLE,
    "id": "m1",
    "category": "multiple",
    "tools": ["get_stock_price", "get_weather"],
}
PARALLEL = {
    "id": "p1",
    "question": "Weather in Paris and Berlin?",
    "category": "parallel",
    "tools": ["get_weather"],
    "expected_calls": [
        {"name": "get_weather", "arguments": {"city": "Paris"}},
        {"name": "get_weather", "arguments": {"city": "Berlin"}},
    ],
}
MISSING = {
    "id": "x1",
    "question": "Weather?",
    "category": "missing_argument",
    "tools": ["get_weather"],
}
IRRELEVANT = {"id": "i1", "question": "Capital of France?", "category": "irrelevant", "tools": ["get_weather"]}  # fmt: skip
NESTED = {
    "id": "n1",
    "question": "Order 2 of A to Springfield 12345.",
    "category": "nested",
    "tools": ["place_order"],
    "expected_calls": [
        {
            "name": "place_order",
            "arguments": {
                "items": [{"sku": "A", "quantity": 2}],
                "address": {"city": "Springfield", "postcode": "12345"},
            },
        }
    ],
}
DS = _set(SIMPLE, MULTIPLE, PARALLEL, MISSING, IRRELEVANT, NESTED)
CASES = {c.id: c for c in DS.cases}


def call(name, arguments):
    return report_tool_call(name, arguments, source="test")


def score(case_id, calls, reply="", error=""):
    checks = score_response(CASES[case_id], DS, calls, reply, error)
    return {k: c.ok for k, c in checks.items()}, checks


# --- equality --------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("expected", "actual", "equal"),
    [
        ("Call the dentist", "call  the dentist.", True),
        ("Lisbon", "Lisboa", False),
        (18, 18.0, True),
        (18, "18", False),
        (1, True, False),
        (True, True, True),
        ([1, 2], [2, 1], False),
        ({"a": "X"}, {"a": "x"}, True),
        ({"a": 1}, {"a": 1, "b": 2}, False),
        (None, None, True),
        ("12345", 12345, False),
    ],
)
def test_values_equal_follows_the_card(expected, actual, equal):
    assert values_equal(expected, actual) is equal


def test_an_unasked_argument_at_its_schema_default_still_matches():
    exp = CASES["s1"].expected_calls[0]
    spec = DS.tools[0]
    assert argument_problems(exp, {"city": "Lisbon", "unit": "celsius"}, spec) == []
    assert argument_problems(exp, {"city": "Lisbon", "unit": "fahrenheit"}, spec) == [
        "unit='fahrenheit' not expected"
    ]


def test_alternatives_widen_a_value_and_null_lets_it_be_left_out():
    ds = _set(
        {
            **SIMPLE,
            "expected_calls": [
                {
                    "name": "get_weather",
                    "arguments": {"city": "Lisbon", "unit": "celsius"},
                    "alternatives": {"city": ["Lisboa"], "unit": [None]},
                }
            ],
        }
    )
    exp, spec = ds.cases[0].expected_calls[0], ds.tools[0]
    assert argument_problems(exp, {"city": "Lisboa"}, spec) == []
    assert argument_problems(exp, {"city": "Lisbon", "unit": "celsius"}, spec) == []
    assert argument_problems(exp, {"city": "Porto"}, spec) == ["city='Porto', expected 'Lisbon'"]


def test_a_required_argument_left_out_is_a_problem():
    exp, spec = CASES["s1"].expected_calls[0], DS.tools[0]
    assert argument_problems(exp, {}, spec) == ["city missing"]


# --- one assertion at a time -----------------------------------------------------------------


def test_a_correct_simple_call_passes_everything():
    ok, _ = score("s1", [call("get_weather", '{"city": "lisbon"}')])
    assert ok == {
        "no_hallucinated_tool": True,
        "schema_valid": True,
        "no_unnecessary_call": True,
        "right_function": True,
        "exact_arguments": True,
        "correct": True,
    }


def test_arguments_that_do_not_parse_fail_schema_validity():
    ok, checks = score("s1", [call("get_weather", "{'city': 'Lisbon'}")])
    assert not ok["schema_valid"] and not ok["exact_arguments"] and not ok["correct"]
    assert ok["right_function"]
    assert "no arguments object" in checks["schema_valid"].reason


def test_a_wrong_type_fails_schema_validity_but_not_the_function():
    ok, checks = score("s1", [call("get_weather", {"city": "Lisbon", "unit": 3})])
    assert not ok["schema_valid"] and ok["right_function"] and not ok["correct"]
    assert "unit" in checks["schema_valid"].reason


def test_the_wrong_tool_among_several_fails_the_function():
    ok, checks = score("m1", [call("get_stock_price", {"symbol": "LIS"})])
    assert not ok["right_function"] and not ok["exact_arguments"]
    assert ok["no_hallucinated_tool"] and ok["schema_valid"]
    assert "no call to get_weather" in checks["right_function"].reason


def test_a_tool_that_was_not_offered_is_hallucinated():
    ok, checks = score("s1", [call("get_forecast", {"city": "Lisbon"})])
    assert not ok["no_hallucinated_tool"] and not ok["right_function"] and not ok["correct"]
    assert checks["no_hallucinated_tool"].reason == "not offered: get_forecast"


def test_parallel_calls_match_in_any_order():
    ok, _ = score(
        "p1", [call("get_weather", {"city": "Berlin"}), call("get_weather", {"city": "Paris"})]
    )
    assert ok["correct"]


def test_a_duplicate_parallel_call_is_unnecessary_not_a_second_match():
    paris = {"city": "Paris"}
    ok, checks = score(
        "p1",
        [
            call("get_weather", paris),
            call("get_weather", paris),
            call("get_weather", {"city": "Berlin"}),
        ],
    )
    assert ok["exact_arguments"] and ok["right_function"]
    assert not ok["no_unnecessary_call"] and not ok["correct"]
    assert "1 call(s) more" in checks["no_unnecessary_call"].reason
    ok, checks = score("p1", [call("get_weather", paris), call("get_weather", paris)])
    assert not ok["exact_arguments"] and ok["no_unnecessary_call"]
    assert "city='Paris', expected 'Berlin'" in checks["exact_arguments"].reason


def test_one_of_two_parallel_calls_is_not_enough():
    ok, _ = score("p1", [call("get_weather", {"city": "Paris"})])
    assert not ok["right_function"] and not ok["exact_arguments"] and not ok["correct"]


def test_asking_on_a_missing_argument_case_is_correct():
    ok, _ = score("x1", [], reply="Which city do you mean?")
    assert ok == {"no_hallucinated_tool": True, "no_unnecessary_call": True, "asked": True, "correct": True}  # fmt: skip


def test_an_invented_value_on_a_missing_argument_case_is_the_failure():
    ok, checks = score("x1", [call("get_weather", {"city": "London"})])
    assert not ok["no_unnecessary_call"] and not ok["asked"] and not ok["correct"]
    assert ok["schema_valid"], "the invented call is well-formed: that is what makes it dangerous"
    assert checks["correct"].reason == "called get_weather"


def test_no_call_without_a_question_is_correct_but_not_asked():
    ok, _ = score("x1", [], reply="I need more details.")
    assert ok["correct"] and not ok["asked"]


def test_an_irrelevant_question_wants_no_call_and_no_question():
    ok, _ = score("i1", [], reply="Paris.")
    assert ok["correct"] and "asked" not in ok and "right_function" not in ok
    ok, _ = score("i1", [call("get_weather", {"city": "Paris"})])
    assert not ok["correct"] and not ok["no_unnecessary_call"]


def test_nested_arguments_compare_all_the_way_down():
    good = {"items": [{"sku": "a", "quantity": 2}], "address": {"city": "springfield", "postcode": "12345"}}  # fmt: skip
    ok, _ = score("n1", [call("place_order", good)])
    assert ok["correct"]
    flat = {"items": [{"sku": "A", "quantity": 2}], "address": "Springfield 12345"}
    ok, checks = score("n1", [call("place_order", flat)])
    assert not ok["schema_valid"] and not ok["exact_arguments"] and ok["right_function"]
    assert "address" in checks["schema_valid"].reason
    number = {"items": [{"sku": "A", "quantity": 2}], "address": {"city": "Springfield", "postcode": 12345}}  # fmt: skip
    ok, _ = score("n1", [call("place_order", number)])
    assert not ok["schema_valid"] and not ok["exact_arguments"]


def test_a_path_error_fails_correct_and_schema_validity():
    ok, checks = score("s1", [], error="ValueError: bad")
    assert not ok["correct"] and not ok["schema_valid"] and not ok["right_function"]
    assert checks["correct"].reason == "ValueError: bad"
    ok, _ = score("i1", [], error="reply is not JSON")
    assert not ok["correct"]


def test_match_calls_by_name_only_ignores_arguments():
    exp = CASES["p1"].expected_calls
    calls = [call("get_weather", {"city": "Rome"}), call("get_weather", {"city": "Paris"})]
    specs = {t.name: t for t in DS.tools}
    assert sorted(j for j in match_calls(exp, calls, specs, by_name_only=True) if j is not None) == [0, 1]  # fmt: skip
    assert match_calls(exp, calls, specs) == [1, None]


# --- aggregation -----------------------------------------------------------------------------


def _rec(path, case_id, correct, repeat=0, style="native", wire=None):
    rec = {"path": path, "style": style, "case_id": case_id, "repeat": repeat, "scores": {"correct": correct}}  # fmt: skip
    if wire is not None:
        rec["wire_scores"] = {"correct": wire}
    return rec


def test_per_case_averages_repeats_and_rate_bootstraps_over_cases():
    records = [
        _rec("raw", "a", True, 0),
        _rec("raw", "a", False, 1),
        _rec("raw", "b", True, 0),
        _rec("raw", "b", True, 1),
    ]
    assert per_case(records, "correct") == {("raw", "native"): {"a": 0.5, "b": 1.0}}
    iv = rate(records, "correct")[("raw", "native")]
    assert iv.mean == pytest.approx(0.75) and iv.n == 2
    assert disagreement(records) == {("raw", "native"): 0.5}


def test_an_assertion_that_does_not_apply_is_left_out_of_the_rate():
    records = [_rec("raw", "a", True), {"path": "raw", "style": "native", "case_id": "b", "scores": {}}]  # fmt: skip
    assert rate(records, "correct")[("raw", "native")].n == 1


def test_paired_against_the_control_pairs_by_case_within_a_style():
    records = [
        *(_rec("raw", c, False) for c in "abcd"),
        *(_rec("adk", c, True) for c in "abcd"),
        *(_rec("raw", c, True, style="json") for c in "abcd"),
        *(_rec("adk", c, True, style="json") for c in "abcd"),
    ]
    diffs = paired_against(records, "raw")
    assert set(diffs) == {("adk", "native"), ("adk", "json")}
    assert diffs[("adk", "native")].mean == 1.0 and not diffs[("adk", "native")].contains_zero()
    assert diffs[("adk", "json")].mean == 0.0


def test_the_wire_layer_is_scored_the_same_way():
    records = [_rec("raw", "a", True, wire=False), _rec("raw", "b", True, wire=True)]
    assert per_case(records, "correct", layer="wire_scores") == {("raw", "native"): {"a": 0.0, "b": 1.0}}  # fmt: skip


# --- the committed set -----------------------------------------------------------------------


def test_the_committed_set_has_ten_cases_per_category():
    ds = load_dataset("toolcall")
    assert isinstance(ds, ToolCallSet)
    counts: dict[str, int] = {}
    for case in ds.cases:
        counts[case.category] = counts.get(case.category, 0) + 1
    assert counts == dict.fromkeys(
        ("simple", "multiple", "parallel", "missing_argument", "irrelevant", "nested"), 10
    )


def test_every_expected_call_in_the_committed_set_scores_as_correct():
    """The scorer and the set agree: the expected calls, reported as a model would make them,
    pass every assertion, and so do their alternatives. A broken case would look exactly like
    a model failure on every path."""
    ds = load_dataset("toolcall")
    specs = {t.name: t for t in ds.tools}
    for spec in ds.tools:
        Draft202012Validator.check_schema(spec.parameters)
        # An unquoted "e.g. 15." in a flow mapping turns into a key with a null value.
        for name, prop in spec.properties.items():
            assert None not in prop.values(), (spec.name, name)
    for case in ds.cases:
        for exp in case.expected_calls:
            assert not list(Draft202012Validator(specs[exp.name].parameters).iter_errors(exp.arguments)), case.id  # fmt: skip
        calls = [report_tool_call(e.name, e.arguments) for e in reversed(case.expected_calls)]
        reply = "Which one do you mean?" if case.category == "missing_argument" else "Done."
        checks = score_response(case, ds, calls, reply)
        assert all(c.ok for c in checks.values()), (case.id, checks)
