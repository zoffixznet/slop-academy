"""Token accounting, prices and the eval budget guard (`slop eval run --budget`, `slop eval
cost`). Fake chat models report 100 input and 20 output tokens per call."""

from __future__ import annotations

import json

import pytest
import yaml
from pydantic_ai.messages import ModelResponse, TextPart
from pydantic_ai.models.function import FunctionModel
from pydantic_ai.models.test import TestModel
from typer.testing import CliRunner

from fakes import FakeStructuredChat, ai, answer_json
from slop_academy.cli import app
from slop_academy.errors import BudgetExceeded
from slop_academy.evals.cost import (
    BudgetGuard,
    BudgetStop,
    CaseEstimate,
    estimate_per_case,
    preflight,
    project,
    rollup,
    run_cost,
)
from slop_academy.evals.judge import JudgeEvaluator
from slop_academy.evals.prices import Price, PriceTable
from slop_academy.evals.report import diff_results, render_diff, render_run
from slop_academy.evals.runner import run_eval

Q1 = "How does interrupt and Command resume work in LangGraph?"
Q2 = "What does a LangGraph checkpointer store?"
Q3 = "How do you define a tool in PydanticAI?"
FLASH = "google:gemini-2.5-flash"
PRICES = PriceTable(
    as_of="2026-01-01",
    currency="USD",
    models={"ollama:*": Price(0.0, 0.0), FLASH: Price(0.30, 2.50), "openai:x": Price(1.0, 10.0)},
)
# Local tokens priced like a cloud model, so a run with fakes has something to spend.
DEAR = PriceTable(as_of="2026-01-01", currency="USD", models={"ollama:*": Price(1000.0, 5000.0)})
CASE = (100 * 1000 + 20 * 5000) / 1_000_000  # one chain case on DEAR: 0.2


def _dataset(tmp_path, questions, key_points=()):
    path = tmp_path / "set.yaml"
    cases = [
        {"id": f"c-{i:02d}", "question": q, "topic": "langgraph", "key_points": list(key_points)}
        for i, q in enumerate(questions, start=1)
    ]
    path.write_text(yaml.safe_dump({"kind": "golden", "name": "set", "cases": cases}))
    return str(path)


def _row(cid, inp=100, out=20, status="answered", model=None, judge=(0, 0)):
    return {
        "id": cid,
        "status": status,
        "input_tokens": inp,
        "output_tokens": out,
        "model": model,
        "judge_input_tokens": judge[0],
        "judge_output_tokens": judge[1],
        "scores": {},
        "assertions": {},
    }


def _result(rows, chat="ollama:m", judge_model=FLASH, counted=True):
    return {
        "label": "chain",
        "dataset": "golden",
        "chat_model": chat,
        "judge_model": judge_model,
        "summary": {"cases": len(rows), "judge_tokens_counted": counted},
        "cases": rows,
    }


# --- accounting ---------------------------------------------------------------------------------


def test_run_cost_prices_engine_per_row_and_judge_separately():
    rows = [
        _row("a", judge=(1000, 100)),
        _row("b", model=FLASH, judge=(1000, 100)),  # a router sent this one to the cloud
        _row("c", status="refused", judge=(0, 0)),  # not judged
    ]
    cost = run_cost(_result(rows), PRICES)
    assert (cost["engine"]["input"], cost["engine"]["output"], cost["engine"]["rows"]) == (
        300,
        60,
        3,
    )
    assert cost["engine"]["cost"] == pytest.approx((100 * 0.30 + 20 * 2.50) / 1e6)
    assert (cost["judge"]["input"], cost["judge"]["output"]) == (2000, 200)
    assert cost["judge"]["cost"] == pytest.approx((2000 * 0.30 + 200 * 2.50) / 1e6)
    assert cost["total"] == pytest.approx(cost["engine"]["cost"] + cost["judge"]["cost"])
    assert cost["lower_bound"] is False and cost["unpriced"] == []
    assert cost["as_of"] == "2026-01-01"


def test_unknown_counts_make_a_lower_bound_never_a_zero():
    rows = [_row("a"), _row("b", inp=None, out=None), _row("c", status="crashed")]
    cost = run_cost(_result(rows, judge_model=None), PRICES)
    assert cost["engine"]["rows"] == 1 and cost["engine"]["unknown"] == 2
    assert cost["lower_bound"] is True
    # A report from before the judge was counted: every judged row is unknown.
    old = run_cost(_result([_row("a")], counted=False), PRICES)
    assert old["judge"]["unknown"] == 1 and old["lower_bound"] is True


def test_skipped_rows_spent_nothing():
    rows = [_row("a"), {"id": "b", "status": "skipped", "scores": {}, "assertions": {}}]
    cost = run_cost(_result(rows, judge_model=None), PRICES)
    assert cost["engine"]["rows"] == 1 and cost["engine"]["unknown"] == 0
    assert cost["lower_bound"] is False


def test_a_model_missing_from_the_table_has_no_cost():
    cost = run_cost(_result([_row("a")], chat="openai:unlisted", judge_model=None), PRICES)
    assert cost["engine"]["cost"] is None and cost["total"] is None
    assert cost["unpriced"] == ["openai:unlisted"]


def test_projection_reuses_the_counts_and_rollup_sums_runs():
    one = run_cost(_result([_row("a", judge=(1000, 100))]), PRICES)
    p = project(one, "openai:x", PRICES)
    assert p["engine"] == pytest.approx((100 * 1.0 + 20 * 10.0) / 1e6)
    assert p["judge"] == pytest.approx((1000 * 1.0 + 100 * 10.0) / 1e6)
    assert project(one, "openai:nope", PRICES)["total"] is None
    total = rollup([one, one])
    assert total["runs"] == 2 and total["engine"]["input"] == 200
    assert total["total"] == pytest.approx(2 * one["total"])
    assert total["judge"]["model"] == FLASH


# --- the judge's tokens -------------------------------------------------------------------------


def _judge_verdict():
    return TestModel(
        custom_output_args={
            "faithfulness": 5,
            "faithfulness_reason": "supported",
            "key_points": [{"point": "p", "covered": True}],
        }
    )


def test_judge_tokens_land_on_the_rows(runtime, tmp_path):
    top = runtime.retriever.search(Q1)[0].chunk
    model = FakeStructuredChat(
        responses=[ai(answer_json(top)), ai(answer_json(top, text="No.", refused=True))]
    )
    result = run_eval(
        runtime,
        "chain",
        _dataset(tmp_path, [Q1, Q2], key_points=["p"]),
        judge_model=_judge_verdict(),
        engine_model=model,
    )
    answered, refused = result["cases"]
    assert answered["status"] == "answered" and answered["judge_requests"] == 1
    assert answered["judge_input_tokens"] > 0 and answered["judge_output_tokens"] > 0
    assert (refused["judge_input_tokens"], refused["judge_requests"]) == (0, 0)
    assert result["summary"]["judge_tokens_counted"] is True
    cost = run_cost(result, PRICES)
    assert cost["judge"]["input"] == answered["judge_input_tokens"]
    assert cost["engine"]["input"] == 200 and cost["lower_bound"] is False


def test_a_judge_that_fails_still_reports_what_it_spent(runtime, tmp_path):
    top = runtime.retriever.search(Q1)[0].chunk
    model = FakeStructuredChat(responses=[ai(answer_json(top))])

    def never_valid(messages, info):
        return ModelResponse(parts=[TextPart("not a verdict")])

    result = run_eval(
        runtime,
        "chain",
        _dataset(tmp_path, [Q1], key_points=["p"]),
        judge_model=FunctionModel(never_valid),
        engine_model=model,
    )
    row = result["cases"][0]
    assert row.get("judge_error")
    assert row["judge_requests"] == 3  # the first try and two retries, all billed
    assert row["judge_input_tokens"] > 0


# --- the guard ----------------------------------------------------------------------------------


def test_preflight_refuses_over_budget_and_unknowns():
    est = CaseEstimate("prev", 10, 100, 20, 1000, 100, 0.0, 0.00055)
    assert preflight(1.0, 30, None, ["ollama:m"], PRICES) == 0.0  # nothing bills
    assert preflight(1.0, 30, est, ["ollama:m", FLASH], PRICES) == pytest.approx(0.0165)
    with pytest.raises(BudgetExceeded, match="over the budget") as exc:
        preflight(0.01, 30, est, ["ollama:m", FLASH], PRICES)
    assert exc.value.exit_code == 10
    with pytest.raises(BudgetExceeded, match="no previous run"):
        preflight(1.0, 30, None, ["ollama:m", FLASH], PRICES)
    with pytest.raises(BudgetExceeded, match="no price for openai:unlisted"):
        preflight(1.0, 30, est, ["openai:unlisted"], PRICES)


def test_estimate_per_case_uses_rows_that_ran():
    prev = _result(
        [_row("a", judge=(1000, 100)), _row("b", judge=(3000, 300)), _row("c", status="crashed")]
    )
    est = estimate_per_case(prev, "prev", "ollama:m", FLASH, PRICES)
    assert (est.cases, est.engine_input, est.judge_input, est.judge_output) == (2, 100, 2000, 200)
    assert est.cost == pytest.approx((2000 * 0.30 + 200 * 2.50) / 1e6)
    assert estimate_per_case(prev, "prev", "ollama:m", "openai:unlisted", PRICES) is None
    unjudged = _result([_row("a")], counted=False)
    assert estimate_per_case(unjudged, "prev", "ollama:m", FLASH, PRICES) is None


def test_guard_stops_within_one_case_of_the_limit(runtime, tmp_path):
    chunk = runtime.retriever.search(Q1)[0].chunk
    model = FakeStructuredChat(responses=[ai(answer_json(chunk))] * 3)
    guard = BudgetGuard(limit=0.5, prices=DEAR, chat_model=runtime.settings.chat_model)
    result = run_eval(
        runtime, "chain", _dataset(tmp_path, [Q1, Q2, Q3]), engine_model=model, case_hook=guard
    )
    statuses = [r["status"] for r in result["cases"]]
    assert statuses[2] == "skipped" and "skipped" not in statuses[:2]
    assert guard.spent() == pytest.approx(2 * CASE)
    assert guard.limit - CASE < guard.spent() <= guard.limit
    s = result["summary"]
    assert (s["skipped"], s["errored"]) == (1, 0)  # a skipped case is not an error
    assert s["schema_valid"] == 1.0  # and it does not drag the means down
    assert result["stopped"]["skipped"] == 1 and "budget" in result["stopped"]["reason"]
    assert guard.summary()["stopped"]["after_cases"] == 2
    result["cost"] = run_cost(result, DEAR)
    assert result["cost"]["total"] == pytest.approx(guard.spent())
    md = render_run(result)
    assert "stopped early" in md and "## Cost" in md and "Prices as of 2026-01-01" in md


def test_guard_counts_the_judge_one_case_late():
    judge = JudgeEvaluator(model=None)
    guard = BudgetGuard(
        limit=1.0, prices=PRICES, chat_model="ollama:m", judge_model=FLASH, judge=judge
    )
    guard.before_case("a", "q")
    judge.usage["a"] = (1_000_000, 0, 1)  # the judge scored case a after the hook: $0.30
    assert guard.spent() == pytest.approx(0.30)
    guard.cases_done = 1
    guard.before_case("b", "q")  # 0.30 + 0.30 fits
    judge.usage["b"] = (1_000_000, 0, 1)
    guard.cases_done = 2
    guard.before_case("c", "q")  # 0.60 + 0.30 fits
    judge.usage["c"] = (1_000_000, 0, 1)
    guard.cases_done = 3
    with pytest.raises(BudgetStop, match="budget"):
        guard.before_case("d", "q")  # 0.90 + 0.30 does not
    assert guard.skipped == ["d"]


def test_diff_marks_a_stopped_run_and_pairs_only_what_ran():
    full = _result([_row("a"), _row("b")])
    for r in full["cases"]:
        r["assertions"] = {"schema_valid": True}
    partial = _result([_row("a"), {"id": "b", "status": "skipped", "scores": {}, "assertions": {}}])
    partial["cases"][0]["assertions"] = {"schema_valid": True}
    partial["stopped"] = {"skipped": 1, "reason": "budget reached"}
    full["summary"].update(schema_valid=1.0)
    partial["summary"].update(schema_valid=1.0)
    diff = diff_results(full, partial)
    assert diff["shared_cases"] == 1 and diff["stopped"] == {"b": partial["stopped"]}
    assert "B stopped early" in render_diff(diff)


# --- the commands -------------------------------------------------------------------------------


def _previous_run(tmp_path, name="20260101-000000-chain-golden", stopped=None):
    rows = [
        {
            **_row(f"c{i}", inp=1000, out=200, judge=(2000, 300)),
            "latency_s": 1.0,
            "llm_calls": 1,
            "tool_calls": 0,
        }
        for i in range(4)
    ]
    report = {
        **_result(rows),
        "kind": "golden",
        "created": "2026-01-01T00:00:00+00:00",
        "embed_model": "e",
        "top_k": 5,
    }
    if stopped:
        report["stopped"] = stopped
    out = tmp_path / "data" / "runs" / name
    out.mkdir(parents=True)
    (out / "report.json").write_text(json.dumps(report))
    (out / "experiment.json").write_text(json.dumps({"name": "lab-acct", "note": ""}))
    return name


def test_eval_run_refuses_an_over_budget_run_before_any_model(tmp_path, monkeypatch):
    import slop_academy.cli as cli

    _previous_run(tmp_path)
    monkeypatch.setenv("SLOP_JUDGE_MODEL", FLASH)
    monkeypatch.setattr(cli, "vram_preflight", lambda s=None: pytest.fail("reached a model"))
    result = CliRunner().invoke(
        app, ["eval", "run", "-e", "chain", "-n", "5", "--budget", "0.001", "-x", "lab-acct"]
    )
    assert isinstance(result.exception, BudgetExceeded), result.output
    assert result.exception.exit_code == 10
    assert "projected cost $0.0068 for 5 cases" in str(result.exception)


def test_eval_cost_command_shows_tokens_cost_and_projection(tmp_path):
    _previous_run(tmp_path)
    runner = CliRunner()
    out = runner.invoke(
        app, ["eval", "cost", "lab-acct", "-p", "anthropic:claude-haiku-4-5"], standalone_mode=False
    )
    assert out.exit_code == 0, out.output
    assert "4,000" in out.output and "8,000" in out.output  # engine and judge input
    assert "claude-haiku-4-5" in out.output and "Prices as of" in out.output
    payload = json.loads(runner.invoke(app, ["eval", "cost", "lab-acct", "--json"]).stdout)
    assert payload["total"]["judge"]["input"] == 8000
    assert payload["total"]["total"] == pytest.approx(4 * (2000 * 0.30 + 300 * 2.50) / 1e6)
    _previous_run(tmp_path, "20260102-000000-chain-golden", stopped={"skipped": 1, "reason": "x"})
    both = runner.invoke(app, ["eval", "cost", "lab-acct"], standalone_mode=False)
    assert both.exit_code == 0 and "total" in both.output  # a row per run, then the sum
    runs = json.loads(runner.invoke(app, ["eval", "cost", "lab-acct", "--json"]).stdout)["runs"]
    stopped = {r["run"]: bool(r["stopped"]) for r in runs}
    assert stopped == {"20260101-000000-chain-golden": False, "20260102-000000-chain-golden": True}
    missing = runner.invoke(app, ["eval", "cost", "nothing-by-this-name"])
    assert "no eval runs named" in str(missing.exception)
