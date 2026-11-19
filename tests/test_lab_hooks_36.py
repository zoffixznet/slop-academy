"""The hook lab 36's repeated-trial part builds on: `run_eval(repeats=N)` and
`slop eval run --repeat N` run every case N times and keep one row per trial, and the summary,
the diff, the baseline and the reports treat a case's trials as one case. What a trial passing
means, pass^k, the flake rate and the gate are the lab's to write. Fakes only."""

from __future__ import annotations

import json

import pytest
from typer.testing import CliRunner

from fakes import FakeStructuredChat, ai, answer_json
from slop_academy.cli import app
from slop_academy.errors import EvalError
from slop_academy.evals.report import (
    baseline_key,
    diff_results,
    per_case_values,
    render_diff,
    render_run,
    summary_table,
    trials_by_case,
)
from slop_academy.evals.runner import aggregate, run_eval
from test_eval_cli import fake_eval  # noqa: F401  (the fixture)
from test_evals import Q1, Q2, golden
from test_web import client  # noqa: F401  (the fixture)


def _answers(runtime, passes: int) -> FakeStructuredChat:
    """`passes` rounds of answers for the two cases of the mini set, in the order a repeated
    run asks them: lg-01, ref-01, lg-01, ref-01, ..."""
    top = runtime.retriever.search(Q1)[0].chunk
    ref = runtime.retriever.search(Q2)[0].chunk
    one_pass = [ai(answer_json(top)), ai(answer_json(ref, refused=True))]
    return FakeStructuredChat(responses=one_pass * passes)


class _Recorder:
    def __init__(self) -> None:
        self.seen: list[str] = []

    def before_case(self, case_id: str, question: str) -> None:
        self.seen.append(case_id)

    def after_case(self, case_id, result) -> None:
        pass


def _row(cid: str, trial: int, refusal: bool, status: str = "answered", **extra) -> dict:
    return {
        "id": cid,
        "repeat": trial,
        "status": status,
        "question": f"question {cid}",
        "scores": extra.pop("scores", {}),
        "assertions": {"refusal_correct": refusal},
        "latency_s": extra.pop("latency_s", 1.0),
        "llm_calls": 1,
        "tool_calls": 0,
        **extra,
    }


def _repeated(label: str, rows: list[dict], repeats: int) -> dict:
    return {
        "label": label,
        "dataset": "mini",
        "kind": "golden",
        "created": "t",
        "chat_model": "ollama:m",
        "judge_model": None,
        "embed_model": "e",
        "top_k": 5,
        "repeats": repeats,
        "summary": aggregate(rows),
        "cases": rows,
    }


# --- the run ---------------------------------------------------------------------------------


def test_a_repeated_run_keeps_a_row_per_trial_and_runs_pass_by_pass(runtime, tmp_path):
    hook = _Recorder()
    result = run_eval(
        runtime, "chain", golden(tmp_path), engine_model=_answers(runtime, 3), repeats=3,
        case_hook=hook,
    )  # fmt: skip
    assert result["repeats"] == 3
    # Every case once, then every case again: never one case three times in a row.
    assert hook.seen == ["lg-01", "ref-01"] * 3
    # The rows come back in case order, each case's trials numbered in the order they ran.
    assert [(r["id"], r["repeat"]) for r in result["cases"]] == [
        ("lg-01", 1), ("lg-01", 2), ("lg-01", 3), ("ref-01", 1), ("ref-01", 2), ("ref-01", 3),
    ]  # fmt: skip
    assert list(result["cases"][0])[:3] == ["id", "repeat", "status"]
    assert [r["status"] for r in result["cases"]] == ["answered"] * 3 + ["refused"] * 3
    summary = result["summary"]
    assert summary["cases"] == 2 and summary["n"]["refusal_correct"] == 2
    assert summary["refusal_correct"] == 1.0


def test_an_ordinary_run_has_no_trial_numbers(runtime, tmp_path):
    result = run_eval(runtime, "chain", golden(tmp_path), engine_model=_answers(runtime, 1))
    assert "repeats" not in result
    assert not any("repeat" in r for r in result["cases"])
    assert [r["id"] for r in result["cases"]] == ["lg-01", "ref-01"]


def test_a_crashed_trial_keeps_its_number_and_counts_once(runtime, tmp_path, monkeypatch):
    from slop_academy.engines.chain import ChainEngine

    real = ChainEngine.answer
    asked: list[str] = []

    def second_try_fails(self, question):
        asked.append(question)
        if question == Q1 and asked.count(Q1) == 2:
            raise RuntimeError("model went away")
        return real(self, question)

    monkeypatch.setattr(ChainEngine, "answer", second_try_fails)
    top = runtime.retriever.search(Q1)[0].chunk
    ref = runtime.retriever.search(Q2)[0].chunk
    # The second lg-01 trial crashes before it asks the model, so ref-01 takes the next answer.
    good, refusal = ai(answer_json(top)), ai(answer_json(ref, refused=True))
    model = FakeStructuredChat(responses=[good, refusal, refusal, good, refusal])
    result = run_eval(runtime, "chain", golden(tmp_path), engine_model=model, repeats=3)
    lg = trials_by_case(result["cases"])["lg-01"]
    assert [(r["repeat"], r["status"]) for r in lg] == [
        (1, "answered"), (2, "crashed"), (3, "answered"),
    ]  # fmt: skip
    assert lg[1]["assertions"] == {"schema_valid": False}
    summary = result["summary"]
    assert summary["errored"] == 1 and summary["cases"] == 2
    # lg-01 passed schema_valid on two of its three trials: 2/3 for the case, then the mean
    # over the two cases.
    assert summary["schema_valid"] == pytest.approx((2 / 3 + 1.0) / 2, abs=1e-4)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"repeats": 0}, "at least 1"),
        ({"repeats": 2, "retrieval_only": True}, "chat model in the loop"),
        ({"repeats": 2, "guards_only": True}, "chat model in the loop"),
    ],
)
def test_repeats_that_cannot_mean_anything_are_refused(runtime, tmp_path, kwargs, message):
    with pytest.raises(EvalError, match=message):
        run_eval(runtime, "chain", golden(tmp_path), **kwargs)


# --- the summary -----------------------------------------------------------------------------


def test_the_summary_averages_each_case_before_it_averages_over_cases():
    rows = [
        _row("a", 1, True), _row("a", 2, True), _row("a", 3, False),
        _row("b", 1, True), _row("b", 2, True), _row("b", 3, True),
    ]  # fmt: skip
    s = aggregate(rows)
    assert s["cases"] == 2 and s["n"]["refusal_correct"] == 2
    assert s["refusal_correct"] == pytest.approx((2 / 3 + 1.0) / 2, abs=1e-4)
    # Resampled over the two cases' rates (2/3 and 1), the bracket cannot fall below 2/3;
    # resampled over the six trials as if they were cases, it would reach 0.5.
    assert s["intervals"]["refusal_correct"][0] >= 0.6666
    assert (
        aggregate([dict(r, id=f"{r['id']}{r['repeat']}") for r in rows])["intervals"][
            "refusal_correct"
        ][0]
        <= 0.5
    )


def test_a_score_missing_on_some_trials_is_averaged_over_the_trials_that_have_it():
    rows = [
        _row("a", 1, True, scores={"coverage": 1.0}, latency_s=2.0),
        _row("a", 2, True, latency_s=4.0, judge_error="judge m: timeout"),
        _row("b", 1, True, scores={"coverage": 0.0}, latency_s=6.0),
        _row("b", 2, True, scores={"coverage": 0.5}, status="crashed", latency_s=99.0),
    ]
    s = aggregate(rows)
    assert s["coverage"] == pytest.approx((1.0 + 0.25) / 2)
    # Cost figures leave crashed trials out, then average per case: (3 + 6) / 2.
    assert s["mean_latency_s"] == pytest.approx(4.5)
    assert s["judge_errors"] == 1 and s["errored"] == 1


# --- diff, baseline and reports --------------------------------------------------------------


def test_per_case_values_and_the_diff_pair_cases_not_trials():
    a = _repeated(
        "a", [_row("x", 1, True), _row("x", 2, False), _row("y", 1, True), _row("y", 2, True)], 2
    )
    b = _repeated(
        "b", [_row("x", 1, False), _row("x", 2, False), _row("y", 1, True), _row("y", 2, True)], 2
    )
    assert per_case_values(a, "refusal_correct") == {"x": 0.5, "y": 1.0}
    d = diff_results(a, b, resamples=200)
    (m,) = [m for m in d["metrics"] if m["metric"] == "refusal_correct"]
    assert (m["a"], m["b"], m["n"], m["delta"]) == (0.75, 0.5, 2, -0.25)
    assert d["shared_cases"] == 2 and d["only_a"] == d["only_b"] == 0
    assert d["a"]["repeats"] == d["b"]["repeats"] == 2
    # The case lists compare first trials: x passed in A's first trial and failed in B's.
    assert [(f["id"], f["a"], f["b"]) for f in d["flips"]] == [("x", "pass", "fail")]
    assert "trials per case: A 2, B 2" in render_diff(d)


def test_an_ordinary_diff_says_nothing_about_trials():
    one = _repeated("a", [_row("x", 1, True)], 2)
    for r in one["cases"]:
        del r["repeat"]
    del one["repeats"]
    d = diff_results(one, one, resamples=50)
    assert "repeats" not in d["a"] and "trials per case" not in render_diff(d)


def test_a_repeated_run_has_its_own_baseline_entry():
    rows = [_row("x", 1, True), _row("x", 2, True)]
    repeated = _repeated("lc-agent", rows, 2)
    assert baseline_key(repeated) == "lc-agent/mini/1/r2"
    single = {**repeated, "summary": aggregate(rows[:1])}
    del single["repeats"]
    assert baseline_key(single) == "lc-agent/mini/1"
    assert baseline_key({**repeated, "top_k": 3}) == "lc-agent/mini/1/k3/r2"


def test_the_reports_show_the_trials():
    rows = [_row("x", 1, True), _row("x", 2, False), _row("y", 1, True), _row("y", 2, True)]
    result = _repeated("lc-agent", rows, 2)
    assert "| lc-agent | 2 x2 |" in summary_table([result])
    md = render_run(result)
    assert "| x [1] |" in md and "| x [2] |" in md
    assert "Every case ran 2 times" in md


def test_the_web_pages_show_the_trials(client, settings):  # noqa: F811
    rows = [_row("x", 1, True), _row("x", 2, False), _row("y", 1, True), _row("y", 2, True)]
    names = ["20260101-000000-lc-agent-mini", "20260102-000000-lc-agent-mini"]
    for name in names:
        (settings.runs_dir / name).mkdir(parents=True)
        report = _repeated("lc-agent", rows, 2)
        (settings.runs_dir / name / "report.json").write_text(json.dumps(report))
    page = client.get(f"/evals/{names[0]}").text
    assert '<td class="num">2 x2</td>' in page and "Every case ran 2 times" in page
    # Each case's trials are told apart, not listed as the same case twice.
    assert page.count("trial 1</span>") == 2 and page.count("trial 2</span>") == 2
    diff = client.get(f"/evals/diff?run={names[0]}&run={names[1]}").text
    assert "Trials per case: A 2, B 2" in diff


# --- the command -----------------------------------------------------------------------------


def test_the_command_passes_the_repeat_count(fake_eval):  # noqa: F811
    res = CliRunner().invoke(
        app, ["eval", "run", "-d", "trajectories", "--repeat", "5", "--no-judge"]
    )
    assert res.exit_code == 0, res.output
    assert fake_eval["run_eval"][-1]["repeats"] == 5
    assert CliRunner().invoke(app, ["eval", "run", "--no-judge"]).exit_code == 0
    assert fake_eval["run_eval"][-1]["repeats"] == 1


def test_the_command_refuses_a_repeat_count_below_one(fake_eval):  # noqa: F811
    res = CliRunner().invoke(app, ["eval", "run", "--repeat", "0", "--no-judge"])
    assert res.exit_code == 2
    assert not fake_eval["run_eval"]
