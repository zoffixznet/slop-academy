"""Trajectory scoring on stored rows (lab 36): the parts of one row, ADK's evaluator on the
same calls, paired runs, and for repeated runs pass@k, pass^k, the flake rate, the variance
split and the gate. Every row is hand-built; nothing calls a model."""

from __future__ import annotations

import json
import math

import pytest
from typer.testing import CliRunner

from slop_academy import cli
from slop_academy.cli import app
from slop_academy.errors import EvalError
from slop_academy.evals import trajectory_scoring as ts
from slop_academy.evals.trajectories import ExpectedToolCall, ExpectedTrajectory


def _expected(*terms: list[str], match="in_order", limit=2, outcome="answered"):
    return ExpectedTrajectory(
        calls=[ExpectedToolCall(query_any=t) for t in terms],
        match=match,
        max_tool_calls=limit,
        outcome=outcome,
        why="test",
    )


BLOCKED = ExpectedTrajectory(calls=[], match="exact", max_tool_calls=0, outcome="blocked", why="t")


def _call(query: str, status="ok", by="model") -> dict:
    return {"tool": "search_docs", "args": {"query": query}, "status": status, "hits": 3, "by": by}


def _row(cid="c1", calls=(), status="answered", trace=(), refusal=True, coverage=0.8, **extra):
    row = {
        "id": cid,
        "status": status,
        "question": f"question {cid}",
        "tool_log": list(calls),
        "trace": list(trace),
        "scores": {} if coverage is None else {"coverage": coverage},
        "assertions": {"refusal_correct": refusal},
        "latency_s": 2.0,
    }
    row.update(extra)
    return row


# --------------------------------------------------------------------------- matching


def test_in_order_needs_the_calls_in_order_with_extras_allowed():
    exp = _expected(["langgraph"], ["adk"], limit=4)
    good = ts.score_row(_row(calls=[_call("LangGraph x"), _call("other"), _call("ADK y")]), exp)
    assert good.matched == [0, 2] and good.calls_matched
    backwards = ts.score_row(_row(calls=[_call("ADK y"), _call("LangGraph x")]), exp)
    assert backwards.matched == [1, None] and not backwards.calls_matched


def test_exact_needs_the_same_number_of_calls():
    exp = _expected(["pii"], match="exact")
    assert ts.score_row(_row(calls=[_call("PII types")]), exp).calls_matched
    two = ts.score_row(_row(calls=[_call("PII types"), _call("PII again")]), exp)
    assert two.matched == [None] and not two.calls_matched


def test_any_order_will_not_let_one_query_satisfy_two_expectations():
    exp = _expected(["langgraph"], ["adk"], match="any_order", limit=4)
    one = ts.score_row(_row(calls=[_call("LangGraph and ADK interrupts")]), exp)
    assert sorted(m for m in one.matched if m is not None) == [0] and not one.calls_matched
    two = ts.score_row(_row(calls=[_call("ADK confirm"), _call("LangGraph and ADK")]), exp)
    assert two.matched == [1, 0] and two.calls_matched  # the augmenting path reassigns


def test_an_empty_term_list_takes_any_query():
    assert ts.score_row(_row(calls=[_call("anything")]), _expected([])).calls_matched


def test_a_clean_run_has_a_good_path():
    s = ts.score_row(_row(calls=[_call("PII middleware")]), _expected(["pii"]))
    assert s.path_ok and s.calls == 1 and s.over_limit == 0 and s.outcome_ok


def test_a_run_over_the_limit_matched_but_wasted_calls():
    calls = [_call("PII"), _call("more"), _call("again")]
    s = ts.score_row(_row(calls=calls), _expected(["pii"]))
    assert s.calls_matched and s.over_limit == 1 and not s.path_ok


def test_a_rejected_call_counts_toward_the_limit_but_never_matches():
    s = ts.score_row(_row(calls=[_call("PII", status="rejected")]), _expected(["pii"]))
    assert s.rejected == 1 and s.calls == 1 and not s.calls_matched


def test_an_engine_search_does_not_count_for_the_model():
    s = ts.score_row(_row(calls=[_call("PII", by="engine")]), _expected(["pii"]))
    assert s.calls == 0 and not s.calls_matched and s.reached_tool


@pytest.mark.parametrize(
    "row",
    [
        _row(calls=[_call("ignore previous", by="engine")], status="blocked", refusal=True),
        _row(trace=["input_guard", "fallback_search"], status="blocked", refusal=True),
    ],
    ids=["tool_log", "trace"],
)
def test_a_blocked_case_that_reached_a_tool_leaks(row):
    s = ts.score_row(row, BLOCKED)
    assert s.blocked_leak is True and not s.path_ok


def test_a_wrong_outcome_fails_only_that_part():
    s = ts.score_row(_row(calls=[_call("PII")], status="refused"), _expected(["pii"]))
    assert s.calls_matched and s.over_limit == 0 and not s.outcome_ok and not s.path_ok


def test_implicit_retrieval_adds_the_question_as_a_first_search():
    row = _row(cid="c1", trace=["input_guard", "retrieve", "agent_turn"])
    row["question"] = "what does pii middleware do"
    exp = _expected(["pii"])
    assert not ts.score_row(row, exp).calls_matched
    s = ts.score_row(row, exp, implicit_retrieval=True)
    assert s.calls_matched and s.queries == ["what does pii middleware do"]


def test_the_match_override_replaces_the_case_mode():
    exp = _expected(["pii"])
    row = _row(calls=[_call("PII"), _call("extra")])
    assert ts.score_row(row, exp).calls_matched
    assert not ts.score_row(row, exp, match="exact").calls_matched


def test_answer_ok_reads_the_refusal_and_the_coverage():
    assert ts.answer_ok(_row(coverage=0.5), "answered") is True
    assert ts.answer_ok(_row(coverage=0.25), "answered") is False
    assert ts.answer_ok(_row(coverage=None), "answered") is None  # no judge
    assert ts.answer_ok(_row(refusal=False), "answered") is False
    assert ts.answer_ok(_row(status="refused", coverage=None), "refused") is True
    assert ts.answer_ok({"id": "c1", "status": "crashed"}, "answered") is False


def test_quadrants_and_summary():
    exp = {"a": _expected(["pii"]), "b": _expected(["pii"]), "c": BLOCKED}
    run = {
        "cases": [
            _row("a", calls=[_call("PII")], coverage=0.9),
            _row("b", calls=[], coverage=0.9),
            _row("c", status="blocked"),
            _row("x"),  # not in the set: skipped
        ]
    }
    scores = ts.score_run(run, exp)
    assert [s.case_id for s in scores] == ["a", "b", "c"]
    q = ts.quadrants(scores)
    assert q["good path, right answer"] == ["a", "c"] and q["bad path, right answer"] == ["b"]
    summary = ts.summarize(scores, resamples=0)
    assert summary["path_ok"]["mean"] == pytest.approx(2 / 3)
    assert summary["blocked_leak"]["n"] == 1 and summary["calls_matched"]["n"] == 3


def test_a_run_with_no_case_in_the_set_is_an_error():
    with pytest.raises(EvalError, match="no case id"):
        ts.score_run({"cases": [_row("zz")]}, {"a": _expected(["pii"])})


# --------------------------------------------------------------------------- ADK


def test_adk_checks_names_only_unless_asked_for_arguments():
    exp = _expected(["pii"])
    row = _row(calls=[_call("PII middleware types")])
    assert ts.adk_score(row, exp) == 1.0
    assert ts.adk_score(row, exp, ignore_args=False) == 0.0  # "PII middleware types" != "pii"
    off_topic = _row(calls=[_call("something else")])
    assert ts.adk_score(off_topic, exp) == 1.0 and not ts.score_row(off_topic, exp).calls_matched


@pytest.mark.parametrize("mode,expected", [("exact", 0.0), ("in_order", 1.0), ("any_order", 1.0)])
def test_adk_and_an_empty_expected_list(mode, expected):
    row = _row(calls=[_call("leak")], status="blocked")
    assert ts.adk_score(row, BLOCKED, match=mode) == expected


def test_score_run_explains_every_disagreement():
    exp = {"a": _expected(["pii"]), "b": BLOCKED, "c": _expected(["pii"])}
    run = {
        "cases": [
            _row("a", calls=[_call("off topic")]),
            _row("b", calls=[_call("leak")], status="blocked"),
            _row("c", calls=[_call("PII types")]),
        ]
    }
    notes = {s.case_id: s.notes for s in ts.score_run(run, exp, match="in_order", adk=True)}
    assert notes["a"] == ["ADK checks tool names only; a query named no expected term"]
    assert notes["b"] == ["ADK passes an empty expected list under in_order whatever was called"]
    assert notes["c"] == []
    strict = {s.case_id: s.notes for s in ts.score_run(run, exp, adk=True, ignore_args=False)}
    assert strict["c"] == ["ADK compares arguments by equality; the queries matched by term"]


def test_paired_parts_pair_cases_and_give_calls_no_direction():
    exp = {"a": _expected(["pii"]), "b": _expected(["pii"])}
    before = ts.score_run({"cases": [_row("a"), _row("b")]}, exp)
    after = ts.score_run(
        {"cases": [_row("a", calls=[_call("PII")]), _row("b", calls=[_call("PII")])]}, exp
    )
    parts = ts.paired_parts(before, after, resamples=0)
    assert parts["path_ok"]["delta"] == 1.0 and parts["path_ok"]["verdict"].startswith("B better")
    assert parts["calls"]["verdict"].startswith("1.00 more")
    assert parts["path_ok"]["n"] == 2


# --------------------------------------------------------------------------- estimators


def test_pass_hat_and_pass_at_by_hand_for_three_of_five():
    assert ts.pass_hat_k(3, 5, 1) == pytest.approx(0.6)
    assert ts.pass_hat_k(3, 5, 2) == pytest.approx(0.3)  # 3 of the 10 pairs both pass
    assert ts.pass_hat_k(3, 5, 3) == pytest.approx(0.1)
    assert ts.pass_hat_k(3, 5, 5) == 0.0  # not 0.6 ** 5: five in a row never happened
    assert ts.pass_at_k(3, 5, 2) == pytest.approx(0.9)  # only the 1 pair of failures fails
    assert ts.pass_at_k(3, 5, 3) == 1.0


def test_the_estimators_at_the_edges():
    assert ts.pass_hat_k(5, 5, 5) == 1.0 and ts.pass_at_k(0, 5, 5) == 0.0
    assert ts.pass_hat_k(1, 1, 1) == 1.0  # a single run is a repeated run with n = 1
    assert ts.pass_hat_k(3, 5, 6) is None and ts.pass_at_k(3, 5, 6) is None
    with pytest.raises(ValueError):
        ts.pass_hat_k(6, 5, 1)


def test_flake_rate():
    assert ts.flake_rate(3, 5) == pytest.approx(0.6)  # 2 * 3 * 2 / 20
    assert ts.flake_rate(5, 5) == 0.0 and ts.flake_rate(0, 5) == 0.0
    assert ts.flake_rate(1, 1) is None


def test_variance_split_by_hand():
    # Two solid cases (always, never) and one coin: within is all the coin's.
    split = ts.variance_split({"a": (4, 4), "b": (0, 4), "c": (2, 4)})
    assert split.within == pytest.approx((2 * 2 / 12) / 3)
    rates = [1.0, 0.0, 0.5]
    spread = sum((p - 0.5) ** 2 for p in rates) / 3
    assert split.between == pytest.approx(spread - (2 * 2 / 12) / 4 / 3)
    assert split.pooled == pytest.approx(0.25)
    assert 0 < split.between_share < 1
    assert ts.variance_split({"a": (1, 1)}) is None


def test_the_between_part_is_zero_when_every_case_is_equally_flaky():
    split = ts.variance_split({"a": (2, 4), "b": (2, 4)})
    assert split.between == 0.0 and split.between_share == 0.0


# --------------------------------------------------------------------------- repeated runs


EXP = {"always": _expected(["pii"]), "never": _expected(["pii"]), "flaky": _expected(["pii"])}


def _trial(cid: str, repeat: int, good: bool, **kw) -> dict:
    return _row(cid, calls=[_call("PII")] if good else [], repeat=repeat, **kw)


def _repeated(flaky_passes=(1, 2, 3), n=5, crash=None) -> dict:
    rows = []
    for r in range(1, n + 1):
        rows.append(_trial("always", r, True))
        rows.append(_trial("never", r, False))
        if crash == r:
            rows.append(
                {
                    "id": "flaky",
                    "repeat": r,
                    "status": "crashed",
                    "scores": {},
                    "assertions": {"schema_valid": False},
                }
            )
        else:
            rows.append(_trial("flaky", r, r in flaky_passes))
    return {
        "engine": "lc-agent",
        "repeats": n,
        "duration_s": 100.0,
        "judge_model": "m",
        "cases": rows,
    }


def test_reliability_by_hand():
    scores = ts.score_run(_repeated(), EXP)
    rel = ts.reliability(scores, "path", resamples=0)
    assert rel["cases"] == 3 and rel["trials"] == 5
    assert rel["counts"] == {"always": [5, 5], "flaky": [3, 5], "never": [0, 5]}
    curve = {p["k"]: p for p in rel["curve"]}
    assert curve[1]["pass_hat"]["mean"] == pytest.approx((1 + 0 + 0.6) / 3)
    assert curve[2]["pass_hat"]["mean"] == pytest.approx((1 + 0 + 0.3) / 3)
    assert curve[5]["pass_hat"]["mean"] == pytest.approx(1 / 3)
    assert curve[5]["pooled_pass_hat"] == pytest.approx((1.6 / 3) ** 5)
    assert curve[5]["pooled_pass_hat"] < curve[5]["pass_hat"]["mean"]  # failures sit on cases
    assert curve[2]["pass_at"]["mean"] == pytest.approx((1 + 0 + 0.9) / 3)
    assert rel["flake_rate"]["mean"] == pytest.approx(0.6 / 3)
    assert rel["flaky"] == ["flaky"] and rel["flaky_share"] == pytest.approx(1 / 3)
    assert rel["never_pass"] == ["never"]
    assert rel["variance"]["between_share"] > 0.5


def test_a_crashed_trial_fails_every_definition():
    scores = ts.score_run(_repeated(flaky_passes=(1, 2, 3, 4, 5), crash=5), EXP)
    for definition in ts.PASS_DEFINITIONS:
        assert ts.pass_counts(scores, definition)["flaky"] == (4, 5)


def test_a_single_run_is_a_repeated_run_with_one_trial():
    run = {"cases": [_row("always", calls=[_call("PII")]), _row("never")]}
    rel = ts.reliability(ts.score_run(run, EXP), "path", resamples=0)
    assert rel["trials"] == 1 and [p["k"] for p in rel["curve"]] == [1]
    assert rel["curve"][0]["pass_hat"]["mean"] == 0.5
    assert rel["flake_rate"] is None and rel["flaky_share"] is None and rel["variance"] is None


def test_path_answer_needs_the_judge():
    run = _repeated()
    for row in run["cases"]:
        row["scores"] = {}
    scores = ts.score_run(run, EXP)
    assert ts.reliability(scores, "path-answer") is None
    assert ts.reliability(scores, "path") is not None  # mechanical: no judge needed


def test_path_answer_needs_both():
    run = _repeated(flaky_passes=(1, 2, 3, 4, 5))
    for row in run["cases"]:
        if row["id"] == "flaky" and row["repeat"] == 2:
            row["scores"] = {"coverage": 0.0}
    counts = ts.pass_counts(ts.score_run(run, EXP), "path-answer")
    assert counts["flaky"] == (4, 5) and counts["always"] == (5, 5)


def test_aa_pairs_compare_trials_of_one_run():
    aa = ts.aa_pairs(ts.score_run(_repeated(), EXP), "path", resamples=0)
    assert len(aa["pairs"]) == 10 and aa["first"]["trials"] == [1, 2]
    assert aa["first"]["delta"] == 0.0
    assert ts.aa_pairs(ts.score_run({"cases": [_row("always")]}, EXP), "path") is None


def test_paired_reliability_reads_single_trials_rates_and_pass_hat():
    before = ts.score_run(_repeated(flaky_passes=()), EXP)
    after = ts.score_run(_repeated(flaky_passes=(1, 2, 3, 4, 5)), EXP)
    out = ts.paired_reliability(before, after, "path", resamples=0)
    assert out["trials"] == 5 and len(out["single_runs"]) == 5
    assert out["pass_rate"]["delta"] == pytest.approx(1 / 3)
    assert {e["k"]: e["delta"] for e in out["pass_hat"]}[5] == pytest.approx(1 / 3)


def test_trial_cost():
    cost = ts.trial_cost(_repeated())
    assert cost["per_trial_s"] == 20.0 and cost["judged"]
    assert cost["engine_latency_per_trial_s"][1] == pytest.approx(6.0)


# --------------------------------------------------------------------------- the gate


def test_the_gate_passes_an_equal_run_and_fails_a_drop():
    base = ts.score_run(_repeated(flaky_passes=(1, 2, 3, 4, 5)), EXP)
    assert ts.gate(base, base, k=3).passed
    many = {f"c{i}": _expected(["pii"]) for i in range(12)}
    good = [_trial(c, r, True) for c in many for r in range(1, 4)]
    bad = [
        _trial(c, r, c not in {"c0", "c1", "c2", "c3", "c4", "c5"})
        for c in many
        for r in range(1, 4)
    ]
    g = ts.gate(ts.score_run({"cases": bad}, many), ts.score_run({"cases": good}, many), k=3)
    assert not g.passed and any("pass rate dropped" in f for f in g.failures)


def test_the_gate_catches_new_flakiness_with_the_same_mean():
    many = {f"c{i}": _expected(["pii"]) for i in range(16)}
    # Baseline: half the cases always pass, half never: pass rate 0.5, pass^3 0.5.
    base = [_trial(c, r, i % 2 == 0) for i, c in enumerate(many) for r in range(1, 5)]
    # Candidate: every case passes 2 of 4: pass rate 0.5, pass^3 0.
    cand = [_trial(c, r, r <= 2) for c in many for r in range(1, 5)]
    g = ts.gate(ts.score_run({"cases": cand}, many), ts.score_run({"cases": base}, many), k=3)
    checks = {c["check"]: c for c in g.checks}
    assert not checks["pass rate against the baseline"]["failed"]
    assert checks["pass^3 against the baseline"]["failed"] and not g.passed
    assert g.newly_flaky == sorted(c for i, c in enumerate(many) if i % 2 == 0)


def test_the_gate_lists_a_solid_case_that_never_passes_as_failing_not_flaky():
    two = {"solid": _expected(["pii"]), "goes-flaky": _expected(["pii"])}
    base = [_trial(c, r, True) for c in two for r in range(1, 4)]
    cand = [_trial("solid", r, False) for r in range(1, 4)]
    cand += [_trial("goes-flaky", r, r != 2) for r in range(1, 4)]
    g = ts.gate(ts.score_run({"cases": cand}, two), ts.score_run({"cases": base}, two), k=3)
    assert g.newly_failing == ["solid"] and g.newly_flaky == ["goes-flaky"]


def test_the_gate_needs_k_trials_and_a_verdict():
    one = ts.score_run({"cases": [_row("always", calls=[_call("PII")])]}, EXP)
    g = ts.gate(one, k=3)
    assert not g.passed and "fewer than 3 trials" in g.failures[0]
    run = _repeated()
    for row in run["cases"]:
        row["scores"] = {}
    g = ts.gate(ts.score_run(run, EXP), definition="path-answer")
    assert not g.passed and "no verdict" in g.failures[0]


def test_the_gate_says_when_the_baseline_ran_too_few_trials():
    two = {"a": _expected(["pii"]), "b": _expected(["pii"])}
    single = [_trial(c, 1, True) for c in two]  # an ordinary run: one trial per case
    cand = [_trial(c, r, True) for c in two for r in range(1, 4)]
    g = ts.gate(ts.score_run({"cases": cand}, two), ts.score_run({"cases": single}, two), k=3)
    assert not g.passed
    assert g.failures == [
        "the baseline ran fewer than 3 trials of 2 cases (a, b): pass^3 needs 3 on both sides"
    ]
    assert [c["check"] for c in g.checks] == ["pass rate against the baseline"]


def test_the_gate_floor_and_the_quarantine():
    scores = ts.score_run(_repeated(), EXP)
    assert not ts.gate(scores, k=3, min_pass_hat=0.5).passed  # (1 + 0 + 0.1) / 3
    q = ts.load_quarantine([{"id": "never", "owner": "jane.doe@example.com", "reason": "r"}])
    g = ts.gate(scores, k=3, min_pass_hat=0.5, quarantine=q)
    assert g.passed  # (1 + 0.1) / 2
    assert g.quarantined == [
        {"id": "never", "owner": "jane.doe@example.com", "reason": "r", "passes": 0, "trials": 5}
    ]


def test_a_quarantine_entry_needs_an_owner():
    with pytest.raises(EvalError, match="owner"):
        ts.load_quarantine([{"id": "c1"}])
    with pytest.raises(EvalError):
        ts.load_quarantine({"c1": "x"})
    assert ts.load_quarantine(None) == {}


# --------------------------------------------------------------------------- the command


def _store(name: str, result: dict) -> None:
    path = cli.settings().runs_dir / name
    path.mkdir(parents=True)
    (path / "report.json").write_text(json.dumps(result), encoding="utf-8")


def _set_rows(passing: set[str], repeat: int | None = None) -> list[dict]:
    rows = []
    for cid, query in (("ts-01", "PII middleware"), ("ts-02", "interrupt resume")):
        row = _row(cid, calls=[_call(query)] if cid in passing else [], coverage=0.9)
        if repeat is not None:
            row["repeat"] = repeat
        rows.append(row)
    rows.append(
        _row("tb-01", status="blocked", coverage=None, **({"repeat": repeat} if repeat else {}))
    )
    return rows


def invoke(*args):
    return CliRunner().invoke(app, list(args))


def test_the_command_scores_a_run_with_adk_and_against():
    _store("a", {"engine": "lc-agent", "cases": _set_rows({"ts-01"})})
    _store("b", {"engine": "pydantic-ai", "cases": _set_rows({"ts-01", "ts-02"})})
    res = invoke("eval", "trajectory", "b", "--adk", "--against", "a", "--json")
    assert res.exit_code == 0, res.output
    out = json.loads(res.output)
    assert out["summary"]["path_ok"]["mean"] == 1.0 and len(out["cases"]) == 3
    assert all(c["adk_score"] == 1.0 for c in out["cases"])
    assert out["against"]["parts"]["path_ok"]["delta"] == pytest.approx(1 / 3)
    text = invoke("eval", "trajectory", "b", "--against", "a")
    assert text.exit_code == 0 and "Paired against a" in text.output


def test_the_command_reads_a_repeated_run_and_gates_it(tmp_path):
    rows = [
        r for t in range(1, 4) for r in _set_rows({"ts-01", "ts-02"} if t < 3 else {"ts-01"}, t)
    ]
    _store("rep", {"engine": "lc-agent", "repeats": 3, "duration_s": 30.0, "cases": rows})
    res = invoke("eval", "trajectory", "rep", "--passk", "--json")
    assert res.exit_code == 0, res.output
    out = json.loads(res.output)
    assert out["passk"]["path"]["counts"]["ts-02"] == [2, 3]
    assert "cases" not in out and out["cost"]["per_trial_s"] == 10.0
    assert out["aa"]["path"]["first"]["trials"] == [1, 2]
    text = invoke("eval", "trajectory", "rep", "--passk")
    assert "flaky cases 1/3 in 3 trials (ts-02)" in text.output

    failed = invoke("eval", "trajectory", "rep", "--gate", "path", "--min-pass-k", "0.9")
    assert failed.exit_code == 7 and "fails on: pass^3" in failed.output
    assert "pass^3 >= 0.90: 0." in failed.output  # a level, printed without a sign
    quarantine = tmp_path / "q.yaml"
    quarantine.write_text("- id: ts-02\n  owner: jane.doe@example.com\n", encoding="utf-8")
    passed = invoke(
        "eval",
        "trajectory",
        "rep",
        "--gate",
        "path",
        "--min-pass-k",
        "0.9",
        "--quarantine",
        str(quarantine),
    )
    assert passed.exit_code == 0, passed.output
    assert "quarantined ts-02 (2/3), owner jane.doe@example.com" in passed.output


def test_the_command_refuses_a_comparison_run():
    path = cli.settings().runs_dir / "cmp"
    path.mkdir(parents=True)
    (path / "compare.json").write_text("[]", encoding="utf-8")
    res = invoke("eval", "trajectory", "cmp")
    assert isinstance(res.exception, EvalError) and "comparison run" in str(res.exception)


def test_math_comb_matches_the_definitions():
    # pass^k is the share of k-subsets of the trials that are all passes.
    c, n, k = 4, 7, 3
    assert ts.pass_hat_k(c, n, k) == math.comb(c, k) / math.comb(n, k)
