"""Re-judging an existing run, pairwise judging in both orders, and rater agreement."""

import copy
import json

import pytest
import yaml
from pydantic_ai.messages import ModelResponse, ToolCallPart
from pydantic_ai.models.function import FunctionModel
from pydantic_ai.models.test import TestModel
from typer.testing import CliRunner

from fakes import FakeStructuredChat, ai, answer_json
from slop_academy.cli import app
from slop_academy.errors import EvalError
from slop_academy.evals.judge import JudgeVerdict, coverage_marks, verdict_scores
from slop_academy.evals.rejudge import (
    agreement,
    golden_cases,
    judge_marks,
    load_hand_labels,
    pairwise,
    pairwise_summary,
    rejudge,
    render_agreement,
    render_pairwise,
)
from slop_academy.evals.report import diff_results, render_run
from slop_academy.evals.runner import run_eval
from test_evals import Q1, golden

POINTS = ["interrupt pauses the graph", "resume with Command(resume=...)"]


def verdict(faithfulness, covered):
    return {
        "faithfulness": faithfulness,
        "faithfulness_reason": "because",
        "key_points": [{"point": p, "covered": c} for p, c in zip(POINTS, covered, strict=True)],
    }


def judged_run(runtime, tmp_path, judge_args, answer_text="An answer grounded in the docs."):
    """A chain run over the two-case golden set, judged by a TestModel with fixed args."""
    top = runtime.retriever.search(Q1)[0].chunk
    model = FakeStructuredChat(
        responses=[
            ai(answer_json(top, text=answer_text)),
            ai(answer_json(top, text="Not covered.", refused=True)),
        ]
    )
    dataset = golden(tmp_path)
    result = run_eval(
        runtime,
        "chain",
        dataset,
        judge_model=TestModel(custom_output_args=judge_args),
        engine_model=model,
    )
    result["experiment"] = {"datasets": [{"name": dataset}]}
    return result


def test_coverage_marks_round_trip_through_the_reason_string():
    points = ["a point; with a semicolon", "plain point", "missed: looks like a mark"]
    v = JudgeVerdict.model_validate(
        {
            "faithfulness": 3,
            "faithfulness_reason": "r",
            "key_points": [
                {"point": p, "covered": c} for p, c in zip(points, [True, False, True], strict=True)
            ],
        }
    )
    scored = verdict_scores(v, points)
    assert scored["faithfulness"].value == 0.5
    assert scored["coverage"].value == pytest.approx(2 / 3)
    assert coverage_marks(scored["coverage"].reason, points) == [True, False, True]
    assert coverage_marks("something else", points) is None
    assert coverage_marks("covered: plain point", points) is None  # not the first point
    assert coverage_marks(f"covered: {points[0]}; nonsense", points) is None
    assert coverage_marks("", []) == []
    # Two checks for three points: the score counted the third as missed, so do the marks.
    short = JudgeVerdict.model_validate({**v.model_dump(), "key_points": v.key_points[:2]})
    scored = verdict_scores(short, points)
    assert scored["coverage"].value == pytest.approx(1 / 3)
    assert coverage_marks(scored["coverage"].reason, points) == [True, False, False]


def test_rejudge_replaces_only_the_judge_columns(runtime, tmp_path):
    before = judged_run(runtime, tmp_path, verdict(5, [True, False]))
    after = rejudge(
        before,
        runtime,
        TestModel(custom_output_args=verdict(3, [True, True])),
        "test:second",
        source_run="run-a",
    )
    rows_a = {r["id"]: r for r in before["cases"]}
    rows_b = {r["id"]: r for r in after["cases"]}
    assert rows_b["lg-01"]["scores"]["faithfulness"] == 0.5
    assert rows_b["lg-01"]["scores"]["coverage"] == 1.0
    assert rows_b["lg-01"]["reasons"]["coverage"].startswith("covered: ")
    for key in (
        "status",
        "answer",
        "citations",
        "retrieved",
        "retrieved_ids",
        "latency_s",
        "llm_calls",
    ):
        assert rows_b["lg-01"][key] == rows_a["lg-01"][key]
    assert rows_b["lg-01"]["scores"]["hit@5"] == rows_a["lg-01"]["scores"]["hit@5"]
    assert rows_b["lg-01"]["assertions"] == rows_a["lg-01"]["assertions"]
    assert rows_b["ref-01"] == rows_a["ref-01"]  # a refusal is not judged, so nothing changes
    assert after["excerpts"] == {"stored": 1}
    assert after["judge_model"] == "test:second"
    assert after["rejudged_from"] == {
        "run": "run-a",
        "created": before["created"],
        "judge_model": before["judge_model"],
    }
    assert after["summary"]["coverage"] == 1.0 and before["summary"]["coverage"] == 0.5
    assert after["label"] == before["label"] and after["engine"] == before["engine"]

    diff = diff_results(before, after)
    moved = {m["metric"]: m["delta"] for m in diff["metrics"]}
    assert moved["coverage"] == pytest.approx(0.5) and moved["faithfulness"] == pytest.approx(-0.5)
    assert moved["hit@5"] == 0.0 and moved["mean_llm_calls"] == 0.0 and not diff["flips"]
    assert "answers from run `run-a`" in render_run(after)
    assert "1 stored" in render_run(after)


def test_rejudge_rebuilds_excerpts_by_retrieval_for_reports_without_chunk_ids(runtime, tmp_path):
    before = judged_run(runtime, tmp_path, verdict(5, [True, False]))
    for row in before["cases"]:
        row.pop("retrieved_ids", None)
    after = rejudge(before, runtime, TestModel(custom_output_args=verdict(4, [True, True])), "j")
    # The chain engine retrieved once with the question, so the fallback reproduces exactly
    # what it saw, and the stored locators confirm it.
    assert after["excerpts"] == {"retrieved": 1}
    assert {r["id"]: r for r in after["cases"]}["lg-01"]["scores"]["faithfulness"] == 0.75
    before["cases"][0]["retrieved"] = ["langgraph:somewhere-else.md"]
    moved = rejudge(before, runtime, TestModel(custom_output_args=verdict(4, [True, True])), "j")
    assert moved["excerpts"] == {"retrieved, differs": 1}


def test_rejudge_records_a_judge_failure_and_selects_cases(runtime, tmp_path):
    before = judged_run(runtime, tmp_path, verdict(5, [True, False]))

    def broken(messages, info):
        raise TimeoutError("judge took too long")

    after = rejudge(before, runtime, FunctionModel(broken, model_name="broken"), "test:broken")
    row = {r["id"]: r for r in after["cases"]}["lg-01"]
    assert "faithfulness" not in row["scores"] and "coverage" not in row["scores"]
    assert row["judge_error"].startswith("judge broken: ")
    assert row["status"] == "answered" and row["assertions"]["citations_valid"] is True
    assert after["summary"]["judge_errors"] == 1 and "coverage" not in after["summary"]

    only = rejudge(
        before,
        runtime,
        TestModel(custom_output_args=verdict(5, [True, True])),
        "j",
        case_ids=["ref-01"],
    )
    assert [r["id"] for r in only["cases"]] == ["ref-01"]
    with pytest.raises(EvalError):
        rejudge(before, runtime, TestModel(), "j", case_ids=["nope"])


def content_judge(prefer: str):
    """A pairwise judge that picks the answer containing `prefer`, whichever slot it is in."""

    def judge(messages, info):
        prompt = messages[-1].parts[-1].content
        a = prompt.split("Answer A:\n", 1)[1].split("\n\nAnswer B:\n", 1)[0]
        b = prompt.split("Answer B:\n", 1)[1].split("\n\nKey points:", 1)[0]
        winner = "A" if prefer in a else "B" if prefer in b else "tie"
        return ModelResponse(
            parts=[
                ToolCallPart(
                    info.output_tools[0].name, {"winner": winner, "reason": f"{winner} has it"}
                )
            ]
        )

    return FunctionModel(judge, model_name="content-judge")


def two_runs(runtime, tmp_path):
    a = judged_run(runtime, tmp_path, verdict(5, [True, False]), answer_text="A short answer.")
    b = judged_run(
        runtime, tmp_path, verdict(5, [True, True]), answer_text="A complete answer with Command."
    )
    return a, b


def test_pairwise_judges_both_orders_and_separates_consistency_from_position(runtime, tmp_path):
    a, b = two_runs(runtime, tmp_path)
    # A judge that reads the answers is consistent across the swap and agrees with the
    # absolute coverage (B covered more).
    out = pairwise(a, b, runtime, content_judge("complete"), "test:content")
    assert out["kind"] == "pairwise" and out["judge_model"] == "test:content"
    (pair,) = out["pairs"]
    assert pair["shown_ab"] == "b" and pair["shown_ba"] == "b" and pair["consistent"]
    assert pair["b_score"] == 1.0 and pair["coverage_a"] == 0.5 and pair["coverage_b"] == 1.0
    s = out["summary"]
    assert s["judged"] == 1 and s["b_wins"] == 1 and s["inconsistent"] == 0.0
    assert s["b_win_rate"] == 1.0 and s["agrees_with_absolute"] == {"agree": 1, "decided": 1}
    assert s["coverage_delta"] == pytest.approx(0.5)
    assert "| lg-01 | b | b | yes | 1.0 | 0.50 | 1.00 |" in render_pairwise(out)

    # A judge that always takes the first answer shown: a win each way, so inconsistent, and
    # the inconsistency is all first-position preference.
    first = pairwise(
        a, b, runtime, TestModel(custom_output_args={"winner": "A", "reason": "r"}), "t"
    )
    (pair,) = first["pairs"]
    assert pair["shown_ab"] == "a" and pair["shown_ba"] == "b" and not pair["consistent"]
    assert pair["b_score"] == 0.5
    s = first["summary"]
    assert s["inconsistent"] == 1.0 and s["prefers_first"] == 1 and s["prefers_second"] == 0
    assert s["a_wins"] == s["b_wins"] == s["ties"] == 0
    assert s["agrees_with_absolute"] == {"agree": 0, "decided": 0}

    tie = pairwise(
        a, b, runtime, TestModel(custom_output_args={"winner": "tie", "reason": "r"}), "t"
    )
    assert tie["summary"]["ties"] == 1 and tie["summary"]["b_win_rate"] == 0.5


def test_pairwise_needs_shared_answered_cases_and_keeps_judge_errors(runtime, tmp_path):
    a, b = two_runs(runtime, tmp_path)
    with pytest.raises(EvalError):
        pairwise(a, b, runtime, TestModel(), "t", case_ids=["ref-01"])  # refused on both sides
    other = copy.deepcopy(b)
    other["dataset"] = "elsewhere"
    with pytest.raises(EvalError):
        pairwise(a, other, runtime, TestModel(), "t")

    def broken(messages, info):
        raise ConnectionError("no route to host")

    out = pairwise(a, b, runtime, FunctionModel(broken, model_name="down"), "test:down")
    assert out["pairs"][0]["judge_error"].startswith("judge down: ")
    assert out["summary"]["judge_errors"] == 1 and out["summary"]["b_win_rate"] is None
    assert "## Judge errors" in render_pairwise(out)
    assert pairwise_summary([])["judged"] == 0


def test_agreement_between_a_judge_and_hand_labels(runtime, tmp_path):
    result = judged_run(runtime, tmp_path, verdict(5, [True, False]))
    cases = golden_cases(result)
    marks, faith = judge_marks(result, cases)
    assert marks == {"lg-01": [True, False]} and faith == {"lg-01": 1.0}

    labels = tmp_path / "hand-labels.yaml"
    labels.write_text(
        yaml.safe_dump({"labels": {"lg-01": {"faithfulness": 4, "covered": [1, 2], "points": 2}}})
    )
    hand = load_hand_labels(labels, cases)
    assert hand == ({"lg-01": [True, True]}, {"lg-01": 0.75})

    out = agreement((marks, faith), hand)
    assert out["cases"] == 1 and out["points"] == 2 and out["agreement"] == 0.5
    assert out["a_covered_b_missed"] == 0 and out["a_missed_b_covered"] == 1
    assert out["kappa"]["mean"] == 0.0  # one case: the raters' marks never line up beyond chance
    assert out["coverage_delta"]["mean"] == pytest.approx(0.5)
    assert out["faithfulness"]["exact"] == 0.0 and out["faithfulness"]["mae"]["mean"] == 0.25
    assert out["disagreements"] == [{"id": "lg-01", "point": 2, "a": "missed", "b": "covered"}]
    text = render_agreement(out, "run", "labels")
    assert "| lg-01 | 2 | missed | covered |" in text

    labels.write_text(
        yaml.safe_dump({"labels": {"lg-01": {"faithfulness": 4, "covered": [1], "points": 3}}})
    )
    with pytest.raises(EvalError):
        load_hand_labels(labels, cases)
    labels.write_text(yaml.safe_dump({"labels": {"nope": {"faithfulness": 4, "covered": [1]}}}))
    with pytest.raises(EvalError):
        load_hand_labels(labels, cases)


def test_agreement_kappa_matches_the_hand_computation():
    # Six key points over two cases: five agree; A marks four covered, B three.
    # po = 5/6, pe = (4*3 + 2*3)/36 = 1/2, kappa = (5/6 - 1/2) / (1/2) = 2/3.
    a = ({"c1": [True, True, False], "c2": [True, False, True]}, {"c1": 1.0, "c2": 0.5})
    b = ({"c1": [True, True, False], "c2": [True, False, False]}, {"c1": 1.0, "c2": 0.75})
    out = agreement(a, b, resamples=0)
    assert out["agreement"] == pytest.approx(5 / 6, abs=1e-4)
    assert out["kappa"]["mean"] == pytest.approx(2 / 3, abs=1e-4) and out["kappa"]["n"] == 2
    assert out["faithfulness"]["exact"] == 0.5
    assert out["faithfulness"]["delta"]["mean"] == pytest.approx(0.125)


def _write_report(runs_dir, name, result, record):
    out = runs_dir / name
    out.mkdir(parents=True)
    (out / "report.json").write_text(json.dumps({**result, "experiment": record}))
    (out / "experiment.json").write_text(json.dumps(record))


def test_agreement_command_over_runs_and_labels(runtime, tmp_path):
    a = judged_run(runtime, tmp_path, verdict(5, [True, False]))
    b = rejudge(a, runtime, TestModel(custom_output_args=verdict(4, [True, True])), "j")
    runs = tmp_path / "data" / "runs"
    record = {
        "name": "x",
        "note": "",
        "git": {},
        "settings": {},
        "datasets": a["experiment"]["datasets"],
    }
    _write_report(runs, "20260101-000000-chain-golden", a, record)
    _write_report(runs, "20260101-010000-chain-golden", b, record)
    labels = tmp_path / "labels.yaml"
    labels.write_text(yaml.safe_dump({"labels": {"lg-01": {"faithfulness": 5, "covered": [1]}}}))

    runner = CliRunner()
    out = runner.invoke(
        app,
        ["eval", "agreement", "20260101-000000-chain-golden", "20260101-010000-chain-golden"],
        standalone_mode=False,
    )
    assert out.exit_code == 0, out.output
    assert "plain agreement per key point | 0.50" in out.output
    payload = json.loads(
        runner.invoke(
            app,
            [
                "eval",
                "agreement",
                "20260101-000000-chain-golden",
                "--labels",
                str(labels),
                "--json",
            ],
        ).stdout
    )
    assert payload["agreement"] == 1.0 and payload["kappa"]["mean"] == 1.0
    both = runner.invoke(
        app,
        ["eval", "agreement", "20260101-000000-chain-golden", "x", "--labels", str(labels)],
        standalone_mode=False,
    )
    assert "not both" in str(both.exception)
    missing = runner.invoke(app, ["eval", "judge", "nope"], standalone_mode=False)
    assert "no eval run named" in str(missing.exception)
    missing = runner.invoke(app, ["eval", "pairwise", "nope", "nope2"], standalone_mode=False)
    assert "no eval run named" in str(missing.exception)
