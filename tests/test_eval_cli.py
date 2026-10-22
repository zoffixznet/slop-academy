"""`slop eval run` and `slop compare` around the baseline: what --check does when nothing
matches, and what --save-baseline refuses to record. The runs themselves are faked."""

from __future__ import annotations

import contextlib
import json
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

import slop_academy.evals.report as report
from slop_academy.cli import app


def _result(cases=2, judge_error=False, dataset="golden", kind="golden"):
    rows = [
        {"id": f"c{i}", "status": "answered", "answer": {}, "scores": {"hit@5": 1.0}}
        for i in range(cases)
    ]
    if judge_error:
        for r in rows:
            r["judge_error"] = "judge m: bad key"
    return {
        "label": "chain",
        "engine": "chain",
        "dataset": dataset,
        "kind": kind,
        "chat_model": "ollama:m",
        "judge_model": None,
        "created": "t",
        "summary": {"cases": cases, "hit@5": 1.0},
        "cases": rows,
    }


@pytest.fixture
def fake_eval(monkeypatch, tmp_path):
    """Stand-ins for the runtime, the run and the report writers; returns the call log."""
    calls: dict = {"run_eval": [], "result": _result()}

    @contextlib.contextmanager
    def build_runtime(s):
        yield SimpleNamespace(store=SimpleNamespace(require=lambda: None))

    def run_eval(rt, engine, dataset, **kw):
        calls["run_eval"].append({"engine": engine, "dataset": dataset, **kw})
        result = {**calls["result"], "dataset": dataset}
        if dataset.startswith("redteam"):  # never judged, as in the real runner
            rows = [{k: v for k, v in r.items() if k != "judge_error"} for r in result["cases"]]
            result.update(kind="redteam", cases=rows)
        return result

    monkeypatch.setattr("slop_academy.runtime.build_runtime", build_runtime)
    monkeypatch.setattr("slop_academy.evals.runner.run_eval", run_eval)
    monkeypatch.setattr("slop_academy.evals.runner.write_run", lambda *a, **k: tmp_path)

    def write_compare(results, runs_dir, experiment=None):
        calls["record"] = experiment
        return tmp_path

    monkeypatch.setattr("slop_academy.evals.runner.write_compare", write_compare)
    monkeypatch.setattr(
        "slop_academy.ollama_api.OllamaClient.unload",
        lambda self, tag: calls.setdefault("unloaded", []).append(tag),
    )
    monkeypatch.setattr(report, "summary_table", lambda results: "")
    monkeypatch.setattr("slop_academy.cli.vram_preflight", lambda *a, **k: None)
    monkeypatch.setattr(report, "BASELINE_PATH", tmp_path / "baseline.json")
    return calls


def test_check_without_a_matching_baseline_entry_fails(fake_eval):
    res = CliRunner().invoke(app, ["eval", "run", "--check", "--no-judge"])
    assert res.exit_code == 7
    assert "no baseline entry for chain/golden/2" in res.stderr

    report.update_baseline([fake_eval["result"]])
    assert CliRunner().invoke(app, ["eval", "run", "--check", "--no-judge"]).exit_code == 0


def test_check_with_save_baseline_records_a_new_key_instead_of_failing(fake_eval):
    flags = ["--check", "--save-baseline", "--no-judge"]
    res = CliRunner().invoke(app, ["eval", "run", *flags])
    assert res.exit_code == 0, res.output
    assert "compared nothing" not in res.stderr
    assert "chain/golden/2" in json.loads(report.BASELINE_PATH.read_text())
    assert CliRunner().invoke(app, ["eval", "run", *flags]).exit_code == 0


def test_save_baseline_refuses_a_run_the_judge_never_scored(fake_eval):
    fake_eval["result"] = _result(judge_error=True)
    res = CliRunner().invoke(app, ["eval", "run", "--save-baseline"])
    assert res.exit_code == 6
    assert "baseline was not updated" in res.stderr
    assert not report.BASELINE_PATH.exists()

    res = CliRunner().invoke(app, ["compare", "-e", "chain", "-d", "golden", "--save-baseline"])
    assert res.exit_code == 6 and not report.BASELINE_PATH.exists()

    # The default datasets add red-team rows, which the judge never sees: still fatal.
    res = CliRunner().invoke(app, ["compare", "-e", "chain", "--save-baseline"])
    assert res.exit_code == 6 and not report.BASELINE_PATH.exists()
    assert "judge failed on 2 of 2 answered cases" in res.stderr

    fake_eval["result"] = _result()
    res = CliRunner().invoke(app, ["eval", "run", "--save-baseline"])
    assert res.exit_code == 0
    assert "chain/golden/2" in json.loads(report.BASELINE_PATH.read_text())


def test_compare_unloads_each_model_and_records_the_ones_that_ran(fake_eval):
    two_models = ["--model", "ollama:small-tag", "--model", "ollama:big-tag"]
    res = CliRunner().invoke(app, ["compare", "-e", "chain", "-d", "golden", *two_models])
    assert res.exit_code == 0, res.output
    assert fake_eval["unloaded"] == ["small-tag"]  # the last one is left to the keep-alive
    settings = fake_eval["record"]["settings"]
    assert settings["chat_model"] == ["ollama:small-tag", "ollama:big-tag"]
    assert settings["judge_model"] == "ollama:slop-qwen3-4b-instruct"

    res = CliRunner().invoke(
        app, ["compare", "-e", "chain", "-d", "golden", "--no-judge", "--model", "ollama:x"]
    )
    assert fake_eval["record"]["settings"]["chat_model"] == "ollama:x"


def test_compare_runs_every_red_team_case_without_a_judge(fake_eval):
    res = CliRunner().invoke(app, ["compare", "-e", "chain", "-d", "redteam-v2", "-n", "5"])
    assert res.exit_code == 0, res.output
    [call] = fake_eval["run_eval"]
    assert call["limit"] is None and call["judge_model"] is None
