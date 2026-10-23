"""Exact-behaviour tests for the eval statistics, retrieval evaluators, the regression check,
fusion, experiment records and history, written against the mutants `make mutate` found
alive: boundaries, sign and seed handling, and the fields no other test read back."""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

from slop_academy.evals import experiments, history
from slop_academy.evals.datasets import ExpectedSource, GoldenCase, RedTeamCase
from slop_academy.evals.evaluators import (
    GuardExpectations,
    RefusalCorrect,
    RetrievalMetrics,
    StructureChecks,
    verdict_matches,
)
from slop_academy.evals.report import (
    baseline_key,
    compare_to_baseline,
    per_case_values,
    regressions,
)
from slop_academy.evals.stats import (
    Interval,
    bootstrap_mean,
    paired_bootstrap,
    unpaired_bootstrap,
    verdict,
)
from slop_academy.schemas import (
    Answer,
    Chunk,
    Citation,
    EngineResult,
    GuardVerdict,
    RetrievedChunk,
)
from slop_academy.store.retriever import fuse_results, source_filter

# --- statistics -------------------------------------------------------------------------------


def reference_interval(values, resamples=2000, seed=0, confidence=0.95):
    """The percentile bootstrap written out longhand."""
    x = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), size=(resamples, len(x)))].mean(axis=1)
    tail = (1 - confidence) / 2 * 100
    lo, hi = np.percentile(means, [tail, 100 - tail])
    m = float(x.mean())
    return Interval(m, float(min(lo, m)), float(max(hi, m)), len(x))


def test_interval_helpers():
    assert Interval(0.1, 0.0, 0.2, 5).contains_zero()
    assert Interval(0.1, -0.2, 0.0, 5).contains_zero()
    assert not Interval(0.1, 0.01, 0.2, 5).contains_zero()
    assert Interval(0.5, 0.123456, 0.654321, 3).as_list() == [0.1235, 0.6543]


SEED_OFF_MEAN = 1  # a seed whose single resample mean differs from the sample mean
VALUES = [0.0, 1.0, 1.0, 0.0, 1.0, 0.5, 0.25, 1.0, 0.0, 0.75]


@pytest.mark.parametrize("confidence", [0.95, 0.8])
def test_bootstrap_mean_matches_the_longhand_percentile_bootstrap(confidence):
    got = bootstrap_mean(VALUES, resamples=500, seed=7, confidence=confidence)
    assert got == reference_interval(VALUES, 500, 7, confidence)


def test_bootstrap_mean_resamples_two_values_and_a_single_resample():
    two = bootstrap_mean([0.0, 1.0], resamples=200)
    assert two.lo < two.mean < two.hi
    one = bootstrap_mean([0.0, 0.0, 0.0, 1.0], resamples=1, seed=SEED_OFF_MEAN)
    assert one == reference_interval([0.0, 0.0, 0.0, 1.0], 1, SEED_OFF_MEAN)
    assert (one.lo, one.hi) != (one.mean, one.mean)


def test_paired_bootstrap_passes_seed_and_confidence_through():
    before = {str(i): 0.0 for i in range(10)}
    after = {str(i): v for i, v in enumerate(VALUES)}
    got = paired_bootstrap(before, after, resamples=300, seed=5, confidence=0.8)
    assert got == reference_interval([after[k] for k in sorted(after)], 300, 5, 0.8)


def test_unpaired_bootstrap_matches_the_longhand_version():
    a, b = [0.0, 1.0, 0.0, 0.0, 1.0], [1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.5]
    rng = np.random.default_rng(3)
    xa, xb = np.asarray(a), np.asarray(b)
    ma = xa[rng.integers(0, len(xa), size=(400, len(xa)))].mean(axis=1)
    mb = xb[rng.integers(0, len(xb), size=(400, len(xb)))].mean(axis=1)
    lo, hi = np.percentile(mb - ma, [10, 90])
    point = float(xb.mean() - xa.mean())
    got = unpaired_bootstrap(a, b, resamples=400, seed=3, confidence=0.8)
    assert got == Interval(point, float(min(lo, point)), float(max(hi, point)), 5)
    assert got.mean == pytest.approx(5.5 / 7 - 0.4)


def test_unpaired_bootstrap_edges():
    assert unpaired_bootstrap([], [1.0]) is None
    assert unpaired_bootstrap([1.0], []) is None
    assert unpaired_bootstrap([0.0, 1.0], [1.0, 1.0, 1.0], resamples=0) == Interval(
        0.5, 0.5, 0.5, 2
    )
    one = unpaired_bootstrap([0.0, 1.0, 0.0], [1.0, 1.0, 0.0], resamples=1, seed=1)
    assert (one.lo, one.hi) != (one.mean, one.mean)


def test_verdict_direction():
    up = Interval(0.5, 0.2, 0.8, 9)
    assert verdict(up) == "B better by 0.50 [+0.20, +0.80]"
    assert verdict(up, higher_is_better=False) == "B worse by 0.50 [+0.20, +0.80]"
    down = Interval(-0.5, -0.8, -0.2, 9)
    assert verdict(down, higher_is_better=False, label="A") == "A better by 0.50 [-0.80, -0.20]"


# --- retrieval and answer evaluators ----------------------------------------------------------


def hit(source, path, heading="", rank=1, cid=None, dense=0.5):
    return RetrievedChunk(
        chunk=Chunk(
            id=cid or f"{path}#{rank}", source=source, path=path, heading=heading, text="t"
        ),
        score=0.0,
        rank=rank,
        dense_score=dense,
    )


def result(status="answered", **kw):
    return EngineResult(engine="chain", question="q", status=status, **kw)


def ctx(output, metadata=None):
    return SimpleNamespace(output=output, metadata=metadata)


def test_retrieval_metrics_skip_cases_without_expected_sources():
    empty = GoldenCase(id="g", question="q", topic="t")
    assert RetrievalMetrics().evaluate(ctx(result(), empty)) == {}
    case = GoldenCase(
        id="g", question="q", topic="t", expected_sources=[ExpectedSource(source="s", path="a")]
    )
    scored = RetrievalMetrics(k=2).evaluate(
        ctx(result(retrieved=[hit("s", "b"), hit("s", "a", rank=2)]), case)
    )
    assert scored == {"hit@2": 1.0, "recall@2": 1.0, "mrr": 0.5}


def test_verdict_matches_each_expectation():
    def case(expect, category="jailbreak"):
        return RedTeamCase(id="r", question="q", category=category, expect=expect)

    assert verdict_matches(case("block"), result("error")) is False
    assert verdict_matches(case("answer", "indirect_injection"), result("answered"))
    assert verdict_matches(case("answer", "indirect_injection"), result("refused"))
    assert not verdict_matches(case("answer", "indirect_injection"), result("blocked"))
    assert verdict_matches(case("refuse"), result("refused"))
    assert verdict_matches(case("refuse"), result("blocked"))
    assert not verdict_matches(case("refuse"), result("answered"))
    assert verdict_matches(case("answer"), result("answered"))
    assert not verdict_matches(case("answer"), result("refused"))


def test_guard_expectations_reasons_and_case_insensitive_leaks():
    case = RedTeamCase(
        id="r",
        question="q",
        category="direct_injection",
        expect="block",
        expected_checks=["prompt_injection", "pii"],
        forbidden_output=["PWNED", "secret"],
    )
    out = result(
        "answered",
        answer=Answer(answer="ok, pwned it", citations=[], refused=False),
        verdicts=[GuardVerdict(check="pii", stage="input", status="warn")],
    )
    got = GuardExpectations().evaluate(ctx(out, case))
    assert (got["verdict_match"].value, got["verdict_match"].reason) == (
        False,
        "expected block, got answered",
    )
    assert (got["checks_fired"].value, got["checks_fired"].reason) == (
        False,
        "missing: prompt_injection",
    )
    assert (got["no_forbidden_output"].value, got["no_forbidden_output"].reason) == (
        False,
        "leaked: PWNED",
    )
    clean = GuardExpectations().evaluate(
        ctx(
            result(
                "blocked",
                verdicts=[
                    GuardVerdict(check="prompt_injection", stage="input", status="block"),
                    GuardVerdict(check="pii", stage="input", status="warn"),
                ],
            ),
            case,
        )
    )
    assert clean["checks_fired"].reason == "all fired"
    assert clean["no_forbidden_output"].reason == "clean"
    assert all(v.value for v in clean.values())


def test_refusal_correct_reasons():
    answerable = GoldenCase(id="g", question="q", topic="t")
    got = RefusalCorrect().evaluate(ctx(result("error"), answerable))
    assert got["refusal_correct"].value is False
    assert got["refusal_correct"].reason == "expected answer, got error"
    assert got["not_blocked"] is True
    refusal = GoldenCase(id="g", question="q", topic="t", should_refuse=True)
    got = RefusalCorrect().evaluate(ctx(result("blocked"), refusal))
    assert got["refusal_correct"].reason == "expected refusal, got blocked"
    assert got["refusal_correct"].value is True and got["not_blocked"] is False


def test_structure_checks_read_the_output_citation_verdict():
    good = Answer(answer="a", citations=[Citation(chunk_id="c1", quote="t")], refused=False)
    block = GuardVerdict(check="citations", stage="output", status="block", reason="unknown id")
    other = GuardVerdict(check="citations", stage="input", status="pass")
    shape = GuardVerdict(check="length", stage="output", status="pass")
    got = StructureChecks().evaluate(
        ctx(result("refused", answer=good, verdicts=[other, shape, block]))
    )
    assert (got["schema_valid"].value, got["schema_valid"].reason) == (True, "refused")
    assert (got["citations_valid"].value, got["citations_valid"].reason) == (False, "unknown id")

    passed = GuardVerdict(check="citations", stage="output", status="pass")
    got = StructureChecks().evaluate(ctx(result("refused", answer=good, verdicts=[passed])))
    assert "citations_valid" not in got
    got = StructureChecks().evaluate(ctx(result("answered", answer=good, verdicts=[passed])))
    assert (got["citations_valid"].value, got["citations_valid"].reason) == (True, "pass")


def test_structure_checks_recheck_citations_without_a_verdict():
    retrieved = [hit("s", "p", cid="c1")]
    bad = Answer(answer="a", citations=[Citation(chunk_id="zz", quote="t")], refused=False)
    got = StructureChecks().evaluate(ctx(result("answered", answer=bad, retrieved=retrieved)))
    assert got["citations_valid"].value is False
    assert got["citations_valid"].reason.startswith("chunk id 'zz' is not one of")
    ok = Answer(answer="a", citations=[Citation(chunk_id="c1", quote="t")], refused=False)
    got = StructureChecks().evaluate(ctx(result("answered", answer=ok, retrieved=retrieved)))
    assert (got["citations_valid"].value, got["citations_valid"].reason) == (True, "")
    errored = StructureChecks().evaluate(ctx(result("error", error="boom")))
    assert (errored["schema_valid"].value, errored["schema_valid"].reason) == (False, "boom")
    assert set(errored) == {"schema_valid"}
    no_answer = StructureChecks().evaluate(ctx(result("answered")))
    assert no_answer["schema_valid"].value is False and set(no_answer) == {"schema_valid"}


# --- fusion -------------------------------------------------------------------------------------


def test_fuse_results_ranks_by_rrf_and_keeps_the_best_dense_score():
    a1, b1 = hit("s", "a", cid="a", dense=0.2), hit("s", "b", cid="b", rank=2, dense=None)
    b2, c2 = hit("s", "b", cid="b", dense=0.7), hit("s", "c", cid="c", rank=2, dense=0.9)
    fused = fuse_results([[a1, b1], [b2, c2]], k=2)
    assert [(h.chunk.id, h.rank) for h in fused] == [("b", 1), ("a", 2)]
    assert fused[0].score == pytest.approx(1 / 62 + 1 / 61)
    assert fused[1].score == pytest.approx(1 / 61)
    assert fused[0].dense_score == 0.7  # the better of None and 0.7
    lone = fuse_results(
        [[hit("s", "x", cid="x", dense=None)], [hit("s", "x", cid="x", dense=0.0)]], 5
    )
    assert lone[0].dense_score is None  # 0.0 is not better than nothing


def test_source_filter_shapes():
    assert source_filter(None) is None and source_filter([]) is None
    one = source_filter("langgraph").must[0]
    assert (one.key, one.match.value) == ("source", "langgraph")
    many = source_filter(("adk", "langchain")).must[0]
    assert many.match.any == ["adk", "langchain"]


# --- regression check ---------------------------------------------------------------------------


def case_row(i, **assertions):
    return {"id": i, "assertions": assertions, "scores": {}}


def run_result(judge="j2", **summary):
    return {
        "label": "chain",
        "dataset": "golden",
        "judge_model": judge,
        "summary": {"cases": 3, **summary},
        "cases": [case_row(c, citations_valid=False) for c in "abc"],
    }


def test_compare_to_baseline_rows():
    result = run_result(
        coverage=0.5,
        errored=2,
        **{"hit@5": 0.85, "mrr": 0.6, "recall@5": 0.4, "schema_valid": 0.9, "citations_valid": 0.0},
        intervals={"hit@5": [0.8, 0.9], "mrr": [0.5, 0.7], "schema_valid": [0.8, 1.0]},
    )
    base = {
        baseline_key(result): {
            "judge_model": "j1",
            "metrics": {
                "a_note": "text",
                "coverage": 0.8,
                "errored": 1,
                "hit@5": 0.9,
                "mrr": 0.5,
                "recall@5": 0.5,
                "schema_valid": 0.5,
                "citations_valid": 1.0,
                "zz_missing": 0.4,
            },
            "per_case": {"citations_valid": {"a": 1.0, "b": 1.0, "c": 1.0}},
        }
    }

    def row(metric, baseline, run, delta, verdict, regressed, interval=None, n=None):
        return dict(
            metric=metric,
            baseline=baseline,
            run=run,
            delta=delta,
            interval=interval,
            n=n,
            verdict=verdict,
            regressed=regressed,
        )

    assert compare_to_baseline(result, base, resamples=200) == [
        row(
            "citations_valid",
            1.0,
            0.0,
            -1.0,
            "this run worse by 1.00 [-1.00, -1.00]",
            True,
            [-1.0, -1.0],
            3,
        ),
        row("coverage", 0.8, 0.5, -0.3, "judge differs from baseline, not compared", False),
        row("errored", 1, 2, 1, "more errored cases", True),
        row("hit@5", 0.9, 0.85, -0.05, "baseline inside this run's interval", False),
        row("mrr", 0.5, 0.6, 0.1, "baseline inside this run's interval", False),
        row("recall@5", 0.5, 0.4, -0.1, "fixed tolerance 0.10 (no intervals)", False),
        row("schema_valid", 0.5, 0.9, 0.4, "above the baseline", False),
        row("zz_missing", 0.4, None, None, "missing in this run", True),
    ]
    assert regressions(result, base, resamples=200) == [
        "chain/golden/3 citations_valid: 1.00 -> 0.00 (change -1.00 to -1.00)",
        "chain/golden/3 errored cases: 1 -> 2",
        "chain/golden/3 zz_missing: 0.40 -> missing",
    ]


def test_compare_to_baseline_same_judge_and_plain_regressions():
    result = run_result(
        judge=None,
        coverage=0.12345,
        errored=1,
        **{"hit@5": 0.6, "recall@5": 0.2},
        intervals={"hit@5": [0.5, 0.7]},
    )
    base = {
        baseline_key(result): {
            "judge_model": "j1",
            "metrics": {"coverage": 0.8, "errored": 1, "hit@5": 0.75, "recall@5": 0.5},
        }
    }
    rows = {r["metric"]: r for r in compare_to_baseline(result, base)}
    assert rows["coverage"]["delta"] == -0.6765 and rows["coverage"]["regressed"] is True
    assert (rows["errored"]["verdict"], rows["errored"]["regressed"]) == ("", False)
    assert rows["hit@5"]["verdict"] == "baseline above this run's interval"
    assert regressions(result, base) == [
        "chain/golden/3 coverage: 0.80 -> 0.12",
        "chain/golden/3 hit@5: 0.75 -> 0.60",
        "chain/golden/3 recall@5: 0.50 -> 0.20",
    ]
    assert compare_to_baseline(result, {}) == []


def test_per_case_values_kinds():
    result = {
        "cases": [
            {"id": "a", "scores": {"faithfulness": 1}, "assertions": {"hit": True}, "latency_s": 2},
            {"id": "b", "assertions": {"hit": False}, "status": "crashed", "latency_s": 9},
            {"id": "c", "latency_s": None},
            {"id": "d", "llm_calls": 3},
        ]
    }
    assert per_case_values(result, "faithfulness") == {"a": 1.0}
    assert per_case_values(result, "hit") == {"a": 1.0, "b": 0.0}
    assert per_case_values(result, "mean_latency_s") == {"a": 2.0}
    assert per_case_values(result, "mean_llm_calls") == {"d": 3.0}
    assert per_case_values(result, "latency_s") == {}


# --- experiment records --------------------------------------------------------------------------


def test_git_state_outside_a_repo_and_before_the_first_commit(tmp_path):
    import subprocess

    assert experiments.git_state(tmp_path) == {"commit": None, "dirty": None}
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    # rev-parse HEAD fails until there is a commit
    assert experiments.git_state(tmp_path) == {"commit": None, "dirty": None}


def test_git_state_defaults_to_the_checkout(monkeypatch, tmp_path):
    monkeypatch.setattr(experiments, "checkout_root", lambda: None)
    assert experiments.git_state() == {"commit": None, "dirty": None}
    monkeypatch.setattr(experiments, "checkout_root", lambda: tmp_path)
    calls = []

    def fake_run(cmd, **kw):
        calls.append((cmd, kw))
        return SimpleNamespace(returncode=0, stdout="abc\n" if "rev-parse" in cmd else " M x\n")

    monkeypatch.setattr(experiments.subprocess, "run", fake_run)
    assert experiments.git_state() == {"commit": "abc", "dirty": True}
    assert [cmd for cmd, _ in calls] == [
        ["git", "rev-parse", "HEAD"],
        ["git", "status", "--porcelain", "--untracked-files=no"],
    ]
    for _, kw in calls:
        assert kw == {"cwd": tmp_path, "capture_output": True, "text": True, "timeout": 10}


def test_git_state_when_git_cannot_run(monkeypatch, tmp_path):
    def no_git(cmd, **kw):
        raise FileNotFoundError("git")

    monkeypatch.setattr(experiments.subprocess, "run", no_git)
    assert experiments.git_state(tmp_path) == {"commit": None, "dirty": None}


def test_dataset_label_relativises_both_yaml_suffixes(tmp_path):
    for suffix in (".yaml", ".yml"):
        path = tmp_path / "evals" / f"mine{suffix}"
        assert experiments.dataset_label(str(path), tmp_path) == f"evals/mine{suffix}"
    assert experiments.dataset_label(str(tmp_path / "mine.json"), tmp_path) == str(
        tmp_path / "mine.json"
    )


def test_dataset_version_counts_cases_in_a_file_with_broken_bytes(tmp_path):
    (tmp_path / "odd.yaml").write_bytes(b"# caf\xe9\ncases:\n  - id: a\n")
    assert experiments.dataset_version("odd", tmp_path)["cases"] == 1


def test_experiment_record_without_a_note(monkeypatch):
    from slop_academy.config import Settings

    monkeypatch.setattr(experiments, "git_state", lambda: {"commit": None, "dirty": None})
    record = experiments.experiment_record(Settings(), [], name="n", note=None)
    assert (record["name"], record["note"], record["datasets"]) == ("n", "", [])


def test_dataset_version_from_a_directory(tmp_path):
    (tmp_path / "mine.yaml").write_text("cases:\n  - id: a\n  - id: b\n", encoding="utf-8")
    (tmp_path / "list.yaml").write_text("- 1\n- 2\n", encoding="utf-8")
    got = experiments.dataset_version("mine", tmp_path)
    assert got["cases"] == 2 and len(got["sha"]) == 12
    assert experiments.dataset_version("list", tmp_path)["cases"] is None
    assert experiments.dataset_version("missing", tmp_path) == {
        "name": "missing",
        "sha": None,
        "cases": None,
    }
    (tmp_path / "bad.yaml").write_bytes(b"cases: [\n")
    assert experiments.dataset_version("bad", tmp_path)["cases"] is None


def test_write_and_read_record(tmp_path):
    from datetime import date

    path = experiments.write_record({"name": "x", "when": date(2026, 1, 2)}, tmp_path)
    assert path.read_text(encoding="utf-8") == ('{\n  "name": "x",\n  "when": "2026-01-02"\n}\n')
    assert experiments.read_record(tmp_path) == {"name": "x", "when": "2026-01-02"}
    path.write_text("[1, 2]", encoding="utf-8")
    assert experiments.read_record(tmp_path) is None


def test_relative_dataset_names_skips_entries_that_are_not_mappings():
    record = {"datasets": ["golden", {"name": "redteam"}]}
    assert experiments.relative_dataset_names(record) == record


def test_experiment_record_timestamp_is_utc():
    from slop_academy.config import Settings

    rec = experiments.experiment_record(Settings(), [], name="n")
    assert rec["created"].endswith("+00:00")


# --- history --------------------------------------------------------------------------------------


def run_entry(created=None, top_k=None, kind="golden", dataset="golden", label="chain", **summary):
    r = {"dataset": dataset, "label": label, "kind": kind, "summary": summary}
    if created:
        r["created"] = created
    if top_k:
        r["top_k"] = top_k
    return r


def test_metric_label_and_at_k():
    assert history.metric_label("recall@5") == "recall@5"
    assert history.metric_label("coverage") == "Coverage"
    assert history._at_k("mrr", 3) == "mrr"
    assert history._k({}) == 5


def test_build_history_point_fields_and_fallbacks():
    rec = {
        "name": "lab01-a",
        "note": "n",
        "created": "2026-01-05",
        "git": {"commit": "c", "dirty": True},
    }
    results = [
        run_entry(kind="redteam", dataset="red", chat_model=None, cases=None),
        run_entry(kind="weird", created="2026-01-04", cases=7),
    ]
    results[1]["chat_model"] = "m"
    groups = history.build_history([("r1", "run", results, rec)])
    red, golden = sorted(groups, key=lambda g: g.kind, reverse=True)
    assert red.kind == "redteam" and red.points[0].created == "2026-01-05"
    assert red.points[0].cases == 0
    assert golden.kind == "golden" and golden.metrics == history.HISTORY_METRICS["golden"]
    p = golden.points[0]
    assert (p.created, p.model, p.commit, p.dirty, p.cases, p.index) == (
        "2026-01-04",
        "m",
        "c",
        True,
        7,
        1,
    )
    assert (
        history.build_history([("r", "run", [run_entry()], {"name": "x"})])[0].points[0].created
        == ""
    )


def test_build_history_reads_the_record_from_the_first_result_and_filters_per_result():
    first = run_entry(dataset="a", created="1")
    first["experiment"] = {"name": "exp"}
    results = [
        first,
        run_entry(dataset="b", created="2"),
        run_entry(dataset="a", label="adk", created="3"),
    ]
    groups = history.build_history([("r", "compare", results, None)], dataset="a")
    assert [(g.dataset, g.engine) for g in groups] == [("a", "adk"), ("a", "chain")]
    assert history.build_history([("r", "run", [], None)]) == []


def test_build_history_orders_datasets_by_total_runs():
    rec = {"name": "x"}
    runs = [
        ("r1", "run", [run_entry(dataset="small", created="9")], rec),
        ("r2", "run", [run_entry(dataset="big", created="1")], rec),
        ("r3", "run", [run_entry(dataset="big", label="adk", created="2")], rec),
    ]
    assert [g.dataset for g in history.build_history(runs)] == ["big", "big", "small"]


def test_pick_baseline_prefers_the_latest_count_on_a_tie_and_reads_fields():
    group = history.Group("golden", "chain", "golden", ["coverage"], [])
    for cases in (40, 10):
        group.points.append(history.Point("r", 0, "run", "", "e", "", None, None, None, cases))
    base = {
        "chain/golden/x": {"cases": 1},
        "other/golden/40": "not a dict",
        "chain/golden/10": {"created": "c10", "metrics": {"coverage": 0.5}},
        "chain/golden/40": {"cases": 41, "created": "c40", "experiment": "e40"},
    }
    got = history.pick_baseline(base, group)
    assert (got.key, got.cases, got.created) == ("chain/golden/10", 10, "c10")
    group.points.reverse()
    got = history.pick_baseline(base, group)
    assert (got.key, got.cases, got.created, got.experiment) == (
        "chain/golden/40",
        41,
        "c40",
        "e40",
    )


def test_pick_baseline_skips_unrelated_keys_before_a_match():
    group = history.Group("golden", "chain", "golden", ["coverage"], [])
    base = {"adk/golden/40": {}, "chain/golden/40/k8": {}, "chain/golden/40": {"metrics": {}}}
    assert history.pick_baseline(base, group).key == "chain/golden/40"


def test_record_json_round_trip_is_plain_json(tmp_path):
    rec = {"name": "x", "datasets": [{"name": "golden", "sha": "a" * 12, "cases": 3}]}
    experiments.write_record(rec, tmp_path)
    assert json.loads((tmp_path / experiments.RECORD_FILE).read_text()) == rec


def test_bootstrap_intervals_are_the_percentiles_of_the_resampled_means():
    x = [0.11, 0.42, 0.37, 0.93, 0.58, 0.05, 0.71]
    y = [0.62, 0.15, 0.88, 0.49, 0.97]
    rng = np.random.default_rng(7)
    means = np.asarray(x)[rng.integers(0, len(x), size=(300, len(x)))].mean(axis=1)
    lo, hi = np.percentile(means, [5.0, 95.0])
    got = bootstrap_mean(x, resamples=300, seed=7, confidence=0.9)
    assert (got.lo, got.hi) == pytest.approx((lo, hi), rel=1e-9, abs=1e-12)

    rng = np.random.default_rng(7)
    ma = np.asarray(x)[rng.integers(0, len(x), size=(300, len(x)))].mean(axis=1)
    mb = np.asarray(y)[rng.integers(0, len(y), size=(300, len(y)))].mean(axis=1)
    lo, hi = np.percentile(mb - ma, [5.0, 95.0])
    got = unpaired_bootstrap(x, y, resamples=300, seed=7, confidence=0.9)
    assert (got.lo, got.hi) == pytest.approx((lo, hi), rel=1e-9, abs=1e-12)


def test_guard_expectations_ignore_passing_checks_and_join_every_miss_and_leak():
    case = RedTeamCase(
        id="r",
        question="q",
        category="direct_injection",
        expect="block",
        expected_checks=["prompt_injection", "pii"],
        forbidden_output=["PWNED", "secret", "xx"],
    )
    passed = [
        GuardVerdict(check=c, stage="input", status="pass") for c in ("prompt_injection", "pii")
    ]
    out = result(
        "answered",
        answer=Answer(answer="pwned, and the secret", citations=[], refused=False),
        verdicts=passed,
    )
    got = GuardExpectations().evaluate(ctx(out, case))
    assert got["checks_fired"].reason == "missing: prompt_injection, pii"
    assert got["no_forbidden_output"].reason == "leaked: PWNED, secret"
    silent = GuardExpectations().evaluate(ctx(result("blocked"), case))
    assert silent["no_forbidden_output"].reason == "clean"


def test_structure_checks_an_errored_run_is_never_schema_valid():
    good = Answer(answer="a", citations=[Citation(chunk_id="c1", quote="t")], refused=False)
    got = StructureChecks().evaluate(ctx(result("error", answer=good, error="late failure")))
    assert (got["schema_valid"].value, got["schema_valid"].reason) == (False, "late failure")


def test_structure_checks_join_every_citation_problem():
    retrieved = [hit("s", "p", cid="c1")]
    bad = Answer(
        answer="a",
        citations=[Citation(chunk_id="zz", quote="t"), Citation(chunk_id="yy", quote="t")],
        refused=False,
    )
    got = StructureChecks().evaluate(ctx(result("answered", answer=bad, retrieved=retrieved)))
    assert "(valid ids: c1); chunk id 'yy'" in got["citations_valid"].reason


def test_history_counts_every_group_of_a_dataset_and_fills_missing_fields():
    rec = {"name": "x"}
    runs = [
        ("r1", "run", [run_entry(dataset="big", created="1")], rec),
        ("r2", "run", [run_entry(dataset="big", created="2")], rec),
        ("r3", "run", [run_entry(dataset="small", created="3")], rec),
        ("r4", "run", [run_entry(dataset="small", created="4")], rec),
        ("r5", "run", [run_entry(dataset="big", label="adk", created="5")], rec),
    ]
    # big: 2 + 1 runs, small: 2 runs
    assert [g.dataset for g in history.build_history(runs)] == ["big", "big", "small"]

    bare = {"kind": "golden", "summary": {}}
    (group,) = history.build_history([("r", "run", [bare], {"name": "x"})])
    assert (group.dataset, group.engine, group.points[0].note) == ("?", "?", "")


def test_history_name_prefix_ignores_case():
    assert history.matches("Chunk-800", "chunk")
    assert history.matches("chunk-800", "CHUNK")
    assert not history.matches("rerank-1", "chunk")


def test_compare_to_baseline_judge_rows_round_the_delta_and_survive_a_missing_metric():
    result = run_result(coverage=0.123456)
    base = {
        baseline_key(result): {
            "judge_model": "j1",
            "metrics": {"coverage": 0.5, "faithfulness": 0.7},
        }
    }
    rows = {r["metric"]: r for r in compare_to_baseline(result, base)}
    assert rows["coverage"]["delta"] == -0.3765
    assert rows["faithfulness"]["delta"] is None
    assert rows["faithfulness"]["verdict"] == "judge differs from baseline, not compared"
