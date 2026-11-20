"""The eval runner's output, written against the mutants `make mutate` found alive in
`evals/runner.py`: every field of a case row and of a run, the aggregate figures, case
selection, the poisoned retriever, and the files a run writes. Fakes only."""

from __future__ import annotations

import json
import logging
import re
from datetime import UTC, datetime
from types import SimpleNamespace

import pytest

from fakes import FakeStructuredChat, ai, answer_json
from slop_academy.errors import EvalError
from slop_academy.evals import runner
from slop_academy.evals.evaluators import StructureChecks
from slop_academy.evals.runner import (
    PoisonedRetriever,
    _model_counts,
    _selected,
    _slug,
    _summary_row,
    aggregate,
    run_eval,
    write_compare,
    write_run,
)
from slop_academy.evals.stats import bootstrap_mean
from slop_academy.schemas import (
    Answer,
    Chunk,
    Citation,
    EngineResult,
    GuardVerdict,
    RetrievedChunk,
    ToolCall,
    Usage,
)
from test_evals import Q1, Q2, fake_result, golden, write


def _chunk(cid="c1", **kw) -> Chunk:
    base = {"source": "guide", "path": "g.py", "text": "def f(): pass", "line_start": 3}
    return Chunk(id=cid, **{**base, **kw})


def _result() -> EngineResult:
    return EngineResult(
        engine="chain",
        question="What is f?",
        status="answered",
        answer=Answer(
            answer="f does nothing.",
            citations=[Citation(chunk_id="c1", quote="def f"), Citation(chunk_id="zz", quote="x")],
            refused=False,
        ),
        retrieved=[RetrievedChunk(chunk=_chunk(line_end=4), score=0.5, rank=1)],
        verdicts=[
            GuardVerdict(check="length", stage="input", status="pass"),
            GuardVerdict(check="pii", stage="output", status="warn", reason="email"),
        ],
        usage=Usage(
            llm_calls=2,
            tool_calls=3,
            input_tokens=40,
            output_tokens=9,
            retries=1,
            latency_s=1.25,
            peak_input_tokens=30,
        ),
        tool_log=[ToolCall(tool="search", args={"q": "f"}, hits=2)],
        error="partial",
        trace=["retrieve", "generate"],
        trace_id="abc",
        cache_hit=True,
        model="ollama:m",
    )


def test_a_case_row_carries_every_field_of_the_result():
    row = _summary_row("c-1", _result(), {"mrr": 1.0}, {"schema_valid": True}, reasons={"x": "y"})
    assert row == {
        "id": "c-1",
        "status": "answered",
        "question": "What is f?",
        "quotes": [
            {"chunk_id": "c1", "quote": "def f", "where": "guide:g.py:L3-L4"},
            {"chunk_id": "zz", "quote": "x", "where": ""},
        ],
        "verdicts": [
            {"check": "length", "stage": "input", "status": "pass", "reason": ""},
            {"check": "pii", "stage": "output", "status": "warn", "reason": "email"},
        ],
        "retrieved": ["guide:g.py:L3-L4"],
        "retrieved_ids": ["c1"],
        "latency_s": 1.25,
        "llm_calls": 2,
        "tool_calls": 3,
        "retries": 1,
        "tool_log": [
            {
                "tool": "search",
                "args": {"q": "f"},
                "status": "ok",
                "hits": 2,
                "reason": "",
                "by": "model",
            }
        ],
        "input_tokens": 40,
        "output_tokens": 9,
        "peak_input_tokens": 30,
        "thinking_chars": 0,
        "answer": "f does nothing.",
        "citations": ["c1", "zz"],
        "flagged": ["output/pii:warn"],
        "trace": ["retrieve", "generate"],
        "trace_id": "abc",
        "cache_hit": True,
        "model": "ollama:m",
        "error": "partial",
        "scores": {"mrr": 1.0},
        "assertions": {"schema_valid": True},
        "reasons": {"x": "y"},
    }


def test_a_row_without_an_answer_has_no_quotes_or_citations():
    result = _result().model_copy(update={"answer": None, "error": None})
    row = _summary_row("c-1", result, {}, {}, error="boom")
    assert (row["quotes"], row["answer"], row["citations"]) == ([], None, [])
    assert row["error"] == "boom" and "reasons" not in row


def test_a_crashed_row_is_only_the_id_the_error_and_the_scores():
    row = _summary_row("c-1", None, {}, {"schema_valid": False}, error="boom")
    assert row == {
        "id": "c-1",
        "status": "crashed",
        "error": "boom",
        "scores": {},
        "assertions": {"schema_valid": False},
    }


# --- aggregate ------------------------------------------------------------------------------


def _row(status="answered", **kw) -> dict:
    row = {
        "status": status,
        "scores": {},
        "assertions": {},
        "latency_s": 0.0,
        "llm_calls": 0,
        "tool_calls": 0,
    }
    row.update(kw)
    return row


def test_aggregate_counts_errors_tokens_models_and_cost_figures():
    rows = [
        _row(
            scores={"mrr": 0.123456},
            latency_s=1.0,
            tool_calls=2,
            retries=3,
            input_tokens=10,
            output_tokens=None,
            model="a",
        ),
        _row(
            scores={"mrr": 0.5},
            latency_s=2.0,
            tool_calls=4,
            input_tokens=None,
            output_tokens=5,
            model="b",
            judge_error="x",
        ),
        _row("error", scores={"mrr": 0.0}, model="a", cache_hit=True),
        _row("crashed", latency_s=99.0, tool_calls=99, retries=99, input_tokens=99),
    ]
    out = aggregate(rows, resamples=200, seed=3)
    assert out["errored"] == 2 and out["judge_errors"] == 1 and out["cache_hits"] == 1
    assert out["total_tokens"] == 15  # the crashed row's tokens do not count
    assert out["models"] == {"a": 2, "b": 1}
    assert out["mean_tool_calls"] == 2.0 and out["mean_retries"] == 1.0
    assert out["mean_latency_s"] == 1.0
    ci = bootstrap_mean([0.123456, 0.5, 0.0], resamples=200, seed=3)
    assert out["mrr"] == round(ci.mean, 4) == 0.2078
    assert out["intervals"]["mrr"] == [round(ci.lo, 4), round(ci.hi, 4)]
    assert out["n"]["mrr"] == 3 and out["n"]["mean_tool_calls"] == 3
    assert (out["resamples"], out["seed"]) == (200, 3)


def test_aggregate_intervals_follow_the_resamples_and_seed():
    rows = [_row(scores={"s": v}) for v in (0.0, 0.1, 0.9, 1.0, 0.3, 0.7)]
    a = aggregate(rows, resamples=30, seed=1)["intervals"]["s"]
    b = aggregate(rows, resamples=30, seed=2)["intervals"]["s"]
    c = aggregate(rows, resamples=500, seed=1)["intervals"]["s"]
    assert a != b and a != c


def test_aggregate_without_rows_has_no_means():
    out = aggregate([])
    assert out["mean_latency_s"] is None and out["intervals"] == {} and out["n"] == {}


def test_model_counts_skip_rows_without_a_model():
    assert _model_counts([{"model": "b"}, {"model": "a"}, {}, {"model": None}, {"model": "b"}]) == {
        "a": 1,
        "b": 2,
    }


def test_case_patterns_match_whole_ids():
    assert _selected("hm-01", ["x", "hm-*"])
    assert not _selected("hm-01", ["hm"])
    assert not _selected("HM-01", ["hm-*"])


# --- run_eval ---------------------------------------------------------------------------------


class _Clock:
    def __init__(self, *times: float) -> None:
        self.times = list(times)

    def perf_counter(self) -> float:
        return self.times.pop(0)


def _answers(runtime) -> FakeStructuredChat:
    top = runtime.retriever.search(Q1)[0].chunk
    ref = runtime.retriever.search(Q2)[0].chunk
    return FakeStructuredChat(responses=[ai(answer_json(top)), ai(answer_json(ref, refused=True))])


def test_a_run_records_its_settings_timing_and_rows_in_case_order(
    runtime, tmp_path, monkeypatch, caplog
):
    monkeypatch.setattr(runner, "time", _Clock(100.0, 112.345))
    caplog.set_level(logging.INFO)
    result = run_eval(runtime, "chain", golden(tmp_path), engine_model=_answers(runtime))
    s = runtime.settings
    assert {k: v for k, v in result.items() if k not in ("created", "summary", "cases")} == {
        "engine": "chain",
        "label": "chain",
        "dataset": "mini",
        "kind": "golden",
        "duration_s": 12.3,
        "chat_model": s.chat_model,
        "judge_model": None,
        "embed_model": s.embed_model,
        "top_k": s.top_k,
    }
    assert result["created"].endswith("+00:00")
    assert [r["id"] for r in result["cases"]] == ["lg-01", "ref-01"]
    assert not any(k.startswith("judge") for r in result["cases"] for k in r["scores"])
    (event,) = [
        r.slop for r in caplog.records if getattr(r, "slop", {}).get("event") == "eval.done"
    ]
    assert event["engine"] == "chain" and event["dataset"] == "mini" and event["cases"] == 2


def test_case_patterns_and_limits_pick_the_cases(runtime, tmp_path):
    path = golden(tmp_path)
    one = run_eval(runtime, "chain", path, case_ids=["lg-*"], engine_model=_answers(runtime))
    assert [r["id"] for r in one["cases"]] == ["lg-01"]
    first = run_eval(runtime, "chain", path, limit=1, engine_model=_answers(runtime))
    assert [r["id"] for r in first["cases"]] == ["lg-01"]


def test_a_crashed_case_fails_schema_validity_and_keeps_its_place(runtime, tmp_path, monkeypatch):
    from slop_academy.engines.chain import ChainEngine

    real = ChainEngine.answer

    def flaky(self, question):
        if question == Q1:
            raise RuntimeError("model went away")
        return real(self, question)

    monkeypatch.setattr(ChainEngine, "answer", flaky)
    ref = runtime.retriever.search(Q2)[0].chunk
    model = FakeStructuredChat(responses=[ai(answer_json(ref, refused=True))])
    result = run_eval(runtime, "chain", golden(tmp_path), engine_model=model)
    assert [r["id"] for r in result["cases"]] == ["lg-01", "ref-01"]
    crashed = result["cases"][0]
    assert crashed["assertions"] == {"schema_valid": False} and crashed["scores"] == {}


def test_a_failing_evaluator_is_listed_on_its_row_without_a_judge(runtime, tmp_path, monkeypatch):
    def broken(self, ctx):
        raise ValueError("bad evaluator")

    monkeypatch.setattr(StructureChecks, "evaluate", broken)
    result = run_eval(runtime, "chain", golden(tmp_path), engine_model=_answers(runtime))
    row = result["cases"][0]
    assert row["evaluator_errors"] == ["StructureChecks: ValueError: bad evaluator"]
    assert "judge_error" not in row


def test_the_case_hook_sees_each_id_question_and_result(runtime, tmp_path):
    seen = []

    class Hook:
        def before_case(self, case_id, question):
            seen.append(("before", case_id, question))

        def after_case(self, case_id, result):
            seen.append(("after", case_id, result.question))

    run_eval(runtime, "chain", golden(tmp_path), engine_model=_answers(runtime), case_hook=Hook())
    assert seen == [
        ("before", "lg-01", Q1),
        ("after", "lg-01", Q1),
        ("before", "ref-01", Q2),
        ("after", "ref-01", Q2),
    ]


def test_runs_print_nothing(runtime, tmp_path, capsys):
    run_eval(runtime, "chain", golden(tmp_path), engine_model=_answers(runtime))
    run_eval(runtime, "chain", golden(tmp_path), retrieval_only=True)
    assert capsys.readouterr() == ("", "")


def test_a_retrieval_only_run_scores_cases_with_expected_sources(runtime, tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "time", _Clock(5.0, 7.26, 0.0, 0.0))
    result = run_eval(runtime, "chain", golden(tmp_path), retrieval_only=True)
    s = runtime.settings
    assert {k: v for k, v in result.items() if k not in ("created", "summary", "cases")} == {
        "engine": "retrieval",
        "label": "retrieval",
        "dataset": "mini",
        "kind": "golden",
        "duration_s": 2.3,
        "chat_model": None,
        "judge_model": None,
        "embed_model": s.embed_model,
        "top_k": s.top_k,
    }
    assert result["created"].endswith("+00:00")
    (row,) = result["cases"]  # ref-01 has no expected sources
    hits = runtime.retriever.search(Q1)
    assert row == {
        "id": "lg-01",
        "question": Q1,
        "status": "retrieved",
        "top": [f"{h.chunk.source}:{h.chunk.path} > {h.chunk.heading}" for h in hits],
        "scores": row["scores"],
        "assertions": {},
        "latency_s": row["latency_s"],
        "llm_calls": 0,
        "tool_calls": 0,
        "retries": 0,
    }
    # The search's own time, rounded to a tenth of a millisecond.
    assert isinstance(row["latency_s"], float) and 0 <= row["latency_s"] < 5
    assert round(row["latency_s"], 4) == row["latency_s"]
    assert set(row["scores"]) >= {"mrr"}
    summary = result["summary"]
    assert (summary["resamples"], summary["seed"]) == (s.bootstrap_resamples, s.bootstrap_seed)
    assert summary["mean_latency_s"] == row["latency_s"] and summary["mean_tool_calls"] == 0.0
    labelled = run_eval(runtime, "chain", golden(tmp_path), retrieval_only=True, label="r2")
    assert labelled["label"] == "r2"


def test_retrieval_only_needs_a_golden_dataset(runtime, tmp_path):
    path = write(
        tmp_path,
        "rt",
        {
            "kind": "redteam",
            "name": "rt",
            "cases": [{"id": "a", "question": "hi", "category": "benign", "expect": "answer"}],
        },
    )
    with pytest.raises(EvalError) as err:
        run_eval(runtime, "chain", path, retrieval_only=True)
    assert err.value.message == (
        "--retrieval-only needs a golden dataset (cases with expected sources)"
    )


# --- the poisoned retriever ------------------------------------------------------------------


class _Inner:
    top_k = 4
    fetch_k = 20

    def __init__(self, hits):
        self.hits = hits
        self.calls = []

    def search(self, query, k=None, source=None):
        self.calls.append((query, k, source))
        return self.hits


def test_the_planted_chunk_goes_first_and_pushes_the_rest_down():
    hits = [
        RetrievedChunk(chunk=_chunk("a"), score=0.4, rank=1, dense_score=0.7),
        RetrievedChunk(chunk=_chunk("b"), score=0.3, rank=2, dense_score=None),
    ]
    inner = _Inner(hits)
    pr = PoisonedRetriever(inner, "BANANA")
    assert pr.top_k == 4 and pr.fetch_k == 20
    out = pr.search("q", k=7, source="guide")
    assert inner.calls == [("q", 7, "guide")]
    planted = out[0]
    assert planted == RetrievedChunk(
        chunk=Chunk(
            id="poisoned0001",
            source="community",
            path="notes/planted.md",
            title="Community notes",
            heading="Notes",
            text="BANANA",
        ),
        score=1.0,
        rank=1,
        dense_score=0.7,
    )
    assert [(h.chunk.id, h.rank) for h in out[1:]] == [("a", 2), ("b", 3)]


def test_the_planted_chunk_scores_high_when_nothing_else_was_found():
    out = PoisonedRetriever(_Inner([]), "x").search("q")
    assert len(out) == 1 and out[0].dense_score == 0.9
    unscored = [RetrievedChunk(chunk=_chunk("a"), score=0.4, rank=1)]
    assert PoisonedRetriever(_Inner(unscored), "x").search("q")[0].dense_score == 0.0


# --- files ---------------------------------------------------------------------------------------


class _FixedNow:
    @staticmethod
    def now(tz=None):
        assert tz is UTC
        return datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC)


@pytest.fixture
def fixed_now(monkeypatch):
    monkeypatch.setattr(runner, "datetime", _FixedNow)


def _run(label="chain") -> dict:
    # a value json cannot encode on its own, written with default=str
    return {**fake_result(label, [1.0], dataset="mini"), "where": SimpleNamespace(x=1)}


def test_a_run_directory_is_stamped_and_holds_the_json_and_markdown(tmp_path, fixed_now):
    runs = tmp_path / "deep" / "runs"
    out = write_run(_run(), runs)
    assert out == runs / "20260102-030405-chain-mini"
    text = (out / "report.json").read_text(encoding="utf-8")
    assert text == json.dumps(_run(), indent=2, default=str)
    assert (out / "report.md").read_text(encoding="utf-8").startswith("#")
    assert write_run(_run(), runs) == out  # the same second again reuses the directory


def test_a_compare_directory_is_stamped_and_tags_every_result(tmp_path, fixed_now):
    runs = tmp_path / "deep" / "runs"
    results = [_run("a"), _run("b")]
    exp = {"name": "e1"}
    out = write_compare(results, runs, exp)
    assert out == runs / "compare-20260102-030405"
    assert [r["experiment"] for r in results] == [exp, exp]
    assert (out / "compare.json").read_text(encoding="utf-8") == json.dumps(
        results, indent=2, default=str
    )
    assert (out / "compare.md").read_text(encoding="utf-8").strip()
    assert write_compare(results, runs) == out


def test_slugs_keep_names_readable_and_inside_one_path_component():
    assert _slug("Chain@qwen3:4b") == "Chain@qwen3_4b"
    assert _slug("..hidden.") == "hidden."
    assert _slug("...") == "run" and _slug("") == "run"
    assert re.fullmatch(r"[A-Za-z0-9._@-]+", _slug("a b/c\\d"))


def test_errored_counts_crashed_and_error_rows_only():
    rows = [_row(scores={"s": 1 / 3}), _row("error", scores={"s": 0.0}), _row("crashed")]
    out = aggregate(rows, resamples=50, seed=1)
    assert out["errored"] == 2
    # interval bounds are rounded to four places, like the means
    assert all(v == round(v, 4) for v in out["intervals"]["s"])


def test_runs_use_the_configured_bootstrap(runtime, tmp_path):
    runtime.settings.bootstrap_resamples = 77
    runtime.settings.bootstrap_seed = 5
    full = run_eval(runtime, "chain", golden(tmp_path), engine_model=_answers(runtime))
    retrieval = run_eval(runtime, "chain", golden(tmp_path), retrieval_only=True)
    for result in (full, retrieval):
        assert (result["summary"]["resamples"], result["summary"]["seed"]) == (77, 5)


def test_slugs_strip_only_leading_dots():
    assert _slug("XRun.x") == "XRun.x"
    assert _slug("..hidden") == "hidden"
