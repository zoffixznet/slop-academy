"""`slop` commands driven through the CLI with fakes: corpus, ingest, search, ask and explain
rendering, the study REPL's commands, eval and compare edge paths, serve, and how `main()`
maps exceptions to exit codes."""

from __future__ import annotations

import json
import sys
from types import SimpleNamespace

import pytest
import typer
from qdrant_client import QdrantClient
from rich.console import Console
from typer.testing import CliRunner

import test_eval_cli
from slop_academy import cli
from slop_academy.cli import app
from slop_academy.config import Settings
from slop_academy.corpus.fetch import FetchResult
from slop_academy.errors import ConfigError, LLMError, StoreNotBuilt
from slop_academy.runtime import build_runtime
from slop_academy.schemas import (
    Answer,
    Chunk,
    Citation,
    EngineResult,
    GuardVerdict,
    RetrievedChunk,
    Usage,
)
from slop_academy.store.embeddings import HashEmbedder, HashingBM25
from slop_academy.store.ingest import IngestReport


class NoClose:
    """A runtime context manager that leaves the shared test runtime open."""

    def __init__(self, rt):
        self.rt = rt

    def __enter__(self):
        return self.rt

    def __exit__(self, *exc):
        return False


@pytest.fixture(autouse=True)
def wide(monkeypatch):
    """Wide consoles, so table cells and messages are not wrapped mid-word."""
    monkeypatch.setattr(cli, "console", Console(width=250))
    monkeypatch.setattr(cli, "err", Console(stderr=True, width=250))
    monkeypatch.setattr(cli, "vram_preflight", lambda *a, **k: None)


@pytest.fixture
def on_runtime(runtime, monkeypatch):
    monkeypatch.setattr("slop_academy.runtime.build_runtime", lambda *a, **k: NoClose(runtime))
    return runtime


# Faked eval runs, report writers and baseline, shared with test_eval_cli.
fake_eval = test_eval_cli.fake_eval


def invoke(*args, **kw):
    return CliRunner().invoke(app, list(args), **kw)


# --- root callback ---------------------------------------------------------------------


def test_tracing_setting_configures_tracing_and_registers_shutdown(monkeypatch):
    import atexit

    import slop_academy.tracing as tracing

    seen = {}
    monkeypatch.setenv("SLOP_TRACING", "otlp")
    monkeypatch.setattr(tracing, "configure_tracing", lambda s: seen.setdefault("mode", s.tracing))
    monkeypatch.setattr(atexit, "register", lambda fn: seen.setdefault("atexit", fn))
    res = invoke("progress", "--json")
    assert res.exit_code == 0, res.output
    assert seen == {"mode": "otlp", "atexit": tracing.shutdown_tracing}


# --- corpus -------------------------------------------------------------------------------


def test_corpus_fetch_reports_each_source_and_fails_on_any_failure(monkeypatch):
    calls = {}

    def fetch_all(manifest, corpus_dir, only=None, force=False):
        calls.update(only=only, force=force)
        return [
            FetchResult("langchain", "fetched", "abc123"),
            FetchResult("adk", "up-to-date", "def456"),
        ]

    monkeypatch.setattr("slop_academy.corpus.fetch.fetch_all", fetch_all)
    res = invoke("corpus", "fetch", "-s", "adk", "--force")
    assert res.exit_code == 0, res.output
    assert calls == {"only": ["adk"], "force": True}
    assert "fetched" in res.output and "up-to-date" in res.output

    monkeypatch.setattr(
        "slop_academy.corpus.fetch.fetch_all",
        lambda *a, **k: [FetchResult("a", "fetched"), FetchResult("b", "failed", "timed out")],
    )
    res = invoke("corpus", "fetch")
    assert res.exit_code == 5
    assert "1 of 2 sources failed to fetch" in res.output and "timed out" in res.output


def test_corpus_list_counts_local_documents():
    res = invoke("corpus", "list")
    assert res.exit_code == 0, res.output
    for name in ("langchain", "langgraph", "pydantic-ai", "adk", "guide", "code"):
        assert name in res.output


# --- ingest -------------------------------------------------------------------------------


@pytest.fixture
def empty_runtime(monkeypatch, tmp_path):
    rt = build_runtime(
        Settings(data_dir=tmp_path / "data"),
        client=QdrantClient(":memory:"),
        dense=HashEmbedder(),
        sparse=HashingBM25(),
    )
    seen = {}

    def build(s, create_store=False):
        seen["create_store"] = create_store
        return NoClose(rt)

    monkeypatch.setattr("slop_academy.runtime.build_runtime", build)
    yield rt, seen
    rt.close()


def test_ingest_indexes_the_corpus_and_creates_the_store(empty_runtime):
    rt, seen = empty_runtime
    res = invoke("ingest")
    assert res.exit_code == 0, res.output
    assert seen == {"create_store": True}
    assert f"collection now holds {rt.store.count()} chunks" in res.output
    again = invoke("ingest", "-s", "guide")
    assert again.exit_code == 0 and "chunks written: 0" in again.output


def test_ingest_with_nothing_to_index_fails(empty_runtime):
    res = invoke("ingest", "-s", "no-such-source")
    assert res.exit_code == 4
    assert "nothing to ingest" in res.output and "collection now holds 0 chunks" in res.output


def test_ingest_warns_about_missing_sources_and_rebuilds(empty_runtime, monkeypatch):
    report = IngestReport(documents=3, added=3, chunks_written=9, rebuilt=True)
    monkeypatch.setattr("slop_academy.runtime.run_ingest", lambda rt, only=None: (report, ["adk"]))
    res = invoke("ingest")
    assert res.exit_code == 0, res.output
    assert "source 'adk' has no documents locally" in res.output
    assert "the index was rebuilt" in res.output


# --- search ---------------------------------------------------------------------------------


def test_search_prints_ranked_chunks(on_runtime):
    res = invoke("search", "interrupt and Command resume", "-k", "3")
    assert res.exit_code == 0, res.output
    assert "1." in res.output and "rrf=" in res.output and "https://example.com/" in res.output
    full = invoke("search", "--full", "-s", "langgraph", "interrupt")
    assert full.exit_code == 0 and "langgraph" in full.output
    assert "..." not in full.output.split("rrf=")[1].splitlines()[2]


def test_search_json(on_runtime):
    res = invoke("search", "--json", "-k", "2", "hybrid retrieval")
    hits = json.loads(res.stdout)
    assert res.exit_code == 0 and len(hits) == 2
    assert hits[0]["rank"] == 1 and "chunk" in hits[0]


# --- ask and explain rendering ------------------------------------------------------------


def _result(status="answered") -> EngineResult:
    chunk = Chunk(
        id="c1",
        source="langgraph",
        path="how-tos/interrupts.md",
        heading="Interrupts > Resume",
        url="https://example.com/langgraph/interrupts",
        text="Resume a paused graph with Command(resume=value).",
    )
    answer = Answer(
        answer="Use Command(resume=...).",
        citations=[
            Citation(chunk_id="c1", quote="Command(resume=value)"),
            Citation(chunk_id="gone", quote=""),
        ],
        refused=False,
    )
    return EngineResult(
        engine="chain",
        question="q",
        status=status,
        answer=answer if status != "error" else None,
        error="the model timed out" if status == "error" else None,
        retrieved=[RetrievedChunk(chunk=chunk, score=0.03, rank=1)],
        verdicts=[
            GuardVerdict(check="pii", stage="output", status="warn", reason="email redacted"),
            GuardVerdict(check="length", stage="input", status="pass"),
        ],
        usage=Usage(llm_calls=2, input_tokens=120, output_tokens=30, latency_s=1.5),
        trace=["retrieve", "generate"],
    )


def test_ask_renders_sources_guard_flags_usage_and_context(monkeypatch):
    seen = {}

    def run_question(engine, question, top_k=None):
        seen.update(engine=engine, question=question, top_k=top_k)
        return _result()

    monkeypatch.setattr(cli, "run_question", run_question)
    res = invoke("ask", "-e", "langgraph", "-k", "4", "--context", "How do I resume?")
    assert res.exit_code == 0, res.output
    assert seen == {"engine": "langgraph", "question": "How do I resume?", "top_k": 4}
    out = res.output
    assert "answered via chain" in out
    assert "langgraph:how-tos/interrupts.md" in out and "> Interrupts > Resume" in out
    assert "https://example.com/langgraph/interrupts" in out
    assert '"Command(resume=value)"' in out
    assert "(unknown chunk)" in out
    assert "guard output/pii: warn (email redacted)" in out and "input/length" not in out
    assert "tokens in/out 120/30" in out and "path: retrieve > generate" in out
    assert "1. c1 langgraph:how-tos/interrupts.md" in out


def test_ask_error_exits_6(monkeypatch):
    monkeypatch.setattr(cli, "run_question", lambda *a: _result("error"))
    res = invoke("ask", "anything")
    assert res.exit_code == 6 and "the model timed out" in res.output


def test_run_question_and_run_explain_go_through_the_services(monkeypatch):
    calls = []
    monkeypatch.setattr(
        "slop_academy.services.answer_question", lambda *a: calls.append(("ask", a[1:])) or "r"
    )
    monkeypatch.setattr(
        "slop_academy.explain.explain_code", lambda *a: calls.append(("explain", a[1:])) or "e"
    )
    assert cli.run_question("chain", "q", 3) == "r"
    assert cli.run_explain("a.py:f", None, "repo") == "e"
    assert calls == [("ask", ("chain", "q", 3)), ("explain", ("a.py:f", None, "repo"))]


def test_question_argument_needs_text(monkeypatch):
    monkeypatch.setattr(sys, "stdin", SimpleNamespace(isatty=lambda: True))
    with pytest.raises(typer.BadParameter, match="pipe one on stdin"):
        cli._question_arg(None)
    with pytest.raises(typer.BadParameter, match="empty"):
        cli._question_arg("   ")
    assert cli._question_arg("  why?  ") == "why?"


def test_explain_renders_omissions_roles_flags_and_context(monkeypatch):
    from slop_academy import explain as ex
    from test_explain import _fake_explanation

    exp = _fake_explanation()
    exp = exp.model_copy(
        update={
            "omitted": ["helper()", "Other.method"],
            "citations": [
                *exp.citations,
                ex.ExplainCitation(
                    chunk_id="d", locator="pkg/util.py:L3", quote="", role="definition"
                ),
            ],
            "context": [
                ex.ContextEntry(
                    chunk_id="d",
                    role="definition",
                    reason="called by fuse",
                    locator="pkg/util.py:L1-L9",
                )
            ],
            "result": exp.result.model_copy(
                update={
                    "verdicts": [GuardVerdict(check="canary", stage="output", status="block")],
                    "usage": Usage(llm_calls=1, input_tokens=50, output_tokens=5),
                }
            ),
        }
    )
    monkeypatch.setattr(cli, "run_explain", lambda *a: exp)
    res = invoke("explain", "--context", "pkg/ranker.py:fuse")
    assert res.exit_code == 0, res.output
    out = res.output
    assert "left out helper(), Other.method" in out
    assert "pkg/util.py:L3 (definition)" in out
    assert "guard output/canary: block" in out
    assert "Context" in out and "called by fuse" in out
    assert "tokens in/out 50/5" in out


# --- study REPL ---------------------------------------------------------------------------


class ScriptedEngine:
    name = "chain"

    def __init__(self, fail_on: str = "boom"):
        self.fail_on = fail_on

    def answer(self, question):
        if question == self.fail_on:
            raise LLMError("the model returned malformed output")
        return _result()


def test_study_commands_survive_errors_and_end_on_eof(on_runtime, monkeypatch):
    import slop_academy.engines.base as base

    def build_engine(name, rt):
        if name not in ("chain", "langgraph"):
            raise ConfigError(f"unknown engine {name!r}")
        engine = ScriptedEngine()
        engine.name = name
        return engine

    monkeypatch.setattr(base, "build_engine", build_engine)
    script = "\n".join(["", "/help", "/context", "/engine langgraph", "boom", "q", "/context"])
    res = invoke("study", input=script + "\n")  # input ends without /quit: EOF ends the REPL
    assert res.exit_code == 0, res.output
    out = res.output
    assert out.count("Commands: /engine NAME") == 2  # banner plus /help
    assert "switched to langgraph" in out
    assert out.count("no answer yet: ask a question") == 1  # /context before any answer
    assert "error: the model returned malformed output" in out
    assert "answered via chain" in out
    assert "1. c1 langgraph:how-tos/interrupts.md" in out  # /context after an answer


# --- eval run / list / diff / synth / compare -------------------------------------------


def test_eval_run_retrieval_only_label_and_json(fake_eval):
    res = invoke("eval", "run", "--retrieval-only", "-k", "8", "--json", "-x", "lab01-try")
    assert res.exit_code == 0, res.output
    call = fake_eval["run_eval"][-1]
    assert call["label"] == "retrieval@k8" and call["retrieval_only"] is True
    assert call["judge_model"] is None
    data = json.loads(res.stdout)
    assert data["experiment"] == "lab01-try" and data["regressions"] == []


def test_eval_run_prints_regressions(fake_eval, monkeypatch):
    import slop_academy.evals.report as report

    monkeypatch.setattr(report, "load_baseline", lambda: {"chain/golden": {}})
    monkeypatch.setattr(report, "baseline_key", lambda r: "chain/golden")
    monkeypatch.setattr(report, "regressions", lambda *a, **k: ["hit@5 dropped by 0.2"])
    res = invoke("eval", "run", "--check", "--no-judge")
    assert res.exit_code == 7 and "regression: hit@5 dropped by 0.2" in res.output


def test_judge_failures_warn_when_some_cases_were_scored():
    rows = [
        {"status": "answered", "answer": {}, "judge_error": "timeout"},
        {"status": "answered", "answer": {}, "judge_error": "bad json"},
        {"status": "answered", "answer": {}},
    ]
    msg, fatal = cli.judge_failure_line([{"cases": rows}])
    assert not fatal
    assert (
        msg
        == "judge failed on 2 of 3 answered cases: bad json (and 1 other reason(s), see the report)"
    )
    cli.report_judge_failures([{"cases": rows}])  # a warning, not an exit
    assert cli.judge_failure_line([{"cases": rows[2:]}]) == (None, False)


def test_eval_list_empty_and_dirty(tmp_path, monkeypatch):
    res = invoke("eval", "list")
    assert res.exit_code == 0 and "no eval runs yet" in res.output

    run = SimpleNamespace(
        name="20260101-000000-chain-golden",
        experiment="lab05-x",
        note="try",
        dirty=True,
        created="2026-01-01T00:00:00",
        labels=["chain"],
        models=["ollama:m"],
        datasets=["golden"],
        cases=3,
        kind="eval",
        headline={"chain/golden": {"hit@5": 0.5, "faith": None}},
    )
    monkeypatch.setattr("slop_academy.services.list_eval_runs", lambda s: [run])
    res = invoke("eval", "list")
    assert "lab05-x (try) dirty" in res.output and "hit@5=0.50" in res.output


def column(output: str, index: int) -> str:
    """One column of a boxed table's body rows, the cells joined back together."""
    rows = [line.split("│") for line in output.splitlines() if line.startswith("│")]
    return "".join(cells[index + 1].strip() for cells in rows if len(cells) > index + 1)


def test_eval_list_shows_whole_run_names_on_a_narrow_terminal(monkeypatch):
    """`slop eval diff` takes the names `slop eval list` prints, so on an 80-column terminal
    they fold onto more lines instead of ending in an ellipsis."""
    run = SimpleNamespace(
        name="20261118-221006-retrieval@k5-golden",
        experiment="lab01-chunk800",
        note="chunk_size 800",
        dirty=False,
        created="2026-11-18T22:10:06",
        labels=["retrieval@k5"],
        models=[],
        datasets=["golden"],
        cases=254,
        kind="eval",
        headline={"retrieval@k5/golden": {"hit@5": 0.89}},
    )
    monkeypatch.setattr(cli, "console", Console(width=80))
    monkeypatch.setattr("slop_academy.services.list_eval_runs", lambda s: [run])
    res = invoke("eval", "list")
    assert res.exit_code == 0 and "…" not in column(res.output, 0)
    assert column(res.output, 0) == run.name
    assert column(res.output, 1).startswith("lab01-chunk800")


def test_eval_diff_warns_when_the_dataset_changed(monkeypatch):
    out = {"diffs": [], "settings_changed": {}, "dataset_changed": ["golden"]}
    monkeypatch.setattr("slop_academy.services.diff_eval_runs", lambda s, a, b: out)
    res = invoke("eval", "diff", "a", "b")
    assert res.exit_code == 0 and "the dataset changed between the runs (golden)" in res.output


def test_eval_synth_writes_drafts_with_their_source_chunks(on_runtime, monkeypatch):
    import yaml

    from slop_academy.evals.datasets import GoldenCase, GoldenSet

    chunk = on_runtime.retriever.search("interrupt")[0].chunk
    drafts = GoldenSet(cases=[GoldenCase(id="draft-1", question="Q?", topic="langgraph")])
    seen = {}

    def synthesize(rt, n, seed, source):
        seen.update(n=n, seed=seed, source=source)
        return drafts, {"draft-1": chunk}

    monkeypatch.setattr("slop_academy.evals.synth.synthesize", synthesize)
    res = invoke("eval", "synth", "-n", "1", "--seed", "3", "-s", "langgraph")
    assert res.exit_code == 0, res.output
    assert seen == {"n": 1, "seed": 3, "source": "langgraph"}
    path = cli.settings().runs_dir / "drafts-seed3-langgraph.yaml"
    assert path.exists()
    data = yaml.safe_load(path.read_text())
    assert data["kind"] == "golden" and data["cases"][0]["id"] == "draft-1"
    assert data["chunks"]["draft-1"]["id"] == chunk.id


def test_compare_skips_engines_that_cannot_load(fake_eval, monkeypatch):
    import slop_academy.engines.base as base

    real = base.engine_class

    def engine_class(name):
        if name == "adk":
            raise ConfigError("google-adk is not installed")
        return real(name)

    monkeypatch.setattr(base, "engine_class", engine_class)
    res = invoke("compare", "-e", "chain", "-e", "adk", "-d", "golden", "--no-judge")
    assert res.exit_code == 0, res.output
    assert "skipping adk: google-adk is not installed" in res.output
    assert [c["engine"] for c in fake_eval["run_eval"]] == ["chain"]


def test_compare_save_baseline(fake_eval, monkeypatch):
    import slop_academy.evals.report as report

    monkeypatch.setattr(report, "update_baseline", lambda results: "evals/baseline.json")
    res = invoke("compare", "-e", "chain", "-d", "golden", "--no-judge", "--save-baseline")
    assert res.exit_code == 0, res.output
    assert "baseline updated: evals/baseline.json" in res.output


# --- serve ------------------------------------------------------------------------------


def test_serve_binds_and_warns_on_every_interface(monkeypatch):
    import uvicorn

    import slop_academy.web.app as web

    runs = []
    monkeypatch.setattr(web, "create_app", lambda s: ("app", s.web_host))
    monkeypatch.setattr(uvicorn, "run", lambda app, **kw: runs.append((app, kw)))
    res = invoke("serve", "--port", "9123")
    assert res.exit_code == 0, res.output
    assert runs[-1] == (
        ("app", "127.0.0.1"),
        {
            "host": "127.0.0.1",
            "port": 9123,
            "log_level": "warning",
            # an open event stream must not keep a stopped server waiting for the model
            "timeout_graceful_shutdown": web.GRACEFUL_SHUTDOWN_S,
        },
    )
    assert "every interface" not in res.output

    res = invoke("serve", "--host", "0.0.0.0")
    assert runs[-1][0] == ("app", "0.0.0.0") and runs[-1][1]["port"] == 8420
    assert "listening on every interface" in res.output


# --- main() exit codes ----------------------------------------------------------------------


def run_main(monkeypatch, capsys, behaviour, argv=("slop", "x")):
    def fake_app(standalone_mode):
        assert standalone_mode is False
        return behaviour()

    monkeypatch.setattr(cli, "app", fake_app)
    monkeypatch.setattr(sys, "argv", list(argv))
    with pytest.raises(SystemExit) as exc:
        cli.main()
    return exc.value.code, capsys.readouterr().err


def raiser(exc):
    def behaviour():
        raise exc

    return behaviour


def test_main_maps_outcomes_to_exit_codes(monkeypatch, capsys):
    monkeypatch.setattr(cli, "err", Console(stderr=True, width=250))
    assert run_main(monkeypatch, capsys, raiser(KeyboardInterrupt())) == (130, "interrupted\n")
    assert run_main(monkeypatch, capsys, raiser(typer.Abort()))[0] == 130
    assert run_main(monkeypatch, capsys, raiser(typer.Exit(7)))[0] == 7
    code, err = run_main(monkeypatch, capsys, raiser(StoreNotBuilt("no store", hint="ingest")))
    assert code == 4 and err == "error: no store (ingest)\n"
    code, err = run_main(monkeypatch, capsys, raiser(typer.BadParameter("bad value")))
    assert code == 2 and "bad value" in err
    assert run_main(monkeypatch, capsys, lambda: 3)[0] == 3
    assert run_main(monkeypatch, capsys, lambda: None)[0] == 0


def test_main_with_debug_reraises_slop_errors(monkeypatch, capsys):
    with pytest.raises(StoreNotBuilt):
        run_main(monkeypatch, capsys, raiser(StoreNotBuilt("no store")), ("slop", "--debug"))
