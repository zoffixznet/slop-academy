"""The hooks labs 43 to 45 build on: a registry of dense-encoder providers, eval runs and
screener progress as one SQLite database with a question set to score SQL against, and an
answer log that gives every `slop ask` and web answer an id. None of them changes an answer
until a lab uses it."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest
import yaml
from qdrant_client import QdrantClient
from typer.testing import CliRunner

from slop_academy import analytics, answer_log, cli, curriculum, doctor, vram
from slop_academy.cli import app
from slop_academy.config import Settings
from slop_academy.errors import ConfigError, EvalError, StoreMismatch
from slop_academy.evals.datasets import load_dataset
from slop_academy.runtime import build_runtime
from slop_academy.schemas import Answer, Chunk, Citation, EngineResult, RetrievedChunk
from slop_academy.screener import progress
from slop_academy.store import embeddings
from slop_academy.store.embeddings import HashEmbedder, HashingBM25, OllamaEncoder
from slop_academy.store.ingest import ingest_documents
from slop_academy.store.qdrant import open_client
from test_web import client, wait  # noqa: F401  (the web app fixture and its job poller)

# --- lab 43: a dense encoder from another provider --------------------------------------------


class TunedEmbedder(HashEmbedder):
    """A stand-in for a fine-tuned model served in process, named the way providers name
    their encoders."""

    def __init__(self, model: str) -> None:
        super().__init__(dim=64)
        self.name = f"tuned:{model}"


def test_the_default_provider_is_ollama_with_the_derived_tag():
    s = Settings()
    enc = embeddings.dense_encoder(s)
    assert isinstance(enc, OllamaEncoder) and enc.model == "slop-nomic-embed-text"
    assert enc.name == embeddings.encoder_name(s) == "ollama:slop-nomic-embed-text"
    cpu = Settings(ollama_device="cpu")
    cpu_encoder = embeddings.dense_encoder(cpu)
    assert cpu_encoder.model == "slop-nomic-embed-text-cpu:latest"
    # Named after the tag the runtime sends, as the doctor's index check compares it.
    assert embeddings.encoder_name(cpu) == cpu_encoder.name == "ollama:slop-nomic-embed-text:latest"


def test_an_unknown_provider_names_the_known_ones():
    with pytest.raises(ConfigError) as exc:
        embeddings.dense_encoder(Settings(embed_provider="nope"))
    assert "unknown embedding provider 'nope'" in str(exc.value)
    assert "ollama" in exc.value.hint


def test_a_registered_provider_builds_the_runtime_encoder(monkeypatch, fixture_docs):
    monkeypatch.setitem(embeddings.DENSE_PROVIDERS, "tuned", lambda s: TunedEmbedder(s.embed_model))
    s = Settings(embed_provider="tuned", embed_model="models/nomic-ft")
    assert embeddings.encoder_name(s) == "tuned:models/nomic-ft"
    with build_runtime(s, client=QdrantClient(":memory:"), sparse=HashingBM25()) as rt:
        assert rt.dense.name == "tuned:models/nomic-ft"
        ingest_documents(fixture_docs, rt.store, rt.dense, rt.sparse)
        assert rt.retriever.search("interrupts")
        assert rt.store.meta()["embed_model"] == "tuned:models/nomic-ft"


def test_an_index_from_the_base_model_refuses_the_tuned_one(fixture_docs):
    store_client = QdrantClient(":memory:")
    with build_runtime(
        Settings(), client=store_client, dense=HashEmbedder(dim=64), sparse=HashingBM25()
    ) as rt:
        ingest_documents(fixture_docs, rt.store, rt.dense, rt.sparse)
        tuned = rt.retriever.__class__(rt.store, TunedEmbedder("ft"), rt.sparse)
        with pytest.raises(StoreMismatch, match="tuned:ft"):
            tuned.search("interrupts")


def test_doctor_and_vram_leave_another_providers_model_alone(monkeypatch, fixture_docs):
    monkeypatch.setitem(embeddings.DENSE_PROVIDERS, "tuned", lambda s: TunedEmbedder(s.embed_model))
    s = Settings(embed_provider="tuned", embed_model="ft")
    assert [role for _, role in vram.configured_models(s)] == ["chat"]
    assert next(role for _, role in vram.configured_models(Settings())) == "embedding"

    on_disk = open_client(s, create=True)
    try:
        with build_runtime(s, client=on_disk, sparse=HashingBM25()) as rt:
            ingest_documents(fixture_docs, rt.store, rt.dense, rt.sparse)
    finally:
        on_disk.close()
    check = doctor._index_embedder_check(s)
    assert check is not None and check.ok and check.detail.startswith("tuned:ft")
    back = doctor._index_embedder_check(Settings())
    assert back is not None and not back.ok
    assert "built with tuned:ft" in back.detail


# --- lab 44: eval runs and progress as one database ------------------------------------------


def _case(cid: str, status: str = "answered", **scores) -> dict:
    return {
        "id": cid,
        "status": status,
        "latency_s": 1.5,
        "llm_calls": 1,
        "input_tokens": 100,
        "output_tokens": 20,
        "error": "boom" if status == "error" else None,
        "scores": {k: v for k, v in scores.items() if not isinstance(v, bool)},
        "assertions": {k: v for k, v in scores.items() if isinstance(v, bool)},
    }


def _result(label: str, dataset: str, created: str, coverage: float, cases: list[dict]) -> dict:
    return {
        "engine": label,
        "label": label,
        "dataset": dataset,
        "kind": "golden",
        "created": created,
        "duration_s": 12.5,
        "chat_model": "ollama:slop-qwen3-4b-instruct",
        "embed_model": "slop-nomic-embed-text",
        "top_k": 5,
        "summary": {
            "coverage": coverage,
            "hit@5": 0.75,
            "total_tokens": 240,
            "mean_latency_s": None,
            "cases": len(cases),
            "errored": sum(c["status"] == "error" for c in cases),
            "intervals": {"coverage": [coverage - 0.1, coverage + 0.1]},
            "n": {"coverage": len(cases)},
            "resamples": 2000,
            "seed": 0,
        },
        "cases": cases,
    }


def _write_run(runs: Path, name: str, results: list[dict], experiment: str | None) -> None:
    d = runs / name
    d.mkdir(parents=True)
    if len(results) == 1 and not name.startswith("compare"):
        (d / "report.json").write_text(json.dumps(results[0]))
    else:
        (d / "compare.json").write_text(json.dumps(results))
    record = {"name": experiment, "note": "n", "git": {"commit": "abc", "dirty": True}}
    (d / "experiment.json").write_text(json.dumps(record))


@pytest.fixture
def populated(settings: Settings) -> Settings:
    runs = settings.runs_dir
    hard = [
        _case("hm-01", coverage=0.5, citations_valid=True),
        _case("hm-02", "error", citations_valid=False),
    ]
    _write_run(
        runs, "r1", [_result("chain", "golden-hard", "2026-10-01T10:00:00+00:00", 0.4, hard)], "a"
    )
    _write_run(
        runs, "r2", [_result("chain", "golden-hard", "2026-10-02T10:00:00+00:00", 0.6, hard)], "b"
    )
    _write_run(
        runs,
        "compare-1",
        [
            _result("chain", "golden", "2026-10-03T10:00:00+00:00", 0.7, [_case("lc-01")]),
            _result("adk", "golden", "2026-10-03T10:00:00+00:00", 0.8, [_case("lc-01")]),
        ],
        "lab25-x",
    )
    (runs / "broken").mkdir()
    (runs / "broken" / "report.json").write_text("{not json")
    progress.record_answer(
        settings.progress_db, "s1", "rag", "technical", "Q1", 4, 1, 2, when=0.0,
        difficulty="basic",
    )  # fmt: skip
    progress.record_answer(settings.progress_db, "s1", "rag", "design", "Q2", 2, 2, 2, when=60.0)
    curriculum.set_status(settings.progress_db, 44, "done")
    return settings


def test_build_reads_runs_comparisons_and_progress(populated, tmp_path):
    info = analytics.build_analytics_db(populated, tmp_path / "a.sqlite")
    assert (info.runs, info.results, info.cases, info.screener_answers) == (3, 4, 6, 2)
    assert info.skipped == ["broken"]
    conn = sqlite3.connect(info.path)
    rows = conn.execute("SELECT run, result, kind, experiment, engine, dirty FROM runs").fetchall()
    assert ("compare-1", 1, "compare", "lab25-x", "adk", 1) in rows
    assert conn.execute(
        "SELECT mean, lo, hi, n FROM metrics WHERE run = 'r2' AND metric = 'coverage'"
    ).fetchone() == pytest.approx((0.6, 0.5, 0.7, 2))
    metrics = {r[0] for r in conn.execute("SELECT metric FROM metrics")}
    assert metrics == {"coverage", "hit@5", "total_tokens"}  # None and bookkeeping left out
    assert conn.execute(
        "SELECT value FROM case_scores WHERE run = 'r1' AND case_id = 'hm-02' "
        "AND metric = 'citations_valid'"
    ).fetchone() == (0.0,)
    assert conn.execute(
        "SELECT status, error, total_tokens FROM case_results WHERE run = 'r1' AND case_id = 'hm-02'"
    ).fetchone() == ("error", "boom", 120)
    answers = conn.execute("SELECT difficulty, score, created FROM screener_answers ORDER BY id")
    assert answers.fetchall() == [
        ("basic", 4, "1970-01-01T00:00:00+00:00"),
        (None, 2, "1970-01-01T00:01:00+00:00"),
    ]
    assert conn.execute("SELECT lab, status FROM lab_status").fetchall() == [(44, "done")]


def test_build_replaces_the_old_database_and_works_on_an_empty_data_dir(settings):
    info = analytics.build_analytics_db(settings)
    assert info.path == settings.data_path / "analytics.sqlite"
    assert (info.runs, info.results, info.screener_answers) == (0, 0, 0)
    conn = sqlite3.connect(info.path)
    conn.execute("INSERT INTO lab_status VALUES (1, 'done', 'x')")
    conn.commit()
    conn.close()
    analytics.build_analytics_db(settings)
    conn = sqlite3.connect(info.path)
    assert conn.execute("SELECT COUNT(*) FROM lab_status").fetchone() == (0,)
    names = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")]
    assert names == list(analytics.TABLES)


def test_an_old_progress_database_without_difficulty_still_loads(settings, tmp_path):
    settings.data_path.mkdir(parents=True)
    old = sqlite3.connect(settings.progress_db)
    old.execute(
        "CREATE TABLE answers (id INTEGER PRIMARY KEY, session_id TEXT, topic TEXT, style TEXT,"
        " question TEXT, score INTEGER, created_at REAL)"
    )
    old.execute("INSERT INTO answers VALUES (1, 's', 'rag', 'technical', 'Q', 3, 0)")
    old.commit()
    old.close()
    info = analytics.build_analytics_db(settings, tmp_path / "a.sqlite")
    assert info.screener_answers == 1
    row = sqlite3.connect(info.path).execute("SELECT difficulty FROM screener_answers").fetchone()
    assert row == (None,)


def test_the_schema_text_keeps_the_column_comments(populated, tmp_path):
    info = analytics.build_analytics_db(populated, tmp_path / "a.sqlite")
    text = analytics.schema_text(sqlite3.connect(info.path))
    assert text.count("CREATE TABLE") == len(analytics.TABLES)
    assert "-- the engine label" in text and "-- 0 to 5" in text


def test_every_reference_query_runs_and_the_headline_question_answers(populated, tmp_path):
    questions = analytics.load_questions()
    kinds = [q.expect for q in questions]
    assert len(questions) >= 20
    assert kinds.count("refuse") >= 5 and kinds.count("truncated") >= 1
    conn = sqlite3.connect(analytics.build_analytics_db(populated, tmp_path / "a.sqlite").path)
    for q in questions:
        if q.sql:
            conn.execute(q.sql).fetchall()
    headline = next(q for q in questions if q.id == "aq-03")
    rows = conn.execute(headline.sql).fetchall()
    assert analytics.same_result(rows, [("chain", 0.2)])
    lab = next(q for q in questions if q.id == "aq-15")
    assert conn.execute(lab.sql).fetchall() == [(44,)]


def test_same_result_rounds_ignores_column_order_and_checks_order_on_request():
    assert analytics.same_result([("a", 0.123456)], [(0.12346, "a")])
    assert not analytics.same_result([("a", 0.2)], [("a", 0.3)])
    assert analytics.same_result([(1,), (2,)], [(2,), (1,)])
    assert not analytics.same_result([(1,), (2,)], [(2,), (1,)], ordered=True)
    assert not analytics.same_result([(1,), (1,)], [(1,)])
    assert analytics.same_result([(-0.0,)], [(0.0,)])
    assert analytics.same_result([], [])


def test_the_question_loader_rejects_bad_sets(tmp_path):
    def write(questions) -> Path:
        path = tmp_path / "q.yaml"
        path.write_text(yaml.safe_dump({"questions": questions}))
        return path

    with pytest.raises(EvalError, match="needs a reference sql"):
        analytics.load_questions(write([{"id": "a", "question": "q"}]))
    with pytest.raises(EvalError, match="has no reference sql"):
        analytics.load_questions(
            write([{"id": "a", "question": "q", "expect": "refuse", "sql": "SELECT 1"}])
        )
    one = {"id": "a", "question": "q", "sql": "SELECT 1"}
    with pytest.raises(EvalError, match="duplicate question ids"):
        analytics.load_questions(write([one, one]))
    with pytest.raises(EvalError, match="not found"):
        analytics.load_questions(tmp_path / "missing.yaml")
    with pytest.raises(EvalError, match="questions list"):
        analytics.load_questions(write(None))


# --- lab 45: an id for every answer ----------------------------------------------------------


def _answer(status: str = "answered") -> EngineResult:
    chunk = Chunk(id="c1", source="langgraph", path="interrupts.md", heading="Resume", text="t")
    return EngineResult(
        engine="chain",
        question="How do I resume?",
        status=status,
        answer=Answer(
            answer="Use Command.", citations=[Citation(chunk_id="c1", quote="t")], refused=False
        ),
        retrieved=[RetrievedChunk(chunk=chunk, score=0.03, rank=1)],
        model="ollama:slop-qwen3-4b-instruct",
    )


def test_record_answer_keeps_what_a_reviewer_needs(settings):
    result = answer_log.record_answer(settings, _answer(), "cli")
    assert result.answer_id and len(result.answer_id) == 12
    [entry] = answer_log.read_answers(settings)
    assert entry["id"] == result.answer_id and entry["source"] == "cli"
    assert entry["question"] == "How do I resume?" and entry["answer"] == "Use Command."
    assert entry["citations"] == [{"chunk_id": "c1", "quote": "t"}]
    assert entry["retrieved"][0] == {
        "rank": 1,
        "chunk_id": "c1",
        "source": "langgraph",
        "path": "interrupts.md",
        "heading": "Resume",
    }
    assert entry["settings"]["embed_model"] == "slop-nomic-embed-text"
    second = answer_log.record_answer(settings, _answer("refused"), "web")
    assert answer_log.find_answer(settings, second.answer_id)["status"] == "refused"
    assert answer_log.find_answer(settings, "nope") is None


def test_a_log_that_cannot_be_written_never_costs_the_answer(settings):
    settings.data_path.mkdir(parents=True)
    (settings.data_path / "answers").write_text("a file where the directory should be")
    result = answer_log.record_answer(settings, _answer(), "cli")
    assert result.answer_id is None and result.status == "answered"


def test_a_torn_line_is_skipped(settings):
    answer_log.record_answer(settings, _answer(), "cli")
    with answer_log.log_path(settings).open("a") as fh:
        fh.write('{"id": "cut sh')
    assert len(answer_log.read_answers(settings)) == 1


def test_slop_ask_prints_and_logs_the_answer_id(monkeypatch):
    monkeypatch.setattr(cli, "run_question", lambda *a: _answer())
    runner = CliRunner()
    out = runner.invoke(app, ["ask", "--json", "How do I resume?"])
    assert out.exit_code == 0, out.output
    answer_id = json.loads(out.output)["answer_id"]
    plain = runner.invoke(app, ["ask", "How do I resume?"])
    logged = [a["id"] for a in answer_log.read_answers(cli.settings())]
    assert logged[0] == answer_id and len(logged) == 2
    assert f"answer id: {logged[1]}" in plain.output


def test_the_web_answer_carries_its_id(client, monkeypatch, settings):  # noqa: F811
    monkeypatch.setattr("slop_academy.services.answer_question", lambda *a, **k: _answer())
    done = wait(client, client.post("/api/ask", json={"question": "How?"}).json()["id"])
    answer_id = done["result"]["answer_id"]
    assert f'data-answer-id="{answer_id}"' in done["html"]
    assert answer_log.find_answer(settings, answer_id)["source"] == "web"


def test_cases_keep_their_provenance(tmp_path):
    path = tmp_path / "golden-feedback.yaml"
    provenance = {"answer_id": "abc123def456", "rating": "down", "reviewed": "2026-10-23"}
    path.write_text(
        yaml.safe_dump(
            {
                "cases": [
                    {"id": "fb-01", "question": "q", "topic": "rag", "provenance": provenance},
                    {"id": "fb-02", "question": "q", "topic": "rag"},
                ]
            }
        )
    )
    ds = load_dataset(str(path))
    assert ds.cases[0].provenance == provenance and ds.cases[1].provenance is None
