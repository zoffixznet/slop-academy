"""The hand-written screener question bank: the shipped file, the validating loader, how a
question is picked and grounded, and a bank session end to end. Fakes only."""

from __future__ import annotations

import os
import random
import sqlite3
from collections import Counter
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from slop_academy.corpus.chunk import chunk_document
from slop_academy.corpus.load import load_document
from slop_academy.corpus.manifest import load_manifest
from slop_academy.screener.bank import (
    BANK_PATH,
    REFERENCE_SOURCE,
    BankQuestion,
    BankSource,
    QuestionBankError,
    cached_bank,
    choose_question,
    counts,
    ground,
    load_bank,
    reference_chunk_id,
)
from slop_academy.screener.progress import ProgressStore, SessionOptions
from slop_academy.screener.session import (
    PendingPrompt,
    ScreenerError,
    ScreenerSession,
    run_scripted,
    session_options,
)
from slop_academy.screener.styles import LEVELS, STYLE_NAMES
from slop_academy.screener.topics import TOPIC_NAMES
from test_screener import DocGroundedChat
from test_web import _NoClose, wait

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "src" / "slop_academy" / "corpus" / "sources.yaml"


# -- the shipped bank ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def shipped():
    return load_bank()


def test_shipped_bank_covers_every_topic_style_and_level(shipped):
    assert BANK_PATH == ROOT / "evals" / "screener" / "question-bank.yaml"
    c = counts(shipped)
    assert c["total"] >= 170
    assert set(c["topics"]) == set(TOPIC_NAMES)
    assert min(c["topics"].values()) >= 10
    assert set(c["styles"]) == set(STYLE_NAMES)
    assert min(c["styles"].values()) >= 20
    assert set(c["difficulty"]) == set(LEVELS)
    assert min(c["difficulty"].values()) >= 20
    for q in shipped.questions:
        assert 3 <= len(q.rubric) <= 5
        assert q.id.startswith(f"{q.topic}-{q.style}-")
    # Every topic that can be asked as code-reading has a code-reading question.
    code_topics = {q.topic for q in shipped.questions if q.style == "code-reading"}
    assert code_topics == {t for t in TOPIC_NAMES if t not in ("mcp", "multi-agent")}


def test_every_shipped_source_is_a_real_section_of_the_checkout(shipped, monkeypatch):
    """Each named document resolves, through the same loader and chunker ingest uses, to at
    least one chunk, so a fresh ingest of the checkout can ground every rubric point."""
    monkeypatch.chdir(ROOT)  # local sources such as docs/field-guide resolve from here
    manifest = load_manifest(MANIFEST)
    chunked: dict[tuple[str, str], list] = {}
    missing = []
    for q in shipped.questions:
        for s in q.sources:
            key = (s.source, s.path)
            if key not in chunked:
                doc = load_document(manifest, s.source, s.path, ROOT / "data" / "corpus")
                chunked[key] = chunk_document(doc) if doc is not None else []
            if not any(s.matches(c.source, c.path, c.heading) for c in chunked[key]):
                missing.append(f"{q.id}: {s.source}:{s.path} > {s.heading}")
    assert not missing, "\n".join(missing)


def test_every_topic_is_asked_at_more_than_one_level_and_in_several_styles(shipped):
    for topic in TOPIC_NAMES:
        mine = [q for q in shipped.questions if q.topic == topic]
        assert len({q.difficulty for q in mine}) >= 2, topic
        assert len({q.style for q in mine}) >= 4, topic


def test_shipped_prompts_are_unique(shipped):
    # Picking and progress both key on the prompt text, so two questions with one prompt
    # would share their asked counts and their history.
    prompts = Counter(" ".join(q.prompt.split()) for q in shipped.questions)
    assert not [p for p, n in prompts.items() if n > 1]


def test_every_field_guide_page_and_lab_from_13_on_grounds_a_question(shipped):
    cited = {(s.source, s.path) for q in shipped.questions for s in q.sources}
    pages = sorted(
        p.name for p in (ROOT / "docs" / "field-guide").glob("*.md") if p.name != "README.md"
    )
    assert [p for p in pages if ("field-guide", p) not in cited] == []
    labs = sorted(
        f"docs/labs/{p.name}"
        for p in (ROOT / "docs" / "labs").glob("*.md")
        if p.name[:2].isdigit() and int(p.name[:2]) >= 13
    )
    assert len(labs) >= 26
    assert [lab for lab in labs if ("repo", lab) not in cited] == []


def test_every_shipped_source_is_used_by_a_rubric_point(shipped):
    unused = [
        f"{q.id} source {i}"
        for q in shipped.questions
        for i in range(1, len(q.sources) + 1)
        if all(p.source != i for p in q.rubric)
    ]
    assert not unused


# -- the loader ---------------------------------------------------------------------------------


def _question(**overrides) -> dict:
    q = {
        "id": "rag-technical-01",
        "topic": "rag",
        "style": "technical",
        "difficulty": "basic",
        "prompt": "How does hybrid search combine dense and sparse results?",
        "sources": [{"source": "guide", "path": "rag-evals-guardrails.md", "heading": "Retrieval"}],
        "rubric": [
            {"point": "runs dense and sparse searches", "source": 1},
            {"point": "fuses the rankings with RRF", "source": 1},
            {"point": "no learned weights", "source": 1},
        ],
        "model_answer": "Both searches run and their rankings are fused with RRF.",
    }
    q.update(overrides)
    return q


def _write(tmp_path: Path, questions: list[dict], name: str = "bank.yaml") -> Path:
    path = tmp_path / name
    path.write_text(yaml.safe_dump({"questions": questions}), encoding="utf-8")
    return path


@pytest.mark.parametrize(
    ("questions", "message"),
    [
        ([_question(), _question()], "duplicate question ids: rag-technical-01"),
        ([_question(topic="cobol")], "rag-technical-01: Value error, unknown topic 'cobol'"),
        ([_question(style="haiku")], "rag-technical-01.style"),
        ([_question(difficulty="expert")], "rag-technical-01.difficulty"),
        ([_question(rubric=_question()["rubric"][:2])], "rag-technical-01.rubric"),
        (
            [_question(rubric=[*_question()["rubric"][:2], {"point": "x y z", "source": 2}])],
            "cites source 2, but the question has 1 source",
        ),
        ([_question(id="Bad Id")], "Bad Id.id"),
        ([{**_question(), "id": None}], "question #1.id"),
        ([_question(sources=[])], "rag-technical-01.sources"),
        (
            [_question(topic="mcp", style="code-reading")],
            "topic 'mcp' has no code to ask a code-reading question",
        ),
        ([_question(style="code-reading")], "a code-reading question needs a Python source"),
        (
            [
                _question(
                    style="code-reading",
                    sources=[{"source": "code", "path": "ranking.py", "heading": "rrf_fuse"}],
                )
            ],
            "must name its file path in the prompt",
        ),
    ],
)
def test_loader_rejects_invalid_questions_naming_the_question(tmp_path, questions, message):
    with pytest.raises(QuestionBankError) as exc:
        load_bank(_write(tmp_path, questions))
    assert message in str(exc.value)


def test_loader_reports_missing_and_malformed_files(tmp_path):
    with pytest.raises(QuestionBankError, match="question bank not found"):
        load_bank(tmp_path / "nope.yaml")
    bad = tmp_path / "bad.yaml"
    bad.write_text("questions: [unclosed", encoding="utf-8")
    with pytest.raises(QuestionBankError, match="not valid YAML"):
        load_bank(bad)
    bad.write_text("- just a list\n", encoding="utf-8")
    with pytest.raises(QuestionBankError, match="must be a mapping"):
        load_bank(bad)
    bad.write_text("questions: []\n", encoding="utf-8")
    with pytest.raises(QuestionBankError, match="questions"):
        load_bank(bad)


def test_an_edited_bank_is_reread_by_a_long_running_process(tmp_path):
    # The web app keeps one process alive, so it only sees an edit if the cache notices it.
    # Fixing a typo keeps the file the same size; only the modification time moves.
    path = _write(tmp_path, [_question(prompt="How does hybird search combine results?")])
    os.utime(path, (1_000_000.0, 1_000_000.0))
    assert cached_bank(path).questions[0].prompt.startswith("How does hybird")
    before = path.stat().st_size
    path.write_text(path.read_text(encoding="utf-8").replace("hybird", "hybrid"), "utf-8")
    os.utime(path, (1_000_001.0, 1_000_001.0))
    assert path.stat().st_size == before
    assert cached_bank(path).questions[0].prompt.startswith("How does hybrid")
    assert cached_bank(path) is cached_bank(path)  # unchanged file: parsed once


def test_a_method_source_matches_its_whole_class_chunk():
    src = BankSource(source="code", path="ranking.py", heading="Reranker.rerank")
    assert src.matches("code", "ranking.py", "Reranker.rerank")
    assert src.matches("code", "ranking.py", "Reranker")  # class small enough to stay whole
    assert not src.matches("code", "ranking.py", "Rerank")
    assert not src.matches("code", "ranking.py", "rrf_fuse")
    assert not src.matches("code", "other.py", "Reranker")
    md = BankSource(source="guide", path="g.md", heading="Retrieval")
    assert md.matches("guide", "g.md", "Retrieval-augmented generation > Hybrid search")


# -- choosing a question ------------------------------------------------------------------------


def _bq(qid: str, difficulty: str, prompt: str | None = None) -> BankQuestion:
    return BankQuestion.model_validate(
        _question(id=qid, difficulty=difficulty, prompt=prompt or f"Question {qid}?")
    )


def test_choice_prefers_the_closest_difficulty_then_the_least_answered():
    pool = [_bq("a", "basic"), _bq("b", "advanced"), _bq("c", "advanced")]
    rng = random.Random(0)
    assert choose_question(pool, "basic", rng).id == "a"
    # no intermediate question: basic and advanced are equally close
    assert choose_question(pool, "intermediate", rng).id in {"a", "b", "c"}
    asked = Counter({"Question b?": 3, "Question c?": 1})
    assert choose_question(pool, "advanced", rng, asked).id == "c"
    # a question already asked this session only comes back when nothing else is left
    assert choose_question(pool, "advanced", rng, avoid={"Question b?"}).id == "c"
    assert choose_question(pool[:1], "basic", rng, avoid={"Question a?"}).id == "a"
    # deterministic for a given rng state
    picks = {choose_question(pool, "advanced", random.Random(5)).id for _ in range(5)}
    assert len(picks) == 1
    with pytest.raises(QuestionBankError):
        choose_question([], "basic", rng)


# -- sessions -----------------------------------------------------------------------------------


def _fixture_bank(tmp_path: Path) -> Path:
    """Questions grounded in the fixture corpus the `runtime` fixture indexes."""
    return _write(
        tmp_path,
        [
            _question(
                id="rag-technical-01",
                difficulty="basic",
                prompt="How does hybrid search combine dense and sparse retrieval?",
                sources=[
                    {
                        "source": "guide",
                        "path": "rag-evals-guardrails.md",
                        "heading": "Retrieval-augmented generation > Hybrid search",
                    },
                    {"source": "code", "path": "ranking.py", "heading": "rrf_fuse"},
                ],
                rubric=[
                    {"point": "runs a dense and a sparse search", "source": 1},
                    {"point": "fuses the two rankings", "source": 2},
                    {"point": "names reciprocal rank fusion", "source": 2},
                ],
                model_answer="Run both searches and fuse their rankings with RRF.",
            ),
            _question(
                id="rag-technical-02",
                difficulty="advanced",
                prompt="Why fuse rankings rather than raw similarity scores?",
                model_answer="Ranks are comparable across retrievers; raw scores are not.",
            ),
            _question(
                id="langgraph-debugging-01",
                topic="langgraph",
                style="debugging",
                difficulty="intermediate",
                prompt="A paused graph never resumes after a restart. Why?",
                sources=[
                    {
                        "source": "langgraph",
                        "path": "graphs.md",
                        "heading": "LangGraph graph API > Persistence",
                    },
                    {"source": "langgraph", "path": "missing.md"},
                ],
                rubric=[
                    {"point": "no checkpointer or a new thread_id", "source": 1},
                    {"point": "state is keyed by thread_id", "source": 1},
                    {"point": "named in a document the index lacks", "source": 2},
                ],
                model_answer="Without a checkpointer and the same thread_id nothing resumes.",
            ),
        ],
    )


def _bank_options(bank: Path, topics=None, styles=None, difficulty=None) -> SessionOptions:
    return session_options(topics, styles, difficulty, "bank", bank)


def test_a_bank_session_asks_the_written_question_and_grades_against_its_sources(runtime, tmp_path):
    bank = _fixture_bank(tmp_path)
    runtime.settings.question_bank = bank
    model = DocGroundedChat(score=4)
    opts = _bank_options(bank, ["rag"], ["technical"], "basic")
    summary = run_scripted(runtime, ["dense plus sparse, fused"], 1, model=model, options=opts)

    g = summary.questions[0]
    assert g.prompt == "How does hybrid search combine dense and sparse retrieval?"
    assert (g.topic, g.style, g.difficulty) == ("rag", "technical", "basic")
    # The hand-written model answer is shown, not the grader's improvised one.
    assert g.model_answer == "Run both searches and fuse their rankings with RRF."
    # No question-writing call: the only model call is the grade.
    assert len(model.seen) == 1
    grade_prompt = model.seen[0][0].content
    assert "1. runs a dense and a sparse search" in grade_prompt
    assert "3. names reciprocal rank fusion" in grade_prompt
    assert f'id="{reference_chunk_id("rag-technical-01")}"' in grade_prompt
    assert f'source="{REFERENCE_SOURCE}"' in grade_prompt
    assert 'source="guide"' in grade_prompt and 'source="code"' in grade_prompt
    # Rubric points resolve to the named documents, so the feedback shows them as sources.
    paths = {s.path for s in g.sources}
    assert {"rag-evals-guardrails.md", "ranking.py"} <= paths

    conn = sqlite3.connect(runtime.settings.progress_db)
    try:
        rows = conn.execute("SELECT topic, style, difficulty, question FROM answers").fetchall()
    finally:
        conn.close()
    assert rows == [("rag", "technical", "basic", g.prompt)]


def test_a_missing_source_falls_back_to_search_and_the_model_answer(runtime, tmp_path):
    bank = load_bank(_fixture_bank(tmp_path))
    q = bank.get("langgraph-debugging-01")
    retrieved, missing = ground(runtime, q)
    assert missing == 1
    assert retrieved[-1].chunk.id == reference_chunk_id(q.id)
    assert any(r.chunk.path == "graphs.md" for r in retrieved[:-1])
    question = q.to_question(retrieved)
    ids = [p.chunk_id for p in question.rubric]
    assert ids[2] == reference_chunk_id(q.id)  # the source the index does not have
    assert ids[0] != reference_chunk_id(q.id)
    assert {r.chunk.id for r in retrieved} >= set(ids)


def test_a_bank_session_does_not_repeat_a_question_and_follows_the_difficulty(runtime, tmp_path):
    bank = _fixture_bank(tmp_path)
    runtime.settings.question_bank = bank
    model = DocGroundedChat()
    opts = _bank_options(bank, ["rag"], ["technical"], "advanced")
    summary = run_scripted(
        runtime,
        [
            "Hybrid search fuses dense and sparse rankings.",
            "A checkpointer saves graph state per thread.",
        ],
        2,
        model=model,
        options=opts,
    )
    prompts = [q.prompt for q in summary.questions]
    # advanced first, then the only other rag question rather than the same one again
    assert prompts == [
        "Why fuse rankings rather than raw similarity scores?",
        "How does hybrid search combine dense and sparse retrieval?",
    ]
    assert [q.difficulty for q in summary.questions] == ["advanced", "basic"]
    assert len(model.seen) == 2  # two grades, no question writing


def test_bank_sessions_pause_and_resume_like_generated_ones(runtime, tmp_path):
    bank = _fixture_bank(tmp_path)
    runtime.settings.question_bank = bank
    model = DocGroundedChat()
    session = ScreenerSession(runtime, model=model)
    try:
        sid = session.start(1, _bank_options(bank, ["langgraph"]))
        pending = session.pending(sid)
        assert isinstance(pending, PendingPrompt)
        assert pending.prompt == "A paused graph never resumes after a restart. Why?"
        assert model.seen == []
    finally:
        session.close()
    # A fresh session object (a restart) finishes it from the checkpoint.
    summary = run_scripted(
        runtime,
        ["Structured output validates replies against a schema."],
        1,
        session_id=sid,
        model=model,
    )
    assert summary.questions[0].style == "debugging"
    assert len(model.seen) == 1


def test_generation_stays_the_default_and_old_options_mean_generate(tmp_path):
    from slop_academy.config import Settings

    assert Settings().screener_questions == "generate"
    assert session_options().questions == "generate"
    assert SessionOptions.from_dict({"topics": ["rag"]}).questions == "generate"
    opts = _bank_options(_fixture_bank(tmp_path), ["rag"])
    assert SessionOptions.from_dict(opts.to_dict()) == opts


def test_bank_options_are_validated(tmp_path):
    bank = _fixture_bank(tmp_path)
    with pytest.raises(ScreenerError, match="no design question on mcp"):
        _bank_options(bank, ["mcp"], ["design"])
    with pytest.raises(ScreenerError, match="question bank not found"):
        session_options(questions="bank", bank=tmp_path / "nope.yaml")
    with pytest.raises(ScreenerError, match="unknown question source"):
        session_options(questions="bank-ish")
    # the shipped bank has a question for every topic
    for topic in TOPIC_NAMES:
        assert _bank_options(BANK_PATH, [topic]).questions == "bank"


@pytest.mark.parametrize("value", ["", "  "])
def test_an_empty_bank_setting_means_the_shipped_bank(tmp_path, monkeypatch, value):
    # An empty SLOP_QUESTION_BANK, in the environment or in .env, must not name the current
    # directory as the bank file.
    from slop_academy.config import Settings

    monkeypatch.setenv("SLOP_QUESTION_BANK", value)
    settings = Settings()
    assert settings.question_bank is None
    assert _bank_options(settings.question_bank, ["rag"]).questions == "bank"
    monkeypatch.delenv("SLOP_QUESTION_BANK")
    (tmp_path / ".env").write_text("SLOP_QUESTION_BANK=\n", encoding="utf-8")
    assert Settings().question_bank is None


def test_cli_bank_flag_and_setting(tmp_path, monkeypatch):
    from slop_academy.cli import app
    from slop_academy.config import reset_settings_cache

    bank = _fixture_bank(tmp_path)
    monkeypatch.setenv("SLOP_QUESTION_BANK", str(bank))
    reset_settings_cache()
    runner = CliRunner()
    # The bank is checked before anything is loaded: mcp has no question in this bank.
    result = runner.invoke(app, ["screener", "--bank", "--topic", "mcp"])
    assert isinstance(result.exception, ScreenerError)
    assert "question bank has no" in str(result.exception)
    assert result.exception.exit_code == 8
    # A bank that cannot be loaded exits with the question bank's own code, as it would
    # if the same error surfaced inside the session.
    monkeypatch.setenv("SLOP_QUESTION_BANK", str(tmp_path / "missing.yaml"))
    reset_settings_cache()
    result = runner.invoke(app, ["screener", "--bank", "--topic", "mcp"])
    assert isinstance(result.exception, ScreenerError)
    assert result.exception.exit_code == 2
    monkeypatch.setenv("SLOP_QUESTION_BANK", str(bank))
    monkeypatch.setenv("SLOP_SCREENER_QUESTIONS", "bank")
    reset_settings_cache()
    result = runner.invoke(app, ["screener", "--topic", "mcp"])
    assert "question bank has no" in str(result.exception)
    # --generate overrides the setting: the bank is not consulted, the usual check applies
    result = runner.invoke(app, ["screener", "--generate", "--topic", "mcp", "-s", "code-reading"])
    assert isinstance(result.exception, ScreenerError)
    assert "no question fits" in str(result.exception)


def test_web_sessions_can_draw_from_the_bank(runtime, settings, tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from slop_academy.web.app import create_app

    settings.question_bank = _fixture_bank(tmp_path)
    monkeypatch.setattr("slop_academy.runtime.build_runtime", lambda s, **k: _NoClose(runtime))
    monkeypatch.setattr("slop_academy.vram.preflight", lambda s, warn=None: None)
    monkeypatch.setattr(
        "slop_academy.screener.graph.langchain_chat_model", lambda *a, **k: DocGroundedChat()
    )
    with TestClient(create_app(settings)) as client:
        bad = client.post("/api/screener/sessions", json={"questions_from": "oracle"})
        assert bad.status_code == 422 and "unknown question source" in bad.text
        bad = client.post(
            "/api/screener/sessions", json={"questions_from": "bank", "topics": ["mcp"]}
        )
        assert bad.status_code == 422 and "question bank has no" in bad.text
        ok = client.post(
            "/api/screener/sessions", json={"questions_from": "bank", "topics": ["rag"]}
        )
        assert ok.status_code == 202
        sid = ok.json()["session_id"]
        job = wait(client, ok.json()["job"]["id"])
        assert job["status"] == "done", job["error"]
        state = client.get(f"/api/screener/sessions/{sid}").json()
        assert state["pending"]["prompt"] in {
            "How does hybrid search combine dense and sparse retrieval?",
            "Why fuse rankings rather than raw similarity scores?",
        }
    store = ProgressStore(settings.progress_db)
    try:
        info = store.get_session(sid)
    finally:
        store.close()
    assert info is not None and info.options.questions == "bank"
