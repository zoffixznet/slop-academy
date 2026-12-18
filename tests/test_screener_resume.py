"""Screener resume paths, through `slop screener` and the session API: scripted answer files
(text and YAML), running out of answers and resuming, resuming a finished or unknown
session, Ctrl-C in the interactive loop, and reading a session back without a model."""

from __future__ import annotations

import json

import pytest
from rich.console import Console
from typer.testing import CliRunner

from slop_academy import cli
from slop_academy.cli import _read_answers, app
from slop_academy.errors import SessionNotFound
from slop_academy.screener.session import (
    PendingPrompt,
    ScreenerSession,
    SessionSummary,
    peek,
    run_interactive,
    run_scripted,
    session_view,
    topic_progress,
)
from test_screener import DocGroundedChat


class NoClose:
    def __init__(self, rt):
        self.rt = rt

    def __enter__(self):
        return self.rt

    def __exit__(self, *exc):
        return False


@pytest.fixture
def screener_cli(runtime, monkeypatch):
    """`slop screener` on the fixture runtime with a doc-grounded fake model per session."""
    models: list[DocGroundedChat] = []
    options = {}

    def model_factory(*a, **k):
        models.append(DocGroundedChat(**options))
        return models[-1]

    monkeypatch.setattr("slop_academy.runtime.build_runtime", lambda *a, **k: NoClose(runtime))
    monkeypatch.setattr("slop_academy.screener.graph.langchain_chat_model", model_factory)
    monkeypatch.setattr(cli, "vram_preflight", lambda *a, **k: None)
    monkeypatch.setattr(cli, "console", Console(width=250))
    monkeypatch.setattr(cli, "err", Console(stderr=True, width=250))
    return models, options


def invoke(*args, **kw):
    return CliRunner().invoke(app, list(args), **kw)


def test_read_answers_text_and_yaml(tmp_path):
    text = tmp_path / "a.txt"
    text.write_text("first answer\nspans two lines\n---\n\n---\nsecond\n")
    assert _read_answers(text) == ["first answer\nspans two lines", "second"]
    yml = tmp_path / "a.yaml"
    yml.write_text("- one\n- 2\n")
    assert _read_answers(yml) == ["one", "2"]


def test_the_answers_file_help_names_both_formats():
    """`slop screener --help` is where a scripted run starts, so it says what the file holds."""
    import typer

    screener = typer.main.get_command(app).commands["screener"]
    (help_text,) = [p.help for p in screener.params if p.name == "answers_file"]
    assert all(s in help_text for s in (".yaml", ".yml", ".json", "only ---"))


def test_scripted_session_out_of_answers_then_resumed(screener_cli, tmp_path):
    one = tmp_path / "one.txt"
    one.write_text("Dense and sparse rankings get fused.\n")
    res = invoke("screener", "-q", "2", "--answers-file", str(one), "--json")
    assert res.exit_code == 0, res.output
    paused = json.loads(res.stdout)
    assert paused["status"] == "paused" and paused["pending"]
    sid = paused["session_id"]

    # Plain-text mode prints the resume hint instead.
    res = invoke("screener", "-q", "2", "--answers-file", str(one))
    assert "out of scripted answers; resume with `./slop screener --resume" in res.output
    assert "> Dense and sparse rankings get fused." in res.output and "question 1/2" in res.output
    # A scripted run gets exactly the options it was given, first session or not.
    assert "First session" not in res.output

    two = tmp_path / "two.yaml"
    two.write_text("- A checkpointer keeps thread state.\n- an answer nobody asked for\n")
    res = invoke("screener", "--resume", sid, "--answers-file", str(two), "--json")
    assert res.exit_code == 0, res.output
    done = json.loads(res.stdout)
    assert done == {**done, "session_id": sid, "status": "complete", "mean_score": 4.0}
    assert len(done["questions"]) == 2


def test_resuming_a_finished_session_prints_its_summary(screener_cli, tmp_path, runtime):
    models, _ = screener_cli
    summary = run_scripted(
        runtime, ["Hybrid search fuses dense and sparse rankings."], 1, model=DocGroundedChat()
    )
    answers = tmp_path / "x.txt"
    answers.write_text("unused\n")
    res = invoke("screener", "--resume", summary.session_id, "--answers-file", str(answers))
    assert res.exit_code == 0, res.output
    assert f"session id: {summary.session_id}" in res.output
    assert all(m.calls == 0 for m in models)  # nothing re-ran


def test_resuming_an_unknown_session_is_a_clean_error(screener_cli, tmp_path):
    answers = tmp_path / "x.txt"
    answers.write_text("unused\n")
    res = invoke("screener", "--resume", "nope", "--answers-file", str(answers))
    assert res.exit_code != 0
    assert isinstance(res.exception, SessionNotFound) and res.exception.exit_code == 8


def test_list_sessions(screener_cli, runtime):
    res = invoke("screener", "--list")
    assert res.exit_code == 0 and "session" in res.output
    summary = run_scripted(
        runtime, ["A checkpointer saves graph state per thread."], 1, model=DocGroundedChat()
    )
    res = invoke("screener", "--list")
    assert summary.session_id in res.output


def test_interactive_ctrl_c_saves_and_resume_finishes(screener_cli):
    models, options = screener_cli
    options["interrupt_grade"] = True
    res = invoke("screener", "-q", "2", input="Dense and sparse rankings get fused.\n")
    assert res.exit_code == 130
    # A learner with no graded answer yet starts at the basics, and is told so.
    assert "First session: basic technical questions on rag, evals" in res.output
    assert "session saved; resume with `./slop screener --resume" in res.output
    sid = res.output.split("--resume ")[1].split("`")[0]

    options.clear()
    res = invoke("screener", "--resume", sid, input="A checkpointer keeps thread state.\n")
    assert res.exit_code == 0, res.output
    # The cut-off grade re-ran, then question 2 was asked, answered and graded.
    assert "question 2/2" in res.output and "score: 4/5" in res.output
    assert models[-1].calls == 3


def test_interactive_session_shows_each_grade_before_the_next_question(runtime):
    shown: list[str] = []
    answers = iter(["Dense and sparse rankings get fused.", "A checkpointer keeps thread state."])
    outcome = run_interactive(
        runtime,
        None,
        2,
        input_fn=lambda _: next(answers),
        output_fn=shown.append,
        model=DocGroundedChat(),
    )
    assert not outcome.paused and isinstance(outcome.summary, SessionSummary)
    second_prompt = shown[1]
    assert second_prompt.startswith("score: 4/5") and "question 2/2" in second_prompt


def test_run_interactive_and_run_scripted_resume_by_id(runtime):
    with ScreenerSession(runtime, model=DocGroundedChat()) as session:
        sid = session.start(1)
        assert isinstance(session.pending(sid), PendingPrompt)
        assert [s.session_id for s in session.list_sessions()] == [sid]
    shown: list[str] = []
    outcome = run_interactive(
        runtime,
        sid,
        99,
        input_fn=lambda _: "A checkpointer saves graph state per thread.",
        output_fn=shown.append,
        model=DocGroundedChat(),
    )
    assert outcome.session_id == sid and outcome.summary is not None
    assert "session complete: 1 question(s)" in shown[-1]

    with ScreenerSession(runtime, model=DocGroundedChat()) as session:
        sid2 = session.start(1)
    summary = run_scripted(
        runtime,
        ["Structured output validates replies against a schema."],
        5,
        session_id=sid2,
        model=DocGroundedChat(),
    )
    assert summary.session_id == sid2 and len(summary.questions) == 1


def test_unknown_session_id_raises_session_not_found(runtime):
    with ScreenerSession(runtime, model=DocGroundedChat()) as session:
        with pytest.raises(SessionNotFound, match="no screener session 'missing'"):
            session.resume("missing")
        with pytest.raises(SessionNotFound):
            session.pending("missing")


def test_reading_a_session_back_without_a_model(runtime):
    model = DocGroundedChat()
    with ScreenerSession(runtime, model=model) as session:
        sid = session.start(2)
        view = session_view(runtime.settings, sid)
        assert not view.started and peek(runtime.settings, sid) is None
        first = session.pending(sid)
        session.answer(sid, "Tracing records spans with timings per step.")
    calls = model.calls

    view = session_view(runtime.settings, sid)
    assert view.started and len(view.history) == 1
    pending = peek(runtime.settings, sid)
    assert isinstance(pending, PendingPrompt) and pending.question_index == 2
    assert pending.prompt and first.prompt
    assert model.calls == calls  # peeking never calls the model

    with ScreenerSession(runtime, model=DocGroundedChat()) as session:
        done = session.answer(sid, "Hybrid search fuses dense and sparse rankings.")
        assert isinstance(done, SessionSummary)
        again = session.pending(sid)  # a finished session reports its summary
        assert isinstance(again, SessionSummary) and again.mean_score == done.mean_score
    assert isinstance(peek(runtime.settings, sid), SessionSummary)
    assert sum(s.attempts for s in topic_progress(runtime).values()) == 2


def test_progress_command_after_a_session(screener_cli, runtime):
    run_scripted(
        runtime,
        ["Guardrails redact PII and block prompt injection."],
        1,
        model=DocGroundedChat(score=3),
    )
    res = invoke("progress")
    assert res.exit_code == 0, res.output
    assert "3.0" in res.output and "weak spots:" in res.output
    data = json.loads(invoke("progress", "--json").stdout)
    assert sum((t or {}).get("attempts", 0) for t in data["topics"].values()) == 1
