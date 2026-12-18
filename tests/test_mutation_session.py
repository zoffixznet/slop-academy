"""The screener session layer, written against the mutants `make mutate` found alive in
`screener/session.py`: grade entries read back from old and new checkpoints, the plain-text
rendering the CLI prints, the validation messages, the spans around each graph step, and the
checkpoint readers. Fakes only."""

from __future__ import annotations

import pytest
import yaml
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from slop_academy import tracing
from slop_academy.config import Settings
from slop_academy.errors import SessionNotFound
from slop_academy.screener.progress import SessionOptions
from slop_academy.screener.session import (
    GradeFeedback,
    GradePoint,
    GradeSource,
    PendingPrompt,
    ScreenerError,
    ScreenerSession,
    SessionSummary,
    _grade_feedback,
    graded_turns,
    render_grade,
    render_prompt,
    render_summary,
    run_interactive,
    run_scripted,
    session_options,
    session_view,
)
from test_mutation_bank import _question
from test_screener import DocGroundedChat

KNOWN = "abcdef012345"  # a chunk id the entry's sources know
OTHER = "fedcba543210"


# --- grade entries read back from a checkpoint ----------------------------------------------


def _legacy_entry(**overrides) -> dict:
    entry = {
        "topic": "rag",
        "style": "technical",
        "prompt": "What is RRF?",
        "score": 3,
        "covered": [f"fuses rankings {KNOWN}"],
        "missed": [f"no weights (chunk_id: {OTHER})"],
        "citations": [
            {"chunk_id": KNOWN},
            {
                "chunk_id": OTHER,
                "quote": "rank fusion",
                "source": "guide",
                "path": "g.md",
                "heading": "Fusion",
                "url": "https://example.com/g",
            },
        ],
    }
    entry.update(overrides)
    return entry


def test_a_legacy_entry_fills_missing_citation_fields_with_empty_values():
    g = _grade_feedback(_legacy_entry())
    assert g.sources == [
        GradeSource(n=1, chunk_id=KNOWN, quote="", source="", path="", heading="", url=None),
        GradeSource(
            n=2,
            chunk_id=OTHER,
            quote="rank fusion",
            source="guide",
            path="g.md",
            heading="Fusion",
            url="https://example.com/g",
        ),
    ]
    assert g.answer_sources == [1, 2]
    # a bare known id is scrubbed from a prose point; a labelled one also names its source
    assert g.covered == [GradePoint(text="fuses rankings", source=None)]
    assert g.missed == [GradePoint(text="no weights", source=2)]


def test_missing_feedback_and_model_answer_read_as_empty():
    g = _grade_feedback(_legacy_entry())
    assert (g.notes, g.summary, g.model_answer) == ("", "", "")
    assert g.follow_up is None and g.follow_up_answer is None and g.difficulty is None


def test_known_ids_are_scrubbed_from_every_piece_of_prose():
    entry = _legacy_entry(
        summary=f"Good answer {KNOWN}.",
        feedback=f"Covers fusion {KNOWN}.",
        model_answer=f"Fuse the ranks {KNOWN}.",
    )
    g = _grade_feedback(entry)
    assert g.summary == "Good answer."
    assert g.notes == "Covers fusion."
    assert g.model_answer == "Fuse the ranks."


def test_the_follow_up_question_is_taken_out_of_the_notes():
    entry = _legacy_entry(
        feedback="Fine answer.\n\nFollow-up question: Why fuse?",
        follow_up="Why fuse?",
    )
    g = _grade_feedback(entry)
    assert g.notes == "Fine answer."
    assert g.follow_up == "Why fuse?"


def test_a_structured_entry_keeps_its_sources_and_answer_sources():
    entry = {
        "topic": "rag",
        "style": "design",
        "difficulty": "advanced",
        "prompt": "Design it.",
        "score": 4,
        "summary": "",
        "covered": [{"point": f"uses RRF {KNOWN}", "source": 1}],
        "missed": [{"point": "caches nothing"}],
        "feedback": "Solid. Clear.",
        "model_answer": "RRF.",
        "sources": [{"n": 1, "chunk_id": KNOWN, "quote": "q"}, {"n": 2, "chunk_id": OTHER}],
        "answer_sources": [2],
        "follow_up_answer": "my reply",
    }
    g = _grade_feedback(entry)
    assert g.answer_sources == [2]
    assert g.covered == [GradePoint(text="uses RRF", source=1)]
    assert g.missed == [GradePoint(text="caches nothing", source=None)]
    assert g.summary == "Solid. Clear."  # empty summary falls back to the notes
    assert g.follow_up_answer == "my reply" and g.difficulty == "advanced"


# --- rendering --------------------------------------------------------------------------------


def _feedback(**overrides) -> GradeFeedback:
    g = GradeFeedback(
        topic="rag",
        style="technical",
        prompt="What is RRF?\nIn one line.",
        score=4,
        summary="Good.",
        covered=[GradePoint("fuses ranks", 1), GradePoint("no weights")],
        missed=[GradePoint("tie handling", 2)],
        notes="Mostly right.",
        model_answer="Reciprocal rank fusion.",
        sources=[
            GradeSource(
                1, KNOWN, quote="1 / (k + rank)", source="guide", path="g.md", heading="RRF"
            ),
            GradeSource(2, OTHER),
        ],
        answer_sources=[1, 2],
        follow_up="And ties?",
        follow_up_answer="Stable sort.",
        difficulty="basic",
    )
    return GradeFeedback(**{**g.__dict__, **overrides})


FULL = """\
score: 4/5  Good.

covered:
  + fuses ranks [1]
  + no weights
missed:
  - tie handling [2]

follow-up: And ties?
your reply: Stable sort.

model answer: Reciprocal rank fusion. [1] [2]

sources:
  [1] guide:g.md > RRF
      "1 / (k + rank)"
  [2] fedcba543210

grader notes: Mostly right."""


def test_a_full_grade_renders_every_section_in_order():
    assert render_grade(_feedback()) == FULL


def test_an_empty_grade_renders_placeholders_only():
    g = _feedback(
        summary="",
        covered=[],
        missed=[],
        notes="",
        model_answer="",
        sources=[],
        answer_sources=[],
        follow_up=None,
    )
    assert render_grade(g) == "score: 4/5\n\ncovered:\n  (nothing yet)\nmissed:\n  (nothing)"


def test_the_follow_up_can_be_left_out_of_a_grade():
    text = render_grade(_feedback(), show_follow_up=False)
    assert "follow-up" not in text and "your reply" not in text


def _prompt(kind="question", previous=None, difficulty="basic") -> PendingPrompt:
    return PendingPrompt(
        kind=kind,
        topic="rag",
        style="technical",
        prompt="Next?",
        question_index=2,
        questions_target=3,
        previous=previous,
        difficulty=difficulty,
    )


def test_a_question_after_a_grade_without_follow_up_shows_that_grade_first():
    prev = _feedback(follow_up=None, follow_up_answer=None)
    text = render_prompt(_prompt(previous=prev))
    assert text == render_grade(prev, show_follow_up=False) + (
        "\n\n[rag / technical / basic] question 2/3\nNext?"
    )


def test_a_follow_up_prompt_shows_its_grade_without_the_follow_up_line():
    text = render_prompt(_prompt(kind="follow_up", previous=_feedback()))
    assert text == render_grade(_feedback(), show_follow_up=False) + (
        "\n\n[rag / technical / basic] follow-up\nNext?"
    )


def test_a_question_after_a_follow_up_round_does_not_repeat_the_grade():
    assert render_prompt(_prompt(previous=_feedback())) == (
        "[rag / technical / basic] question 2/3\nNext?"
    )


def test_a_summary_lists_each_question_and_shows_an_unshown_last_grade():
    last = _feedback(follow_up=None, prompt="")
    s = SessionSummary("sid", [_feedback(), last], mean_score=3.5)
    assert render_summary(s) == "\n".join(
        [
            render_grade(last),
            "",
            "session complete: 2 question(s)",
            "mean score: 3.5/5",
            "- [rag/technical/basic] 4/5: What is RRF?",
            "- [rag/technical/basic] 4/5: ",
        ]
    )


def test_a_summary_after_a_follow_up_round_and_without_scores():
    s = SessionSummary("sid", [_feedback(difficulty=None)], mean_score=None)
    assert (
        render_summary(s) == "session complete: 1 question(s)\n- [rag/technical] 4/5: What is RRF?"
    )
    assert render_summary(SessionSummary("sid", [], None)) == "session complete: 0 question(s)"


# --- session options --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        (
            {"topics": ["rag", "cobol", "fortran"]},
            "unknown topic cobol, fortran; choose from langchain, langgraph, pydantic-ai, adk, "
            "rag, evals, structured-output, guardrails, tracing, vram, mcp, multi-agent, "
            "agent-memory, streaming, production, judge-statistics",
        ),
        (
            {"styles": ["haiku", "limerick"]},
            "unknown question style haiku, limerick; choose from recruiter, technical, "
            "debugging, design, code-reading",
        ),
        (
            {"difficulty": "expert"},
            "unknown difficulty 'expert'; choose from auto, basic, intermediate, advanced",
        ),
        (
            {"topics": ["mcp", "multi-agent"], "styles": ["code-reading"]},
            "no question fits: mcp, multi-agent cannot be asked as code-reading (the repository "
            "has no code of its own for these topics)",
        ),
        (
            {"questions": "oracle"},
            "unknown question source 'oracle'; choose from generate, bank",
        ),
    ],
)
def test_session_option_errors_name_the_problem_and_the_choices(kwargs, message):
    with pytest.raises(ScreenerError) as err:
        session_options(**kwargs)
    assert err.value.message == message


def test_a_bank_session_must_have_a_question_for_the_chosen_styles(tmp_path):
    bank = tmp_path / "bank.yaml"
    bank.write_text(yaml.safe_dump({"questions": [_question()]}), encoding="utf-8")
    assert session_options(questions="bank", bank=bank, topics=["rag"]).questions == "bank"
    with pytest.raises(ScreenerError) as err:
        session_options(questions="bank", bank=bank, topics=["rag", "evals"], styles=["design"])
    assert err.value.message == "the question bank has no design question on rag, evals"


def test_a_generated_session_never_reads_the_bank(tmp_path):
    opts = session_options(questions="generate", bank=tmp_path / "missing.yaml")
    assert opts == SessionOptions(questions="generate")


# --- driving and reading sessions ----------------------------------------------------------------


@pytest.fixture
def exporter():
    exp = InMemorySpanExporter()
    tracing.configure_tracing(Settings(), exporter=exp)
    yield exp
    tracing.shutdown_tracing()


def _steps(exporter) -> list[dict]:
    return [
        {k: v for k, v in s.attributes.items() if not k.startswith("openinference.")}
        for s in exporter.get_finished_spans()
        if s.name == "screener.step"
    ]


def test_each_answer_runs_in_a_screener_step_span(runtime, exporter):
    with ScreenerSession(runtime, model=DocGroundedChat()) as session:
        assert session.rt is runtime
        sid = session.start(1)
        session.pending(sid)
        session.answer(sid, "four words of answer")
    start, answer = _steps(exporter)
    assert start == {"session_id": sid, "step": "start"}
    assert answer == {"session_id": sid, "step": "answer", "chars": 20}


def test_answering_with_nothing_pending_names_the_session(runtime):
    with ScreenerSession(runtime, model=DocGroundedChat()) as session:
        sid = session.start(1)
        with pytest.raises(ScreenerError) as err:
            session.answer(sid, "Hybrid search fuses dense and sparse rankings.")
    assert err.value.message == f"session {sid!r} has no pending question to answer"


def test_every_graph_run_writes_its_checkpoints_synchronously(runtime):
    with ScreenerSession(runtime, model=DocGroundedChat()) as session:
        seen: list[dict] = []
        invoke = session.graph.invoke

        def spy(*args, **kwargs):
            seen.append(kwargs)
            return invoke(*args, **kwargs)

        session.graph.invoke = spy
        sid = session.start(1)
        session.pending(sid)
    assert [k["durability"] for k in seen] == ["sync"]


def _crash_mid_grade(runtime) -> str:
    """A session whose last run stopped inside the grade node (Ctrl-C during the model call)."""
    with ScreenerSession(runtime, model=DocGroundedChat(interrupt_grade=True)) as session:
        sid = session.start(1)
        session.pending(sid)
        with pytest.raises(KeyboardInterrupt):
            session.answer(sid, "A checkpointer saves graph state per thread.")
    return sid


def test_a_run_stopped_inside_a_node_continues_in_a_continue_span(runtime, exporter):
    sid = _crash_mid_grade(runtime)
    view = session_view(runtime.settings, sid)
    assert view.pending is None and view.summary is None and view.info.session_id == sid
    with ScreenerSession(runtime, model=DocGroundedChat()) as session:
        result = session.pending(sid)
    assert isinstance(result, SessionSummary)
    assert _steps(exporter)[-1] == {"session_id": sid, "step": "continue"}


def test_unknown_sessions_name_the_id(runtime):
    for read in (session_view, graded_turns):
        with pytest.raises(SessionNotFound) as err:
            read(runtime.settings, "nope")
        assert err.value.message == "no screener session 'nope'"


def test_a_turn_waiting_on_its_follow_up_is_already_graded(runtime):
    model = DocGroundedChat(
        grades=[
            {
                "score": 2,
                "summary": "Thin.",
                "covered": [1],
                "missed": [],
                "feedback": "thin",
                "model_answer": "more",
                "citations": [],
                "follow_up": "Why?",
            }
        ]
    )
    opts = SessionOptions(difficulty="advanced")
    with ScreenerSession(runtime, model=model) as session:
        sid = session.start(1, opts)
        session.pending(sid)
        pending = session.answer(sid, "Structured output validates replies against a schema.")
    assert isinstance(pending, PendingPrompt) and pending.kind == "follow_up"
    (turn,) = graded_turns(runtime.settings, sid)
    assert (turn.index, turn.grade.score) == (1, 2)
    assert turn.answer == "Structured output validates replies against a schema."
    assert turn.difficulty == "advanced"


def test_interactive_sessions_keep_their_options_and_prompt_for_answers(runtime):
    prompts: list[str] = []
    printed: list[str] = []

    def answer(prompt: str) -> str:
        prompts.append(prompt)
        return "an answer"

    out = run_interactive(
        runtime,
        None,
        1,
        answer,
        printed.append,
        model=DocGroundedChat(),
        options=SessionOptions(topics=("vram",), difficulty="advanced"),
    )
    assert out.paused is False
    assert prompts == ["your answer> "]
    assert out.summary.questions[0].topic == "vram"
    assert out.summary.questions[0].difficulty == "advanced"
    assert printed[0].startswith("[vram / ")


def test_scripted_sessions_say_when_the_answers_run_out(runtime):
    with pytest.raises(ScreenerError) as err:
        run_scripted(runtime, [], 1, model=DocGroundedChat())
    assert err.value.message == "ran out of scripted answers before the session finished"
