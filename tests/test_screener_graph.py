"""How the screener graph is put together: compiled from settings alone with its dependencies
passed as run context, edges read from the route functions' Literal return types, and the
history kept by an append reducer."""

from __future__ import annotations

from types import SimpleNamespace

from slop_academy.screener import graph as screener_graph
from slop_academy.screener.graph import ScreenerContext, build_graph, session_config
from slop_academy.screener.session import (
    PendingPrompt,
    ScreenerSession,
    SessionSummary,
    graded_turns,
    session_view,
)
from test_screener import DocGroundedChat


def test_reading_a_session_needs_only_the_data_paths(runtime, monkeypatch):
    with ScreenerSession(runtime, model=DocGroundedChat()) as session:
        sid = session.start(2)
        session.pending(sid)
        session.answer(sid, "first answer")

    def no_model(*a, **k):
        raise AssertionError("reading a checkpoint must not build a chat model")

    monkeypatch.setattr(screener_graph, "langchain_chat_model", no_model)
    # No guardrails, no retriever, no model: the paths are all a read needs.
    paths = SimpleNamespace(
        checkpoints_db=runtime.settings.checkpoints_db, progress_db=runtime.settings.progress_db
    )
    view = session_view(paths, sid)
    assert isinstance(view.pending, PendingPrompt) and view.pending.question_index == 2
    assert [t.index for t in graded_turns(paths, sid)] == [1]


def test_the_graph_takes_its_dependencies_as_run_context(runtime):
    graph, conn = build_graph(runtime.settings)
    try:
        assert graph.builder.context_schema is ScreenerContext
    finally:
        conn.close()
    with ScreenerSession(runtime, model=DocGroundedChat()) as session:
        assert session.context.rt is runtime


def test_conditional_edges_come_from_the_route_literals(runtime):
    graph, conn = build_graph(runtime.settings)
    try:
        edges = {(e.source, e.target) for e in graph.get_graph().edges if e.conditional}
    finally:
        conn.close()
    assert edges == {
        ("grade", "follow_up_ask"),
        ("grade", "record"),
        ("record", "pick_topic"),
        ("record", "summarize"),
    }


def test_history_gets_one_entry_per_question_across_a_resume(runtime):
    with ScreenerSession(runtime, model=DocGroundedChat()) as session:
        sid = session.start(2)
        q1 = session.pending(sid)
        q2 = session.answer(sid, "first answer")
    assert isinstance(q2, PendingPrompt)

    with ScreenerSession(runtime, model=DocGroundedChat()) as session:
        done = session.answer(sid, "second answer")
        history = session.graph.get_state(session_config(sid)).values["history"]
    assert isinstance(done, SessionSummary)
    assert [h["prompt"] for h in history] == [q1.prompt, q2.prompt]
    assert [q.prompt for q in done.questions] == [q1.prompt, q2.prompt]


def test_a_run_reports_interrupts_apart_from_the_state(runtime):
    with ScreenerSession(runtime, model=DocGroundedChat()) as session:
        sid = session.start(1)
        out = session._run(
            {
                "session_id": sid,
                "questions_target": 1,
                "questions_asked": 0,
                "history": [],
            },
            sid,
        )
    assert [i.value["kind"] for i in out.interrupts] == ["question"]
    assert out.value["session_id"] == sid and "__interrupt__" not in out.value


def _plain(value) -> bool:
    if isinstance(value, dict):
        return all(isinstance(k, str) and _plain(v) for k, v in value.items())
    if isinstance(value, list):
        return all(_plain(v) for v in value)
    return value is None or isinstance(value, str | int | float | bool)


def test_the_checkpoint_holds_only_plain_data(runtime):
    """Nodes store chunks, questions and grades as `model_dump()` dicts. A class instance in
    the state would load back only with a warning under LangGraph's default checkpoint
    serialiser, and as a bare dict (breaking attribute access) under its strict mode."""
    with ScreenerSession(runtime, model=DocGroundedChat()) as session:
        sid = session.start(2)
        session.pending(sid)
        session.answer(sid, "first answer")
        snapshots = list(session.graph.get_state_history(session_config(sid)))
    assert snapshots
    for snap in snapshots:
        bad = {k for k, v in snap.values.items() if not _plain(v)}
        assert not bad, f"non-plain values in the checkpoint after {snap.next}: {bad}"
        for interrupt in snap.interrupts:
            assert _plain(interrupt.value)
