"""The screener graph, written against the mutants `make mutate` found alive in
`screener/graph.py`: the log event every node writes, the follow-up interrupt, the retry loop
around structured output, dropping ungrounded grade citations, tidying a grade, and the
feedback entry built from a graded question. Fakes only."""

from __future__ import annotations

import json
import logging
import threading
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from slop_academy.logs import LOGGER_NAME
from slop_academy.schemas import (
    Chunk,
    Citation,
    Evidence,
    Grade,
    Question,
    RetrievedChunk,
    RubricPoint,
)
from slop_academy.screener import graph as g
from slop_academy.screener.progress import SessionOptions
from slop_academy.screener.session import (
    PendingPrompt,
    ScreenerSession,
    SessionSummary,
    run_scripted,
    session_options,
)
from slop_academy.screener.topics import TOPIC_NAMES, get_topic
from test_question_bank import _fixture_bank
from test_screener import DocGroundedChat


def _events(caplog) -> list[dict]:
    return [
        dict(r.slop)
        for r in caplog.records
        if getattr(r, "slop", None) and r.slop["event"].startswith("screener.")
    ]


def _chunk(id_: str, text: str, **kw) -> Chunk:
    return Chunk(
        id=id_, source=kw.pop("source", "docs"), path=kw.pop("path", "a.md"), text=text, **kw
    )


def _hit(chunk: Chunk, rank: int = 1) -> RetrievedChunk:
    return RetrievedChunk(chunk=chunk, score=0.5, rank=rank)


# --- a whole session -------------------------------------------------------------------------


def test_every_node_logs_its_event_and_a_follow_up_is_asked_for_the_right_question(runtime, caplog):
    caplog.set_level(logging.INFO, logger=LOGGER_NAME)
    grade = {
        "summary": "ok.",
        "covered": [1],
        "missed": [],
        "feedback": "fine",
        "model_answer": "m",
        "citations": [],
    }
    chat = DocGroundedChat(
        grades=[
            {**grade, "score": 3, "follow_up": None},
            {**grade, "score": 5, "follow_up": "And why?"},
        ]
    )
    # no code-reading: its fallback to another style would make the logged style vary
    opts = session_options(styles=["technical", "design", "debugging"])
    with ScreenerSession(runtime, model=chat) as session:
        sid = session.start(2, opts)
        first = session.pending(sid)
        second = session.answer(sid, "Structured output validates replies against a schema.")
        follow = session.answer(sid, "Guardrails redact PII and block prompt injection.")
        done = session.answer(sid, "Tracing records spans with timings per step.")
        state = session.graph.get_state(g.session_config(sid)).values

    assert isinstance(second, PendingPrompt) and second.question_index == 2
    assert second.previous is not None and second.previous.score == 3
    # The follow-up belongs to the second question and shows its grade.
    assert isinstance(follow, PendingPrompt)
    assert (follow.kind, follow.prompt) == ("follow_up", "And why?")
    assert (follow.question_index, follow.questions_target) == (2, 2)
    assert (follow.topic, follow.style, follow.difficulty) == (
        second.topic,
        second.style,
        second.difficulty,
    )
    assert follow.previous is not None and follow.previous.score == 5
    assert isinstance(done, SessionSummary) and done.mean_score == 4.0
    assert state["done"] is True
    assert state["clean_answer"] == "Guardrails redact PII and block prompt injection."
    assert state["question"]["topic"] == state["topic"]
    assert state["question"]["style"] == state["style"]
    # The question writer is asked with a fixed instruction after the system prompt.
    assert chat.seen[0][1].content == "Write the question and rubric now."

    events = _events(caplog)
    # how many chunks each retrieval kept depends on the topic drawn; the last one is in state
    hits = [e.pop("hits") for e in events if e["event"] == "screener.retrieve"]
    assert len(hits) == 2 and all(h > 0 for h in hits)
    assert hits[-1] == len(state["retrieved"])
    expected = []
    for n, (p, score) in enumerate(((first, 3), (second, 5)), start=1):
        expected += [
            {
                "event": "screener.pick_topic",
                "topic": p.topic,
                "style": p.style,
                "difficulty": p.difficulty,
            },
            {
                "event": "screener.retrieve",
                "topic": p.topic,
                "style": p.style,
                "verdict": "pass",
            },
            {"event": "screener.generate_question", "topic": p.topic, "llm_calls": 1},
            {
                "event": "screener.grade",
                "topic": p.topic,
                "score": score,
                "grader_score": score,
                "llm_calls": 1,
                "pii": "pass",
                "dropped_citations": 0,
                "dropped_points": 0,
                "non_answer": None,
            },
        ]
        if n == 2:
            expected.append({"event": "screener.follow_up", "topic": p.topic})
        expected.append({"event": "screener.record", "topic": p.topic, "score": score, "asked": n})
    expected.append({"event": "screener.summary", "session_id": sid, "questions": 2})
    assert events == expected


def test_a_bank_session_logs_the_question_it_picked_and_makes_no_writing_call(
    runtime, tmp_path, caplog
):
    caplog.set_level(logging.INFO, logger=LOGGER_NAME)
    bank = _fixture_bank(tmp_path)
    runtime.settings.question_bank = bank
    opts = session_options(["langgraph"], ["debugging"], "intermediate", "bank", bank)
    run_scripted(
        runtime,
        ["Hybrid search fuses dense and sparse rankings."],
        1,
        model=DocGroundedChat(),
        options=opts,
    )
    events = {e["event"]: e for e in _events(caplog)}
    assert events["screener.pick_topic"] == {
        "event": "screener.pick_topic",
        "topic": "langgraph",
        "style": "debugging",
        "difficulty": "intermediate",
        "bank_id": "langgraph-debugging-01",
    }
    retrieve = events["screener.retrieve"]
    assert retrieve["bank_id"] == "langgraph-debugging-01"
    assert retrieve["missing_sources"] == 1  # missing.md is not in the index
    assert (retrieve["topic"], retrieve["style"]) == ("langgraph", "debugging")
    assert events["screener.generate_question"] == {
        "event": "screener.generate_question",
        "topic": "langgraph",
        "llm_calls": 0,
    }


class _NamingChat(DocGroundedChat):
    """Writes a code-reading question that already names the file its rubric points at."""

    def with_structured_output(self, schema, *, method=None, include_raw=False, **kwargs):
        inner = super().with_structured_output(
            schema, method=method, include_raw=include_raw, **kwargs
        )
        if schema is not Question:
            return inner

        def name_the_file(out):
            text = "\n".join(m.content for m in self.seen[-1])
            path = text.split(' path="', 1)[1].split(":", 1)[0]
            q = out["parsed"].model_copy(update={"prompt": f"What does {path} do?"})
            return {**out, "parsed": q}

        return inner | name_the_file


def test_a_code_reading_question_that_names_its_file_is_not_given_the_reference_again(runtime):
    opts = session_options(["rag"], ["code-reading"])
    summary = run_scripted(
        runtime,
        ["A checkpointer saves graph state per thread."],
        1,
        model=_NamingChat(),
        options=opts,
    )
    prompt = summary.questions[0].prompt
    assert prompt.startswith("What does ") and prompt.endswith(".py do?")
    assert "Code:" not in prompt


# --- picking -----------------------------------------------------------------------------------


def test_eligible_topics_and_styles_respect_code_reading():
    topics, styles = g._eligible(SessionOptions(styles=("code-reading",)))
    assert styles == ["code-reading"]
    assert topics == [t for t in TOPIC_NAMES if get_topic(t).code_hint is not None]
    assert topics and len(topics) < len(TOPIC_NAMES)
    no_code = next(t for t in TOPIC_NAMES if get_topic(t).code_hint is None)
    assert g._style_for(get_topic(no_code), ["code-reading", "technical"]) == ["technical"]


# --- prompts and helpers -----------------------------------------------------------------------


def test_format_context_delimits_and_escapes_each_chunk():
    assert g._format_context([]) == "<documents>\n(no documents found)\n</documents>"
    doc = _chunk("d1", "see <doc> and </doc> here", title="Guide", heading="")
    code = _chunk(
        "c1", "def f(): ...", path="pkg/f.py", heading="f", source="repo", line_start=3, line_end=9
    )
    assert g._format_context([_hit(doc), _hit(code, 2)]) == (
        "<documents>\n"
        '<doc id="d1" source="docs" section="Guide">\n'
        "see &lt;doc> and &lt;/doc> here\n</doc>\n"
        '<doc id="c1" source="repo" section="f" path="pkg/f.py:L3-L9">\n'
        "def f(): ...\n</doc>\n"
        "</documents>"
    )


def test_retry_feedback_lists_every_problem():
    assert g._retry_feedback(["one", "two"]) == (
        "Your previous response was rejected: one; two. Fix these problems and respond again."
    )


def test_code_reference_names_at_most_two_code_locations():
    code = [
        _chunk("a", "x", path="pkg/a.py", heading="A.run", line_start=1, line_end=5),
        _chunk("b", "x", path="pkg/b.py", heading="", line_start=7, line_end=7),
        _chunk("c", "x", path="pkg/c.py", heading="c", line_start=2, line_end=4),
    ]
    md = _chunk("m", "x", path="guide.md")
    q = Question(
        topic="rag",
        style="code-reading",
        prompt="?",
        rubric=[
            RubricPoint(point=p, chunk_id=c)
            for p, c in [("p", "m"), ("q", "nope"), ("r", "a"), ("s", "a"), ("t", "b"), ("u", "c")]
        ],
    )
    hits = [_hit(c) for c in [md, *code]]
    assert g._code_reference(q, hits) == "pkg/a.py:L1-L5 (A.run); pkg/b.py:L7"
    assert g._is_code(_hit(code[0]))
    assert not g._is_code(_hit(_chunk("x", "t", path="notes.md", line_start=1, line_end=2)))
    assert not g._is_code(_hit(_chunk("y", "t", path="pkg/y.py")))


def test_invalid_ids_name_the_valid_ones():
    q = Question(
        topic="rag", style="technical", prompt="?", rubric=[RubricPoint(point="p", chunk_id="z")]
    )
    assert g._invalid_rubric_points(q, {"b", "a"}) == [
        "rubric chunk_id 'z' is not one of the retrieved documents (valid ids: a, b)"
    ]


def _grade(**kw) -> Grade:
    base = {
        "score": 3,
        "summary": "Good.",
        "covered": [],
        "missed": [],
        "feedback": "Notes.",
        "model_answer": "An answer.",
        "citations": [],
        "follow_up": None,
    }
    return Grade(**{**base, **kw})


def test_tidy_grade_keeps_the_last_rubric_point_and_scrubs_every_field():
    grade = _grade(
        covered=[1, 3, 4, 2],
        missed=[2],
        summary="Covers chunk abc123def456 well.",
        feedback="See abc123def456 for the details.",
        model_answer="Per abc123def456, it fuses.",
        follow_up="  ",
    )
    tidy = g._tidy_grade(grade, 3, {"abc123def456"})
    assert tidy.covered == [1, 3]
    assert tidy.missed == [2]
    assert "abc123def456" not in tidy.summary + tidy.feedback + tidy.model_answer
    assert tidy.follow_up is None
    # an empty summary falls back to the notes
    assert g._tidy_grade(_grade(summary=""), 1, set()).summary == "Notes."
    assert g._tidy_grade(_grade(), 2, set()).missed == [1, 2]


# --- the structured-output loop and grading ----------------------------------------------------


class _Scripted:
    """`with_structured_output` that returns scripted outputs and records each prompt."""

    def __init__(self, outs: list[dict]) -> None:
        self.outs = list(outs)
        self.seen: list[list] = []

    def with_structured_output(self, schema, *, method=None, include_raw=False):
        assert (method, include_raw) == ("json_schema", True)

        def invoke(messages):
            self.seen.append(list(messages))
            return self.outs.pop(0)

        return SimpleNamespace(invoke=invoke)


def _ok(obj) -> dict:
    return {"raw": AIMessage(content=obj.model_dump_json()), "parsed": obj, "parsing_error": None}


def test_structured_call_feeds_back_a_schema_error_with_the_raw_output():
    question = Question(topic="t", style="technical", prompt="?", rubric=[])
    chat = _Scripted(
        [{"raw": "not json", "parsed": None, "parsing_error": ValueError("x" * 400)}, _ok(question)]
    )
    out, calls = g._structured_call(chat, Question, [HumanMessage("go")], lambda q: [], 2)
    assert (out, calls) == (question, 2)
    retry = chat.seen[1]
    assert isinstance(retry[1], AIMessage) and retry[1].content == "not json"
    assert retry[2].content == g._retry_feedback(
        [f"output did not match the Question schema ({'x' * 300})"]
    )


@pytest.mark.parametrize(
    ("reply", "detail"),
    [
        (
            '{"topic": "words from the reply", "style": "chatty"}',
            "style: Input should be 'recruiter', 'technical', 'debugging', 'design' or "
            "'code-reading'; prompt: Field required; rubric: Field required",
        ),
        ("words from the reply, not JSON", "invalid JSON: Expecting value at line 1 column 1"),
    ],
)
def test_a_schema_error_names_the_fields_and_never_quotes_the_reply(reply, detail):
    """The parser's own message prints the whole completion. The problem fed back to the
    model, and raised once no attempt parses, is built from where and what went wrong."""
    from langchain_core.output_parsers import PydanticOutputParser

    with pytest.raises(Exception) as caught:
        PydanticOutputParser(pydantic_object=Question).parse(reply)
    assert "words from the reply" in str(caught.value)
    chat = _Scripted(
        [{"raw": AIMessage(content=reply), "parsed": None, "parsing_error": caught.value}]
    )
    with pytest.raises(g.ScreenerGenerationError) as exc:
        g._structured_call(chat, Question, [HumanMessage("go")], lambda q: [], 0)
    assert "words from the reply" not in str(exc.value)
    problem = f"output did not match the Question schema ({detail})"
    assert str(exc.value) == f"model never produced a valid Question: {[problem]}"


def test_structured_call_keeps_an_ai_message_and_falls_back_to_the_last_valid_object():
    first = Question(topic="t", style="technical", prompt="first", rubric=[])
    last = Question(topic="t", style="technical", prompt="last", rubric=[])
    chat = _Scripted([_ok(first), _ok(last)])
    raw = chat.outs[0]["raw"]
    out, calls = g._structured_call(chat, Question, [HumanMessage("go")], lambda q: ["bad"], 1)
    assert (out, calls) == (last, 2)
    assert chat.seen[1][1] is raw

    never = _Scripted([{"raw": "x", "parsed": None, "parsing_error": "boom"}])
    with pytest.raises(g.ScreenerGenerationError) as exc:
        g._structured_call(never, Question, [], lambda q: [], 0)
    assert str(exc.value) == (
        "model never produced a valid Question: ['output did not match the Question schema (boom)']"
    )


def test_grade_answer_drops_ungrounded_citations_and_redacts_the_answer():
    c1 = _chunk("aaa111bbb222", "Checkpoints store the state of each thread.")
    c2 = _chunk("ccc333ddd444", "Interrupts pause the graph.")
    q = Question(
        topic="langgraph",
        style="technical",
        prompt="?",
        rubric=[RubricPoint(point=p, chunk_id=c1.id) for p in ("one", "two", "three")],
    )
    misquoted = _grade(
        covered=[1, 3],
        missed=[2],
        evidence=[Evidence(point=1, quote="mail"), Evidence(point=3, quote="Mail")],
        citations=[
            Citation(chunk_id=c1.id, quote="the state of each thread"),
            Citation(chunk_id=c2.id, quote="never written there"),
            Citation(chunk_id="zzz", quote="anything"),
        ],
    )
    chat = _Scripted([_ok(misquoted), _ok(misquoted)])
    out = g.grade_answer(
        chat,
        q,
        [_hit(c1), _hit(c2, 2)],
        "mail jane.doe@example.com for the answer",
        topic="langgraph",
        style="technical",
        max_retries=1,
    )
    feedback = chat.seen[1][-1].content
    assert feedback == g._retry_feedback(
        [
            f"the quote for chunk {c2.id} does not appear in that chunk; copy a short span "
            "character for character from it",
            "citation chunk_id 'zzz' is not one of the retrieved documents "
            f"(valid ids: {c1.id}, {c2.id})",
        ]
    )
    assert out.llm_calls == 2
    assert out.dropped_citations == 2
    assert out.grade.citations == [Citation(chunk_id=c1.id, quote="the state of each thread")]
    assert (out.grade.covered, out.grade.missed) == ([1, 3], [2])
    assert "jane.doe@example.com" not in out.clean_answer
    assert out.pii_status == "warn"
    # the PII-free answer is what the grader saw
    assert out.clean_answer in chat.seen[0][1].content
    assert isinstance(chat.seen[0][0], SystemMessage)


def test_grade_answer_retries_twice_by_default():
    c1 = _chunk("aaa111bbb222", "text")
    q = Question(
        topic="t", style="technical", prompt="?", rubric=[RubricPoint(point="p", chunk_id=c1.id)]
    )
    bad = _grade(covered=[7])
    chat = _Scripted([_ok(bad)] * 4)
    out = g.grade_answer(
        chat, q, [_hit(c1)], "checkpoints keep thread state", topic="t", style="technical"
    )
    assert out.llm_calls == 3 and len(chat.outs) == 1


# --- the feedback entry ------------------------------------------------------------------------


def test_feedback_entry_numbers_sources_once_and_reads_old_string_points():
    a = {
        "id": "aaa111bbb222",
        "source": "langgraph",
        "path": "g.md",
        "heading": "H",
        "url": "u",
        "text": "A text",
    }
    b = {"id": "ccc333ddd444", "source": "repo", "path": "x.py", "text": "B text"}
    state = {
        "topic": "langgraph",
        "style": "technical",
        "difficulty": "basic",
        "question": {
            "prompt": "Why?",
            "rubric": [
                {"point": "first", "chunk_id": a["id"]},
                {"point": "second", "chunk_id": "unknown"},
            ],
        },
        "retrieved": [{"chunk": a, "score": 1.0, "rank": 1}, {"chunk": b, "score": 0.5, "rank": 2}],
        "grade": {
            "score": 4,
            "summary": "",
            "covered": [1, 9, "old point from [ccc333ddd444]"],
            "missed": [2, "old point with no source"],
            "feedback": "Notes on it.",
            "model_answer": "M",
            "citations": [
                {"chunk_id": a["id"], "quote": "A text"},
                {"chunk_id": "gone", "quote": "x"},
                {"chunk_id": b["id"]},
            ],
            "follow_up": "Next?",
            "follow_up_answer": "Because.",
        },
    }
    entry = g._feedback_entry(state)
    assert entry == {
        "topic": "langgraph",
        "style": "technical",
        "difficulty": "basic",
        "prompt": "Why?",
        "score": 4,
        "summary": "Notes on it.",
        "covered": [
            {"point": "first", "source": 1},
            {"point": "old point from", "source": 2},
        ],
        "missed": [
            {"point": "second", "source": None},
            {"point": "old point with no source", "source": None},
        ],
        "feedback": "Notes on it.",
        "model_answer": "M",
        "sources": [
            {
                "n": 1,
                "chunk_id": a["id"],
                "quote": "A text",
                "source": "langgraph",
                "path": "g.md",
                "heading": "H",
                "url": "u",
                "text": "A text",
            },
            {
                "n": 2,
                "chunk_id": b["id"],
                "quote": "",
                "source": "repo",
                "path": "x.py",
                "heading": "",
                "url": None,
                "text": "B text",
            },
        ],
        "answer_sources": [1, 2],
        "follow_up": "Next?",
        "follow_up_answer": "Because.",
    }
    bare = {**state, "retrieved": [{"chunk": {"id": "e"}, "score": 1.0, "rank": 1}]}
    bare["question"] = {"prompt": "?", "rubric": [{"point": "p", "chunk_id": "e"}]}
    bare["grade"] = {"score": 1, "covered": [1], "model_answer": ""}
    [src] = g._feedback_entry(bare)["sources"]
    assert src == {
        "n": 1,
        "chunk_id": "e",
        "quote": "",
        "source": "",
        "path": "",
        "heading": "",
        "url": None,
        "text": "",
    }


# --- building ----------------------------------------------------------------------------------


def test_build_graph_makes_the_checkpoint_folder_and_shares_the_connection(tmp_path):
    paths = SimpleNamespace(checkpoints_db=tmp_path / "a" / "b" / "checkpoints.db")
    _graph, conn = g.build_graph(paths)
    try:
        assert paths.checkpoints_db.exists()
        errors: list[Exception] = []

        def use() -> None:
            try:
                conn.execute("SELECT 1").fetchone()
            except Exception as exc:  # pragma: no cover - only on failure
                errors.append(exc)

        t = threading.Thread(target=use)
        t.start()
        t.join()
        assert errors == []
    finally:
        conn.close()


def test_screener_context_builds_the_chat_model_from_settings(monkeypatch):
    seen = []
    monkeypatch.setattr(
        g, "langchain_chat_model", lambda spec, settings: seen.append((spec, settings)) or "chat"
    )
    settings = SimpleNamespace(chat="ollama:fake")
    rt = SimpleNamespace(settings=settings)
    assert g.screener_context(rt).chat == "chat"
    assert seen == [("ollama:fake", settings)]
    assert g.screener_context(rt, model="given").chat == "given"
    assert json.dumps(g.session_config("s1")) == '{"configurable": {"thread_id": "s1"}}'


def test_each_question_draws_its_topic_from_a_seed_of_the_session_and_its_index(runtime):
    """Replaying a session after a resume picks the same topics: the topic rng is seeded with
    the session id and the question's index, nothing else."""
    import random

    from slop_academy.screener import progress

    def expected(sid: str, index: int) -> str:
        rng = random.Random(g.topic_seed(sid, index))
        stats = progress.topic_stats(runtime.settings.progress_db)
        return progress.weighted_topic_choice(stats, rng, list(TOPIC_NAMES))

    with ScreenerSession(runtime, model=DocGroundedChat()) as session:
        sid = session.start(3)
        topics = [expected(sid, 0)]
        prompts = [session.pending(sid)]
        for index in (1, 2):
            # the answer is recorded before the next pick, so the stats read now are its stats
            prompts.append(session.answer(sid, "Hybrid search fuses dense and sparse rankings."))
            topics.append(expected(sid, index))
    assert [p.topic for p in prompts] == topics


class _HalfGroundedChat(DocGroundedChat):
    """Always writes one grounded rubric point and one that names no retrieved chunk."""

    def with_structured_output(self, schema, *, method=None, include_raw=False, **kwargs):
        inner = super().with_structured_output(
            schema, method=method, include_raw=include_raw, **kwargs
        )
        if schema is not Question:
            return inner

        def add_ungrounded(out):
            q = out["parsed"]
            rubric = [*q.rubric, RubricPoint(point="made up", chunk_id="nope")]
            return {**out, "parsed": q.model_copy(update={"rubric": rubric})}

        return inner | add_ungrounded


def test_ungrounded_rubric_points_are_dropped_after_the_retries(runtime):
    chat = _HalfGroundedChat()
    with ScreenerSession(runtime, model=chat) as session:
        sid = session.start(1)
        session.pending(sid)
        question = session.graph.get_state(g.session_config(sid)).values["question"]
    assert [p["point"] for p in question["rubric"]] == ["a key point"]
    assert chat.calls == 1 + runtime.settings.output_retries  # retried, then kept the rest


def test_a_rubric_never_grounded_names_the_problem(runtime):
    with ScreenerSession(runtime, model=DocGroundedChat(bad_rubric_always=True)) as session:
        sid = session.start(1)
        with pytest.raises(g.ScreenerGenerationError) as exc:
            session.pending(sid)
    assert str(exc.value) == "model never produced a rubric grounded in the retrieved documents"
