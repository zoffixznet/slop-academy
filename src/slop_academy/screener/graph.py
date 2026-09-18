"""The mock screener as a LangGraph StateGraph, checkpointed to SQLite so a session survives
a restart. One thread_id (the config key LangGraph checkpoints against) is one screener session.

Flow: pick_topic (weighted toward weak spots) -> retrieve -> generate_question (structured,
grounded in the retrieved chunks) -> ask (interrupts for the candidate's typed answer) -> grade
(structured, grounded in the rubric and chunks) -> an optional single follow-up round -> record
progress -> loop back to pick_topic or finish with a summary.
"""

from __future__ import annotations

import random
import sqlite3
from collections.abc import Callable
from typing import Any, Literal, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import interrupt
from pydantic import BaseModel

from ..citations import quote_in_chunk
from ..errors import LLMError
from ..guardrails.checks import check_pii
from ..llm import langchain_chat_model, translate_errors
from ..logs import get_logger, log_event
from ..runtime import Runtime
from ..schemas import Grade, Question, RetrievedChunk
from . import progress
from .topics import get_topic

log = get_logger("screener")


class ScreenerGenerationError(LLMError):
    """The model never produced a schema-valid, correctly-grounded question or grade."""


# -- graph state ------------------------------------------------------------------------------


class ScreenerState(TypedDict, total=False):
    session_id: str
    questions_target: int
    questions_asked: int
    topic: str
    style: str
    retrieved: list[dict]
    question: dict
    raw_answer: str
    clean_answer: str
    grade: dict
    pending_follow_up: bool
    follow_up_answer: str
    history: list[dict]
    last_feedback: dict
    done: bool
    summary: dict


def session_config(session_id: str) -> dict:
    return {"configurable": {"thread_id": session_id}}


def topic_seed(session_id: str, questions_asked: int) -> str:
    """Deterministic seed for the topic-weighting rng: the same session and question index
    always picks the same topic, so replaying a session's remaining questions after a resume
    (or in a test) reproduces the same choice rather than drawing a new random one."""
    return f"{session_id}:{questions_asked}"


# -- prompts ------------------------------------------------------------------------------------
# Recruiter-style questions are graded on concreteness, correct terminology and trade-off
# awareness; technical-style ones are graded on correctness against the documentation.

_RECRUITER_ASK_RULE = (
    'Ask a conversational "tell me about a time you used..." or "when did you last work '
    'with..." question, the kind a recruiter or hiring manager could ask without deep '
    "technical background. A strong answer is concrete (names a real, specific example rather "
    "than generic marketing language), uses correct terminology, and shows awareness of "
    "trade-offs."
)
_TECHNICAL_ASK_RULE = (
    "Ask a specific question that tests whether the candidate understands how the technology "
    "actually works, answerable from the documentation below. A strong answer is correct "
    "against that documentation."
)
_RECRUITER_GRADE_RULE = (
    "Judge concreteness (a specific real example, not vague marketing language), correct "
    "terminology, and awareness of trade-offs. Do not penalize the answer for skipping "
    "implementation detail a recruiter would not ask for."
)
_TECHNICAL_GRADE_RULE = (
    "Judge correctness against the documentation: a wrong API name, wrong behavior, or a "
    "missing key mechanism should lower the score."
)


def _question_system_prompt(topic: str, style: str, context: str) -> str:
    rule = _RECRUITER_ASK_RULE if style == "recruiter" else _TECHNICAL_ASK_RULE
    return (
        "You are running a mock screening interview for a candidate studying AI engineering.\n"
        f"The topic is {topic} and the question style is {style}.\n\n"
        f"{rule}\n\n"
        "Ground every rubric point in one of the numbered documents below: each rubric point's "
        "chunk_id must be copied exactly from one of those documents. Write 3 to 5 rubric "
        "points.\n\n"
        f"{context}"
    )


def _grade_system_prompt(topic: str, style: str, question: Question, context: str) -> str:
    rule = _RECRUITER_GRADE_RULE if style == "recruiter" else _TECHNICAL_GRADE_RULE
    rubric = "\n".join(f"- {p.point} (chunk_id: {p.chunk_id})" for p in question.rubric)
    return (
        "You are grading a candidate's answer in a mock screening interview for AI "
        "engineering.\n"
        f"Topic: {topic}. Style: {style}. Question asked: {question.prompt}\n\n"
        f"Rubric, what a strong answer covers:\n{rubric}\n\n"
        f"{rule}\n\n"
        "Score from 0 (nothing useful) to 5 (complete and precise). List which rubric points "
        "the answer covered and which it missed, using the rubric point text. Ground your "
        "feedback and model answer in the documents below and cite the chunk ids you rely on "
        "with a short verbatim quote. If one more question would meaningfully probe a gap, set "
        "follow_up to that question; otherwise leave it null.\n\n"
        f"{context}"
    )


def _retry_feedback(problems: list[str]) -> str:
    return (
        "Your previous response was rejected: "
        + "; ".join(problems)
        + ". Fix these problems and respond again."
    )


def _format_context(chunks: list[RetrievedChunk]) -> str:
    """Delimit each retrieved chunk clearly, same shape the study-hall engines use."""
    if not chunks:
        return "<documents>\n(no documents found)\n</documents>"
    parts = ["<documents>"]
    for r in chunks:
        c = r.chunk
        text = c.text.replace("</doc", "&lt;/doc").replace("<doc", "&lt;doc")
        parts.append(
            f'<doc id="{c.id}" source="{c.source}" section="{c.heading or c.title}">\n'
            f"{text}\n</doc>"
        )
    parts.append("</documents>")
    return "\n".join(parts)


def _invalid_rubric_points(question: Question, valid_ids: set[str]) -> list[str]:
    problems = []
    if not question.rubric:
        problems.append("the rubric is empty; give 3 to 5 points")
    for point in question.rubric:
        if point.chunk_id not in valid_ids:
            problems.append(
                f"rubric chunk_id {point.chunk_id!r} is not one of the retrieved documents "
                f"(valid ids: {', '.join(sorted(valid_ids))})"
            )
    return problems


def _invalid_grade_citations(grade: Grade, retrieved: list[RetrievedChunk]) -> list[str]:
    by_id = {r.chunk.id: r.chunk for r in retrieved}
    problems = []
    for c in grade.citations:
        chunk = by_id.get(c.chunk_id)
        if chunk is None:
            problems.append(
                f"citation chunk_id {c.chunk_id!r} is not one of the retrieved documents "
                f"(valid ids: {', '.join(sorted(by_id))})"
            )
        elif not quote_in_chunk(c.quote, chunk.text):
            problems.append(
                f"the quote for chunk {c.chunk_id} does not appear in that chunk; copy a "
                "short span character for character from it"
            )
    return problems


def _structured_call(
    chat: Any,
    schema: type[BaseModel],
    messages: list[BaseMessage],
    validate: Callable[[BaseModel], list[str]],
    max_retries: int,
) -> tuple[BaseModel, int]:
    """Call chat.with_structured_output(schema), retrying with the validation problems fed
    back to the model as extra messages, up to `max_retries` extra attempts. Falls back to the
    last schema-valid object even if `validate` still finds problems, and only raises when no
    attempt ever produced a schema-valid object at all. The callers then strip whatever is
    still ungrounded (rubric points, grade citations), the way the study-hall output guard
    cleans an answer.
    """
    structured = chat.with_structured_output(schema, method="json_schema", include_raw=True)
    feedback: list[BaseMessage] = []
    parsed: BaseModel | None = None
    problems: list[str] = []
    calls = 0
    for _attempt in range(max_retries + 1):
        out = structured.invoke(messages + feedback)
        calls += 1
        raw = out.get("raw")
        parsed = out.get("parsed")
        if parsed is None:
            err = out.get("parsing_error")
            problems = [f"output did not match the {schema.__name__} schema ({str(err)[:300]})"]
        else:
            problems = validate(parsed)
            if not problems:
                return parsed, calls
        feedback = [
            *feedback,
            raw if isinstance(raw, AIMessage) else AIMessage(content=str(raw)),
            HumanMessage(content=_retry_feedback(problems)),
        ]
    if parsed is not None:
        return parsed, calls
    raise ScreenerGenerationError(f"model never produced a valid {schema.__name__}: {problems}")


# -- nodes ----------------------------------------------------------------------------------


def _feedback_entry(state: ScreenerState) -> dict:
    """The graded question as the candidate sees it, with each citation's source attached."""
    grade_d = state["grade"]
    chunks = {r["chunk"]["id"]: r["chunk"] for r in state.get("retrieved", [])}
    citations = []
    for c in grade_d.get("citations") or []:
        chunk = chunks.get(c["chunk_id"], {})
        citations.append(
            {
                "chunk_id": c["chunk_id"],
                "quote": c["quote"],
                "source": chunk.get("source", ""),
                "path": chunk.get("path", ""),
                "heading": chunk.get("heading", ""),
                "url": chunk.get("url"),
            }
        )
    return {
        "topic": state["topic"],
        "style": state["style"],
        "prompt": state["question"]["prompt"],
        "score": grade_d["score"],
        "covered": grade_d["covered"],
        "missed": grade_d["missed"],
        "feedback": grade_d["feedback"],
        "model_answer": grade_d["model_answer"],
        "citations": citations,
        "follow_up": grade_d.get("follow_up"),
    }


def _build_graph_def(rt: Runtime, chat: Any) -> StateGraph:
    settings = rt.settings
    guardrails = rt.guardrails
    progress_path = settings.progress_db

    def pick_topic(state: ScreenerState) -> dict:
        stats = progress.topic_stats(progress_path)
        asked = state.get("questions_asked", 0)
        rng = random.Random(topic_seed(state["session_id"], asked))
        topic = progress.weighted_topic_choice(stats, rng)
        style: Literal["recruiter", "technical"] = "recruiter" if asked % 2 == 0 else "technical"
        log_event(log, "screener.pick_topic", topic=topic, style=style)
        return {"topic": topic, "style": style}

    def retrieve(state: ScreenerState) -> dict:
        t = get_topic(state["topic"])
        hits = rt.retriever.search(t.hint, source=t.source)
        kept, verdict = guardrails.check_context(hits)
        log_event(
            log, "screener.retrieve", topic=state["topic"], hits=len(kept), verdict=verdict.status
        )
        return {"retrieved": [r.model_dump() for r in kept]}

    def generate_question(state: ScreenerState) -> dict:
        retrieved = [RetrievedChunk.model_validate(r) for r in state["retrieved"]]
        valid_ids = {r.chunk.id for r in retrieved}
        system = _question_system_prompt(state["topic"], state["style"], _format_context(retrieved))
        with translate_errors(settings):
            question, calls = _structured_call(
                chat,
                Question,
                [SystemMessage(system), HumanMessage("Write the question and rubric now.")],
                lambda q: _invalid_rubric_points(q, valid_ids),
                settings.output_retries,
            )
        # After the retries, keep only the rubric points grounded in a retrieved chunk.
        grounded = [p for p in question.rubric if p.chunk_id in valid_ids]
        if not grounded:
            raise ScreenerGenerationError(
                "model never produced a rubric grounded in the retrieved documents"
            )
        question = question.model_copy(
            update={"topic": state["topic"], "style": state["style"], "rubric": grounded}
        )
        log_event(log, "screener.generate_question", topic=state["topic"], llm_calls=calls)
        return {"question": question.model_dump()}

    def ask(state: ScreenerState) -> dict:
        # Everything above this call is a cheap, side-effect-free reconstruction from state,
        # so re-running it when LangGraph replays the node on resume is harmless.
        q = state["question"]
        payload = {
            "kind": "question",
            "topic": state["topic"],
            "style": state["style"],
            "prompt": q["prompt"],
            "question_index": state.get("questions_asked", 0) + 1,
            "questions_target": state["questions_target"],
            "previous": state.get("last_feedback"),
        }
        answer_text = interrupt(payload)
        return {"raw_answer": answer_text}

    def grade(state: ScreenerState) -> dict:
        retrieved = [RetrievedChunk.model_validate(r) for r in state["retrieved"]]
        question = Question.model_validate(state["question"])
        # The candidate's typed answer goes through PII redaction before it ever reaches a
        # grading prompt, the same as any other untrusted input.
        redacted, pii_verdict = check_pii(state["raw_answer"], "input")
        system = _grade_system_prompt(
            state["topic"], state["style"], question, _format_context(retrieved)
        )
        human = f"Candidate's answer:\n\n{redacted}"
        with translate_errors(settings):
            grade_obj, calls = _structured_call(
                chat,
                Grade,
                [SystemMessage(system), HumanMessage(human)],
                lambda g: _invalid_grade_citations(g, retrieved),
                settings.output_retries,
            )
        # After the retries, drop citations that name an unknown chunk or misquote one.
        by_id = {r.chunk.id: r.chunk for r in retrieved}
        kept = [
            c
            for c in grade_obj.citations
            if c.chunk_id in by_id and quote_in_chunk(c.quote, by_id[c.chunk_id].text)
        ]
        dropped = len(grade_obj.citations) - len(kept)
        if dropped:
            grade_obj = grade_obj.model_copy(update={"citations": kept})
        log_event(
            log,
            "screener.grade",
            topic=state["topic"],
            score=grade_obj.score,
            llm_calls=calls,
            pii=pii_verdict.status,
            dropped_citations=dropped,
        )
        return {
            "clean_answer": redacted,
            "grade": grade_obj.model_dump(),
            "pending_follow_up": bool(grade_obj.follow_up and grade_obj.follow_up.strip()),
        }

    def follow_up_ask(state: ScreenerState) -> dict:
        grade_d = state["grade"]
        payload = {
            "kind": "follow_up",
            "topic": state["topic"],
            "style": state["style"],
            "prompt": grade_d["follow_up"],
            "question_index": state.get("questions_asked", 0) + 1,
            "questions_target": state["questions_target"],
            # The grade for the main answer, shown alongside its follow-up question.
            "previous": _feedback_entry(state),
        }
        answer_text = interrupt(payload)
        return {"follow_up_answer": answer_text}

    def fold_follow_up(state: ScreenerState) -> dict:
        # Keep the follow-up round cheap: no second grading call, just redact the reply and
        # fold it into the feedback the candidate already earned on the main question.
        redacted, _ = check_pii(state["follow_up_answer"], "input")
        grade_d = dict(state["grade"])
        grade_d["feedback"] = (
            f"{grade_d['feedback']}\n\nFollow-up: {grade_d['follow_up']}\nCandidate: {redacted}"
        )
        log_event(log, "screener.follow_up", topic=state["topic"])
        return {"grade": grade_d}

    def record(state: ScreenerState) -> dict:
        grade_d = state["grade"]
        question = state["question"]
        questions_asked = state.get("questions_asked", 0) + 1
        progress.record_answer(
            progress_path,
            state["session_id"],
            state["topic"],
            state["style"],
            question["prompt"],
            grade_d["score"],
            questions_asked,
            state["questions_target"],
        )
        entry = _feedback_entry(state)
        history = [*state.get("history", []), entry]
        log_event(
            log,
            "screener.record",
            topic=state["topic"],
            score=grade_d["score"],
            asked=questions_asked,
        )
        return {"history": history, "questions_asked": questions_asked, "last_feedback": entry}

    def summarize(state: ScreenerState) -> dict:
        history = state.get("history", [])
        scores = [h["score"] for h in history]
        mean_score = sum(scores) / len(scores) if scores else None
        summary = {
            "session_id": state["session_id"],
            "questions": history,
            "mean_score": mean_score,
        }
        log_event(log, "screener.summary", session_id=state["session_id"], questions=len(history))
        return {"done": True, "summary": summary}

    def route_after_grade(state: ScreenerState) -> str:
        return "follow_up_ask" if state.get("pending_follow_up") else "record"

    def route_after_record(state: ScreenerState) -> str:
        return "pick_topic" if state["questions_asked"] < state["questions_target"] else "summarize"

    graph = StateGraph(ScreenerState)
    graph.add_node("pick_topic", pick_topic)
    graph.add_node("retrieve", retrieve)
    graph.add_node("generate_question", generate_question)
    graph.add_node("ask", ask)
    graph.add_node("grade", grade)
    graph.add_node("follow_up_ask", follow_up_ask)
    graph.add_node("fold_follow_up", fold_follow_up)
    graph.add_node("record", record)
    graph.add_node("summarize", summarize)

    graph.add_edge(START, "pick_topic")
    graph.add_edge("pick_topic", "retrieve")
    graph.add_edge("retrieve", "generate_question")
    graph.add_edge("generate_question", "ask")
    graph.add_edge("ask", "grade")
    graph.add_conditional_edges(
        "grade", route_after_grade, {"follow_up_ask": "follow_up_ask", "record": "record"}
    )
    graph.add_edge("follow_up_ask", "fold_follow_up")
    graph.add_edge("fold_follow_up", "record")
    graph.add_conditional_edges(
        "record", route_after_record, {"pick_topic": "pick_topic", "summarize": "summarize"}
    )
    graph.add_edge("summarize", END)
    return graph


def build_graph(rt: Runtime, model: Any = None) -> tuple[CompiledStateGraph, sqlite3.Connection]:
    """Compile the screener graph with a SQLite checkpointer keyed by thread_id = session id.

    Returns the compiled graph and the open connection, so the caller controls its lifetime
    (closing it does not touch the checkpointed data, it just releases the file handle).
    `model` lets tests inject a fake chat model; by default it is built from settings.
    """
    settings = rt.settings
    settings.checkpoints_db.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(settings.checkpoints_db), check_same_thread=False)
    saver = SqliteSaver(conn)
    saver.setup()
    chat = model or langchain_chat_model(settings.chat, settings)
    compiled = _build_graph_def(rt, chat).compile(checkpointer=saver)
    return compiled, conn
