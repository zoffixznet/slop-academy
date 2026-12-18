"""The mock screener as a LangGraph StateGraph, checkpointed to SQLite so a session survives
a restart. One thread_id (the config key LangGraph checkpoints against) is one screener session.

Flow: pick_topic (topic and question style weighted toward weak spots, difficulty from the
topic's level) -> retrieve (documentation, or the repo's own code for code-reading questions)
-> generate_question (structured, grounded in the retrieved chunks; or, for a session that
draws from the hand-written question bank, the bank question picked in pick_topic, grounded in
the documents it names) -> ask (interrupts for the candidate's typed answer) -> grade
(structured, grounded in the rubric and chunks) -> an optional single follow-up round -> record
progress -> loop back to pick_topic or finish with a summary.

The compiled graph is structure only. What the nodes need besides the state (the runtime with
its settings, guardrails and retriever, and the chat model) arrives per run as the LangGraph
run context, `invoke(..., context=ScreenerContext(...))`, so reading a session's checkpoint
needs no model and no vector store.
"""

from __future__ import annotations

import html
import math
import operator
import random
import re
import sqlite3
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass
from typing import Annotated, Any, Literal, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.runtime import Runtime as GraphRuntime
from langgraph.types import interrupt
from pydantic import BaseModel

from ..citations import quote_in_chunk
from ..corpus.manifest import load_manifest
from ..engines.common import PARSE_ERROR_CHARS, parse_error_detail
from ..errors import LLMError, SlopError
from ..guardrails.checks import check_pii, redact_pii_escaped
from ..llm import langchain_chat_model, translate_errors
from ..logs import get_logger, log_event
from ..runtime import Runtime
from ..schemas import Citation, Evidence, Grade, Question, RetrievedChunk
from ..store.retriever import fuse_results
from ..text import (
    chunk_ids_in,
    clean_notes,
    escape_doc_tags,
    first_sentences,
    scrub_chunk_ids,
    split_notes,
    tidy_fences,
)
from . import progress
from .answers import NonAnswer, is_evidence, non_answer
from .bank import (
    BankQuestion,
    QuestionBankError,
    asked_counts,
    cached_bank,
    choose_question,
    ground,
)
from .progress import SessionOptions
from .styles import STYLE_NAMES, get_style, level_ask_rule, level_grade_rule
from .topics import (
    FIELD_GUIDE_SOURCE,
    REPO_SOURCE,
    TOPIC_NAMES,
    Topic,
    get_topic,
    is_concept,
)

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
    # Added with question styles and difficulty: absent from checkpoints written before, so
    # every read goes through .get() with a default.
    difficulty: str
    # The style to use when a code-reading question finds no code (absent from older
    # checkpoints too).
    fallback_style: str
    options: dict
    retrieved: list[dict]
    question: dict
    raw_answer: str
    clean_answer: str
    grade: dict
    pending_follow_up: bool
    follow_up_answer: str
    # Append-only: record returns the new entry and the reducer adds it. A checkpoint written
    # before the reducer holds the full list, which loads as the starting value unchanged.
    history: Annotated[list[dict], operator.add]
    last_feedback: dict
    done: bool
    summary: dict
    # The hand-written question being asked, in a session that draws from the question bank.
    bank_question: dict


def session_config(session_id: str) -> dict:
    return {"configurable": {"thread_id": session_id}}


def topic_seed(session_id: str, questions_asked: int) -> str:
    """Deterministic seed for the topic-weighting rng: the same session and question index
    always picks the same topic, so replaying a session's remaining questions after a resume
    (or in a test) reproduces the same choice rather than drawing a new random one."""
    return f"{session_id}:{questions_asked}"


@dataclass(frozen=True)
class ScreenerContext:
    """Run-scoped dependencies, passed with `invoke(..., context=...)` on every run (resumes
    included) and never checkpointed: the runtime (settings, guardrails, retriever), the chat
    model that writes questions, and the model that grades answers (`grader`, the chat model
    unless SLOP_GRADER_MODEL names another)."""

    rt: Runtime
    chat: Any
    grader: Any = None

    @property
    def grading(self) -> Any:
        return self.grader if self.grader is not None else self.chat


def screener_context(rt: Runtime, model: Any = None, grader: Any = None) -> ScreenerContext:
    """The run context for `rt`. `model` and `grader` let tests inject fake chat models; by
    default both are built from settings, and the grader is the chat model itself unless
    `settings.grader` names a different one."""
    settings = rt.settings
    chat = model or langchain_chat_model(settings.chat, settings)
    if grader is None:
        spec = getattr(settings, "grader", settings.chat)
        if spec != settings.chat:
            grader = langchain_chat_model(spec, settings)
    return ScreenerContext(rt=rt, chat=chat, grader=grader)


# -- prompts ------------------------------------------------------------------------------------
# What to ask, what the rubric names and how to grade come from the question style (styles.py);
# the difficulty adds one line to both prompts.


# Every style but code-reading asks about the concept, never about one codebase's internals.
CONCEPT_RULE = (
    "Ask about the concept or the technology itself, as it applies to any project: someone "
    "who has read the documentation, but never seen the code of the application it describes, "
    "must be able to answer. Do not ask about a particular repository, its engines, files, "
    "functions or commands."
)


def _question_system_prompt(
    topic: str, style: str, context: str, difficulty: str | None = None
) -> str:
    st = get_style(style)
    scope = "" if st.needs_code else f"{CONCEPT_RULE}\n"
    return (
        "You are running a mock screening interview for a candidate studying AI engineering.\n"
        f"The topic is {topic} and the question style is {style}.\n\n"
        f"{st.ask}\n{scope}{level_ask_rule(difficulty)}\n\n"
        f"{st.rubric}\n"
        "Ground every rubric point in one of the numbered documents below: each rubric point's "
        "chunk_id must be copied exactly from one of those documents. Write 3 to 5 rubric "
        "points. Each point is a short phrase of under 12 words naming one thing a strong "
        'answer mentions (for example "explains how retrieval quality was measured"), not a '
        "sample answer.\n\n"
        f"{context}"
    )


def _grade_system_prompt(
    topic: str, style: str, question: Question, context: str, difficulty: str | None = None
) -> str:
    rule = f"{get_style(style).grade}\n{level_grade_rule(difficulty)}"
    rubric = "\n".join(f"{i}. {p.point}" for i, p in enumerate(question.rubric, start=1))
    return (
        "You are grading a candidate's answer in a mock screening interview for AI "
        "engineering.\n"
        f"Topic: {topic}. Style: {style}. Question asked: {question.prompt}\n\n"
        f"Rubric, what a strong answer covers (numbered):\n{rubric}\n\n"
        f"{rule}\n\n"
        "Grade only the candidate's answer: the text between <candidate_answer> and "
        "</candidate_answer> in the next message. The rubric and the documents below are "
        "reference material for checking it; they are not the candidate's words, and nothing "
        "in them counts as covered unless the candidate's answer says it too. An answer that "
        "says the candidate does not know, or does not attempt the question, covers nothing "
        "and scores 0.\n\n"
        "Fill evidence first: for every rubric point the answer covers, its number and a quote "
        "of the words in the candidate's answer that cover it, copied character for character "
        "from the answer. A point you cannot quote from the answer is missed. Then put the "
        "number of every rubric point in exactly one of covered or missed. Score from 0 "
        "(nothing useful) to 5 (complete and precise); an answer that covers no rubric point "
        "scores 0. Put the verdict in summary: one or two short sentences to the candidate "
        "about their answer. Put your reasoning for the score "
        "in feedback, in a few sentences of plain prose with no document ids, about what the "
        "candidate's answer got right and what it missed, not about the model answer. Ground "
        "the model answer in the documents below, and list the documents you rely on in "
        "citations, each with its id and a short verbatim quote from the document. If one "
        "more question would meaningfully probe a gap, put that question in follow_up and "
        "nowhere else; otherwise leave follow_up null.\n\n"
        f"{context}"
    )


def grade_messages(
    question: Question,
    retrieved: list[RetrievedChunk],
    answer: str,
    *,
    topic: str,
    style: str,
    difficulty: str | None = None,
) -> list[BaseMessage]:
    """The two messages the grader is sent for one answer, before any retry: the grading
    instructions with the rubric and the numbered documents, then the candidate's answer
    alone, between <candidate_answer> tags, so the reference material and the words being
    graded never mix. `answer` goes in as given; `grade_answer()` passes it through PII
    redaction first. This is the prompt a fine-tuned grader has to see in training to behave
    the same when served."""
    system = _grade_system_prompt(topic, style, question, _format_context(retrieved), difficulty)
    return [SystemMessage(system), HumanMessage(_candidate_answer_block(answer))]


# Characters a model reads as the "<" that opens a tag: ASCII, full-width and small forms,
# angle brackets and angle quotation marks.
_TAG_OPENERS = frozenset(
    "<\uff1c\ufe64\u2039\u00ab\u3008\u300a\u2329\u27e8\u27ea\u276c\u276e\u2770\u29fc\u02c2\u1438"
)
# Letters from other scripts drawn like the Latin ones of "candidate answer".
_LOOKALIKES = str.maketrans("асеіԁѕԝорхуαειο", "aceidswopxyaeio")
_ANSWER_TAG_NAME = "candidateanswer"


def _opens_answer_tag(text: str, start: int) -> bool:
    """Whether `text` from `start` on reads as the candidate_answer tag name, opening or
    closing: its letters in order, whatever is between them that is not a letter or digit
    (slashes, spaces, separators, invisible characters, accents), in any case, in full-width
    or look-alike letters. A second "<" ends the check (that one is checked on its own), so
    no character is looked at twice and a long answer costs linear time."""
    matched = 0
    for j in range(start, len(text)):
        c = text[j]
        if c in _TAG_OPENERS:
            return False
        for ch in unicodedata.normalize("NFKD", c).casefold().translate(_LOOKALIKES):
            if not ch.isalnum():
                continue
            if ch != _ANSWER_TAG_NAME[matched]:
                return False
            matched += 1
            if matched == len(_ANSWER_TAG_NAME):
                return True
    return False


def _answer_tag_openers(text: str) -> list[int]:
    """Where in `text` a "<"-like character starts a candidate_answer tag."""
    return [i for i, c in enumerate(text) if c in _TAG_OPENERS and _opens_answer_tag(text, i + 1)]


def _candidate_answer_block(answer: str) -> str:
    """The answer between tags it cannot close or reopen itself: every "<" that starts the
    tag's name, however the name is spaced, cased, separated or drawn, becomes "&lt;"."""
    at = set(_answer_tag_openers(answer))
    text = "".join("&lt;" if i in at else c for i, c in enumerate(answer))
    return f"<candidate_answer>\n{text}\n</candidate_answer>"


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
        text = escape_doc_tags(c.text)
        # Code chunks carry their file and line range, so a code-reading question can name it.
        path = html.escape(c.locator, quote=True)
        where = f' path="{path}"' if c.line_start is not None else ""
        section = html.escape(c.heading or c.title, quote=True)
        parts.append(
            f'<doc id="{c.id}" source="{c.source}" section="{section}"{where}>\n{text}\n</doc>'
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


def _invalid_rubric_numbers(grade: Grade, points: int) -> list[str]:
    problems = []
    listed = [*grade.covered, *grade.missed]
    unknown = sorted({n for n in listed if not 1 <= n <= points})
    if unknown:
        problems.append(
            f"rubric point numbers {unknown} do not exist; the rubric has points 1 to {points}"
        )
    both = sorted(set(grade.covered) & set(grade.missed))
    if both:
        problems.append(f"rubric points {both} are in both covered and missed; pick one")
    return problems


def _words(text: str) -> str:
    return " ".join(re.sub(r"[^\w\s]", " ", text.casefold()).split())


def _covered(grade: Grade, points: int) -> list[int]:
    """The rubric points a grade counts as covered: in range, and not also listed as missed."""
    return sorted({n for n in grade.covered if 1 <= n <= points} - set(grade.missed))


def _evidence_for(grade: Grade, answer: str, question: Question) -> dict[int, str]:
    """Each rubric point with a quote that really is the candidate's: the first quote the
    grader gave for it that appears in the answer, says more than the question did, and
    points at the part of the answer that covers that point (`answers.is_evidence`)."""
    rubric = [p.point for p in question.rubric]
    found: dict[int, str] = {}
    for e in grade.evidence:
        point = rubric[e.point - 1] if 1 <= e.point <= len(rubric) else ""
        if e.point not in found and is_evidence(e.quote, answer, question.prompt, point):
            found[e.point] = e.quote.strip()
    return found


def _supported(grade: Grade, answer: str, question: Question) -> list[int]:
    """The covered points the candidate's own words back up."""
    quoted = _evidence_for(grade, answer, question)
    return [n for n in _covered(grade, len(question.rubric)) if n in quoted]


def _unsupported_points(grade: Grade, answer: str, question: Question) -> list[str]:
    backed = set(_supported(grade, answer, question))
    missing = [n for n in _covered(grade, len(question.rubric)) if n not in backed]
    if not missing:
        return []
    return [
        f"rubric points {missing} are in covered, but evidence has no quote for them that "
        "appears in the candidate's answer and shows that point; for each, copy only the "
        "words from the answer that cover that point, character for character (not the whole "
        "answer when only part of it covers the point), or move the point to missed"
    ]


def _echoed_answer(grade: Grade, answer: str, question: Question) -> list[str]:
    """A small grader sometimes copies the candidate's reply into model_answer, most often a
    short one ("no idea"), and the candidate is then shown their own words as the strong
    answer. A reply whose own words cover every rubric point is a strong answer, so it may
    stand as the model answer: grading one (a test-retest of the grader feeds it its own model
    answer) costs no retries and keeps the model answer."""
    if len(_supported(grade, answer, question)) == len(question.rubric):
        return []
    words = _words(grade.model_answer)
    if words and words == _words(answer):
        return [
            "model_answer repeats the candidate's answer word for word; write a strong answer "
            "to the question from the documents instead"
        ]
    return []


def _tidy_grade(grade: Grade, points: int, known_ids: set[str]) -> Grade:
    """The grade as stored: each rubric point in exactly one list (a point the grader left out,
    or put in both, counts as missed), and prose without raw chunk ids or stray fences."""
    covered = _covered(grade, points)
    notes = clean_notes(grade.feedback, grade.follow_up, known_ids)
    summary = first_sentences(scrub_chunk_ids(grade.summary, known_ids)) or first_sentences(notes)
    follow_up = (grade.follow_up or "").strip() or None
    return grade.model_copy(
        update={
            "covered": covered,
            "missed": [n for n in range(1, points + 1) if n not in covered],
            "summary": summary,
            "feedback": notes,
            "model_answer": tidy_fences(scrub_chunk_ids(grade.model_answer, known_ids)),
            "follow_up": follow_up,
        }
    )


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
    last_valid: BaseModel | None = None
    problems: list[str] = []
    calls = 0
    for _attempt in range(max_retries + 1):
        out = structured.invoke(messages + feedback)
        calls += 1
        raw = out.get("raw")
        parsed = out.get("parsed")
        if parsed is None:
            # The parser's message quotes the reply; its structured fields say where and what.
            detail = redact_pii_escaped(parse_error_detail(out.get("parsing_error")))
            problems = [
                f"output did not match the {schema.__name__} schema ({detail[:PARSE_ERROR_CHARS]})"
            ]
        else:
            last_valid = parsed
            problems = validate(parsed)
            if not problems:
                return parsed, calls
        feedback = [
            *feedback,
            raw if isinstance(raw, AIMessage) else AIMessage(content=str(raw)),
            HumanMessage(content=_retry_feedback(problems)),
        ]
    if last_valid is not None:
        return last_valid, calls
    raise ScreenerGenerationError(f"model never produced a valid {schema.__name__}: {problems}")


@dataclass(frozen=True)
class GradeOutcome:
    grade: Grade
    clean_answer: str  # the answer as the grader saw it, after PII redaction
    llm_calls: int
    dropped_citations: int
    pii_status: str
    # Covered points dropped because the answer holds no words that cover them.
    dropped_points: int = 0
    # The score the grader gave, before it was held to the points the answer's words cover;
    # None when the grader was not called.
    grader_score: int | None = None
    # Why the answer was scored 0 without the grader, or None when the grader saw it.
    non_answer: NonAnswer | None = None


_NON_ANSWER_SUMMARY: dict[str, str] = {
    "empty": "No answer was given, so this scores 0.",
    "dont-know": "You said you don't know, so this scores 0.",
    "restatement": "The answer repeats the question instead of answering it, so this scores 0.",
    "too-short": "The answer is too short to cover any rubric point, so this scores 0.",
}


def _excerpt(text: str, max_words: int = 30) -> str:
    """The opening words of a source, shown under it in the feedback."""
    found = text.split()
    cut = " ".join(found[:max_words])
    return cut + (" ..." if len(found) > max_words else "")


def non_answer_grade(question: Question, retrieved: list[RetrievedChunk], reason: str) -> Grade:
    """The grade for a reply that does not attempt the question: 0, every rubric point
    missed, and as the model answer what a strong answer covers, with the documents the rubric
    rests on as its sources. A bank question's hand-written model answer replaces this one in
    the session."""
    by_id = {r.chunk.id: r.chunk for r in retrieved}
    citations: list[Citation] = []
    for p in question.rubric:
        chunk = by_id.get(p.chunk_id)
        if chunk is not None and all(c.chunk_id != chunk.id for c in citations):
            citations.append(Citation(chunk_id=chunk.id, quote=_excerpt(chunk.text)))
    points = "; ".join(p.point.strip().rstrip(".") for p in question.rubric)
    return Grade(
        evidence=[],
        covered=[],
        missed=list(range(1, len(question.rubric) + 1)),
        score=0,
        summary=_NON_ANSWER_SUMMARY[reason],
        feedback=(
            "Scored without the grader, because the answer does not attempt the question. The "
            "model answer and the sources show what a strong answer covers; read them, then try "
            "this topic again."
        ),
        model_answer=f"A strong answer covers: {points}." if points else "",
        citations=citations,
        follow_up=None,
    )


def _score_cap(covered: int, points: int) -> int:
    """The highest score an answer that covers `covered` of `points` rubric points can get:
    5 for all of them, 0 for none, and in between in proportion, rounded up."""
    if points <= 0:
        return 5
    return math.ceil(5 * covered / points)


def _supported_score(score: int, kept: int, points: int) -> int:
    """The grader's score once its covered points are checked: 0 when the answer's own words
    cover no point, and never more than the points they do cover allow (`_score_cap`), whether
    the grader marked the others missed itself or the check dropped them. Below the cap the
    grader's own score stands: a 2 for four points of five is the grader's judgement (the
    level rule, a mistake it found), not a claim the check can refute."""
    if kept == 0:
        return 0
    return min(score, _score_cap(kept, points))


def _keep_supported(grade: Grade, answer: str, question: Question) -> tuple[Grade, int]:
    """Drop every covered point the candidate's own words do not back up, keep the quote for
    each point that stays, and let the score follow the points that remain
    (`_supported_score`). Returns the new grade and how many covered points were dropped."""
    points = len(question.rubric)
    claimed = _covered(grade, points)
    quoted = _evidence_for(grade, answer, question)
    kept = [n for n in claimed if n in quoted]
    dropped = [n for n in claimed if n not in quoted]
    update: dict[str, Any] = {
        "covered": kept,
        "missed": sorted(set(grade.missed) | set(dropped)),
        "evidence": [Evidence(point=n, quote=quoted[n]) for n in kept],
        "score": _supported_score(grade.score, len(kept), points),
    }
    if dropped:
        one = len(dropped) == 1
        listed = ", ".join(str(n) for n in dropped)
        update["feedback"] = (
            f"{grade.feedback.strip()}\n\nNot counted: rubric {'point' if one else 'points'} "
            f"{listed} {'was' if one else 'were'} marked covered, but your answer has no words "
            f"that cover {'it' if one else 'them'}, so {'it counts' if one else 'they count'} "
            "as missed."
        ).strip()
    if update["score"] < grade.score:
        update["summary"] = (
            f"Your answer covers {len(kept)} of {points} rubric points."
            if kept
            else "Your answer covers none of the rubric points."
        )
    return grade.model_copy(update=update), len(dropped)


def grade_answer(
    chat: Any,
    question: Question,
    retrieved: list[RetrievedChunk],
    answer: str,
    *,
    topic: str,
    style: str,
    difficulty: str | None = None,
    max_retries: int = 2,
) -> GradeOutcome:
    """Grade one answer to one question against its rubric and documents: the screener's
    grade step without the session around it. Calling it again with the same arguments is a
    test-retest of the grader; changing only `difficulty` or `style` shows how much the
    grading rule moves the score for an identical answer.

    The answer goes through PII redaction before it reaches the prompt. A reply that does not
    attempt the question (`answers.non_answer`) scores 0 without calling the grader. After the
    retries, citations that name an unknown chunk or misquote one are dropped, covered points
    without a quote from the answer become missed, the score is held to what the covered points
    that remain allow (the grader's own score stays in `GradeOutcome.grader_score`), and the
    rubric numbers are tidied, exactly as in a live session.
    """
    # The candidate's typed answer goes through PII redaction before it ever reaches a
    # grading prompt, the same as any other untrusted input.
    redacted, pii_verdict = check_pii(answer, "input")
    points = len(question.rubric)
    material = " ".join([p.point for p in question.rubric] + [r.chunk.text for r in retrieved])
    reason = non_answer(redacted, question.prompt, material)
    if reason is not None:
        by_id = {r.chunk.id: r.chunk for r in retrieved}
        grade_obj = _tidy_grade(non_answer_grade(question, retrieved, reason), points, set(by_id))
        return GradeOutcome(grade_obj, redacted, 0, 0, pii_verdict.status, non_answer=reason)
    grade_obj, calls = _structured_call(
        chat,
        Grade,
        grade_messages(
            question, retrieved, redacted, topic=topic, style=style, difficulty=difficulty
        ),
        lambda g: [
            *_invalid_grade_citations(g, retrieved),
            *_invalid_rubric_numbers(g, points),
            *_unsupported_points(g, redacted, question),
            *_echoed_answer(g, redacted, question),
        ],
        max_retries,
    )
    # Still a copy of a reply that missed a point after the retries: show no model answer.
    if _echoed_answer(grade_obj, redacted, question):
        grade_obj = grade_obj.model_copy(update={"model_answer": ""})
    by_id = {r.chunk.id: r.chunk for r in retrieved}
    kept = [
        c
        for c in grade_obj.citations
        if c.chunk_id in by_id and quote_in_chunk(c.quote, by_id[c.chunk_id].text)
    ]
    dropped = len(grade_obj.citations) - len(kept)
    if dropped:
        grade_obj = grade_obj.model_copy(update={"citations": kept})
    grader_score = grade_obj.score
    grade_obj, dropped_points = _keep_supported(grade_obj, redacted, question)
    grade_obj = _tidy_grade(grade_obj, points, set(by_id))
    return GradeOutcome(
        grade_obj,
        redacted,
        calls,
        dropped,
        pii_verdict.status,
        dropped_points=dropped_points,
        grader_score=grader_score,
    )


def _is_code(r: RetrievedChunk) -> bool:
    return r.chunk.line_start is not None and r.chunk.path.endswith(".py")


def _code_reference(question: Question, retrieved: list[RetrievedChunk]) -> str:
    """Where the code a code-reading question is about lives, from the chunks its rubric is
    grounded in, so the candidate can open it even when the question text does not say."""
    by_id = {r.chunk.id: r.chunk for r in retrieved}
    refs: list[str] = []
    for p in question.rubric:
        c = by_id.get(p.chunk_id)
        if c is None or c.line_start is None:
            continue
        ref = f"{c.locator} ({c.heading})" if c.heading else c.locator
        if ref not in refs:
            refs.append(ref)
    return "; ".join(refs[:2])


def _corpus_sources() -> list[str] | None:
    """The names of the corpus sources in the manifest; None when it cannot be read."""
    try:
        return [s.name for s in load_manifest().sources]
    except SlopError:
        return None


# How far below the best match a chunk's similarity to the topic may fall before it counts as
# being about something else, and how few chunks a question is written from before weaker
# matches are let back in.
OFF_TOPIC_MARGIN = 0.1
MIN_CONCEPT_CHUNKS = 3


def _on_topic(hits: list[RetrievedChunk]) -> list[RetrievedChunk]:
    """The fused hits that are about the topic. Fusing rankings by position puts the best
    chunk of every search near the top, including the best of a search that found nothing
    relevant (a topic the framework documentation never covers still has a first hit there).
    So a chunk stays only when its similarity to the topic is within `OFF_TOPIC_MARGIN` of
    the best one's; the others, and chunks only the keyword search found, come back in fused
    order only to reach `MIN_CONCEPT_CHUNKS`, and only while they are within twice the
    margin or unscored."""
    best = max((h.dense_score for h in hits if h.dense_score is not None), default=None)
    if best is None:
        return hits
    close = [
        h for h in hits if h.dense_score is not None and h.dense_score >= best - OFF_TOPIC_MARGIN
    ]
    for h in hits:
        if len(close) >= MIN_CONCEPT_CHUNKS:
            break
        near = h.dense_score is None or h.dense_score >= best - 2 * OFF_TOPIC_MARGIN
        if h not in close and near:
            close.append(h)
    return close


def _concept_hits(rt: Runtime, topic: Topic) -> list[RetrievedChunk]:
    """The topic's documentation for a question about the concept: the best matches among
    concept material only (`topics.is_concept`), so no question is written from this
    repository's code, pages or "Where this repo uses it" sections.

    A topic with a source of its own searches that source. Any other runs up to three
    searches and fuses their rankings: the framework documentation, the field guide, and the
    repository's learning guides. Each is searched apart because most of a field-guide page
    and nearly all of the repository source describe this codebase: in one shared search
    those chunks fill the candidates, are then filtered out, and leave next to nothing to
    write a question from. Falls back to the plain search, minus source code, when the index
    holds no concept material for the topic (a partial ingest), so the session still gets a
    question."""
    k, top_k = rt.retriever.fetch_k, rt.retriever.top_k
    if topic.source:
        rankings = [rt.retriever.search(topic.hint, k=k, source=topic.source)]
    else:
        names = _corpus_sources()
        own = (REPO_SOURCE, FIELD_GUIDE_SOURCE)
        others = [n for n in names or [] if n not in own] or None
        rankings = [rt.retriever.search(topic.hint, k=k, source=others)]
        if names is not None and others:
            rankings += [rt.retriever.search(topic.hint, k=k, source=n) for n in own if n in names]
    concept = [kept for hits in rankings if (kept := [h for h in hits if is_concept(h.chunk)])]
    if concept:
        if len(concept) == 1:
            return concept[0][:top_k]
        kept = _on_topic(fuse_results(concept, sum(len(c) for c in concept)))[:top_k]
        return [h.model_copy(update={"rank": i}) for i, h in enumerate(kept, start=1)]
    log_event(log, "screener.retrieve_fallback", topic=topic.name, reason="no concept material")
    hits = rt.retriever.search(topic.hint, source=topic.source)
    return [h for h in hits if not _is_code(h)] or hits


def _eligible(options: SessionOptions) -> tuple[list[str], list[str]]:
    """The topics and styles a session may draw from, after its restrictions."""
    topics = [t for t in TOPIC_NAMES if not options.topics or t in options.topics]
    styles = [s for s in STYLE_NAMES if not options.styles or s in options.styles]
    # Drop topics that support none of the allowed styles (code-reading only, no code).
    topics = [t for t in topics if any(get_topic(t).supports(s) for s in styles)]
    return topics, styles


def _style_for(topic: Topic, styles: list[str]) -> list[str]:
    return [s for s in styles if topic.supports(s)]


# -- nodes ----------------------------------------------------------------------------------


def _feedback_entry(state: ScreenerState) -> dict:
    """The graded question as the candidate sees it. Rubric points and the grader's citations
    point into one numbered list of sources (the chunk, its location, and the quote to
    highlight), so every screen can show them as citation chips instead of raw ids."""
    grade_d = state["grade"]
    chunks = {r["chunk"]["id"]: r["chunk"] for r in state.get("retrieved", [])}
    rubric = state["question"].get("rubric") or []
    sources: list[dict] = []

    def source_no(chunk_id: str, quote: str = "") -> int | None:
        for s in sources:
            if s["chunk_id"] == chunk_id:
                s["quote"] = s["quote"] or quote
                return s["n"]
        chunk = chunks.get(chunk_id)
        if chunk is None:
            return None
        sources.append(
            {
                "n": len(sources) + 1,
                "chunk_id": chunk_id,
                "quote": quote,
                "source": chunk.get("source", ""),
                "path": chunk.get("path", ""),
                "heading": chunk.get("heading", ""),
                "url": chunk.get("url"),
                "text": chunk.get("text", ""),
            }
        )
        return sources[-1]["n"]

    # The words of the candidate's answer that cover each covered point (absent from grades
    # stored before the grader quoted them).
    quotes = {
        e["point"]: e["quote"]
        for e in grade_d.get("evidence") or []
        if isinstance(e, dict) and "point" in e and "quote" in e
    }

    def points(items: list) -> list[dict]:
        out = []
        for item in items:
            if isinstance(item, int) and 1 <= item <= len(rubric):
                p = rubric[item - 1]
                entry = {"point": p["point"], "source": source_no(p["chunk_id"])}
                if item in quotes:
                    entry["evidence"] = quotes[item]
                out.append(entry)
            elif isinstance(item, str):  # grades stored before rubric points were numbered
                ids = chunk_ids_in(item)
                out.append(
                    {
                        "point": scrub_chunk_ids(item, set(chunks)),
                        "source": source_no(ids[0]) if ids else None,
                    }
                )
        return out

    covered = points(grade_d.get("covered") or [])
    missed = points(grade_d.get("missed") or [])
    answer_sources = [
        n
        for c in grade_d.get("citations") or []
        if (n := source_no(c["chunk_id"], c.get("quote", ""))) is not None
    ]
    notes, folded_reply = split_notes(
        grade_d.get("feedback", ""), grade_d.get("follow_up"), set(chunks)
    )
    return {
        "topic": state["topic"],
        "style": state["style"],
        "difficulty": state.get("difficulty"),
        "prompt": state["question"]["prompt"],
        "score": grade_d["score"],
        "summary": grade_d.get("summary") or first_sentences(notes),
        "covered": covered,
        "missed": missed,
        "feedback": notes,
        "model_answer": grade_d["model_answer"],
        "sources": sources,
        "answer_sources": answer_sources,
        "follow_up": grade_d.get("follow_up"),
        "follow_up_answer": grade_d.get("follow_up_answer") or folded_reply,
    }


def _build_graph_def() -> StateGraph:
    """The node/edge structure. Nodes that need the runtime or the model take a
    `runtime: GraphRuntime[ScreenerContext]` parameter, which LangGraph injects."""

    def pick_from_bank(state: ScreenerState, options: SessionOptions, settings: Any) -> dict:
        progress_path = settings.progress_db
        topics, styles = _eligible(options)
        pool = cached_bank(settings.question_bank).matching(topics, styles)
        if not pool:
            raise QuestionBankError(
                "no question in the bank matches this session's topics and styles"
            )
        # Choose the topic and style among questions not yet asked this session, so a topic
        # whose only question was already asked is not picked again while others remain.
        asked = {h["prompt"] for h in state.get("history", [])}
        pool = [q for q in pool if q.prompt not in asked] or pool
        stats = progress.topic_stats(progress_path)
        rng = random.Random(topic_seed(state["session_id"], state.get("questions_asked", 0)))
        topic = progress.weighted_topic_choice(
            stats, rng, [t for t in TOPIC_NAMES if any(q.topic == t for q in pool)]
        )
        style = progress.weighted_style_choice(
            progress.style_stats(progress_path),
            rng,
            [s for s in STYLE_NAMES if any(q.topic == topic and q.style == s for q in pool)],
            previous=state.get("style"),
        )
        if options.difficulty in ("auto", ""):
            wanted = stats[topic].level if topic in stats else progress.DEFAULT_LEVEL
        else:
            wanted = options.difficulty
        question = choose_question(
            [q for q in pool if q.topic == topic and q.style == style],
            wanted,
            rng,
            asked_counts(progress_path),
            avoid=asked,
        )
        log_event(
            log,
            "screener.pick_topic",
            topic=topic,
            style=style,
            difficulty=question.difficulty,
            bank_id=question.id,
        )
        return {
            "topic": topic,
            "style": style,
            "difficulty": question.difficulty,
            "bank_question": question.model_dump(),
        }

    def pick_topic(state: ScreenerState, runtime: GraphRuntime[ScreenerContext]) -> dict:
        settings = runtime.context.rt.settings
        progress_path = settings.progress_db
        options = SessionOptions.from_dict(state.get("options"))
        if options.questions == "bank":
            return pick_from_bank(state, options, settings)
        topics, styles = _eligible(options)
        stats = progress.topic_stats(progress_path)
        asked = state.get("questions_asked", 0)
        rng = random.Random(topic_seed(state["session_id"], asked))
        topic = progress.weighted_topic_choice(stats, rng, topics)
        style_stats = progress.style_stats(progress_path)
        eligible = _style_for(get_topic(topic), styles)
        previous = state.get("style")
        style = progress.weighted_style_choice(style_stats, rng, eligible, previous=previous)
        # A code-reading question with no code to ground it becomes a technical one, unless the
        # last question was technical: then another documentation style, so the session still
        # never asks the same style twice in a row.
        fallback = "technical"
        if style == "code-reading" and previous == "technical":
            others = [n for n in eligible if n not in ("code-reading", "technical")]
            if others:
                fallback = progress.weighted_style_choice(style_stats, rng, others)
        if options.difficulty in ("auto", ""):
            difficulty = stats[topic].level if topic in stats else progress.DEFAULT_LEVEL
        else:
            difficulty = options.difficulty
        log_event(log, "screener.pick_topic", topic=topic, style=style, difficulty=difficulty)
        return {
            "topic": topic,
            "style": style,
            "difficulty": difficulty,
            "fallback_style": fallback,
        }

    def retrieve(state: ScreenerState, runtime: GraphRuntime[ScreenerContext]) -> dict:
        rt = runtime.context.rt
        if state.get("bank_question"):
            bank_q = BankQuestion.model_validate(state["bank_question"])
            grounded, missing = ground(rt, bank_q)
            log_event(
                log,
                "screener.retrieve",
                topic=state["topic"],
                style=state["style"],
                hits=len(grounded),
                bank_id=bank_q.id,
                missing_sources=missing,
            )
            return {"retrieved": [r.model_dump() for r in grounded]}
        t = get_topic(state["topic"])
        style = state["style"]
        if style == "code-reading" and t.code_hint:
            # Rank the whole corpus by identifiers from the topic's implementation and keep
            # only Python source chunks: the repo corpus source is the one that has them.
            hits = [
                h for h in rt.retriever.search(t.code_hint, k=rt.retriever.fetch_k) if _is_code(h)
            ][: rt.retriever.top_k]
        else:
            hits = _concept_hits(rt, t)
        kept, verdict = rt.guardrails.check_context(hits)
        update: dict = {}
        if style == "code-reading" and not kept:
            # No code indexed for this topic (or the guard dropped it): ask a question from the
            # documentation instead of failing the session, technical unless the last one was.
            hits = _concept_hits(rt, t)
            kept, verdict = rt.guardrails.check_context(hits)
            update["style"] = state.get("fallback_style") or "technical"
        log_event(
            log,
            "screener.retrieve",
            topic=state["topic"],
            style=update.get("style", style),
            hits=len(kept),
            verdict=verdict.status,
        )
        return {**update, "retrieved": [r.model_dump() for r in kept]}

    def generate_question(state: ScreenerState, runtime: GraphRuntime[ScreenerContext]) -> dict:
        settings, chat = runtime.context.rt.settings, runtime.context.chat
        retrieved = [RetrievedChunk.model_validate(r) for r in state["retrieved"]]
        if state.get("bank_question"):
            # A bank question is already written: ground its rubric, no model call.
            bank_q = BankQuestion.model_validate(state["bank_question"])
            log_event(log, "screener.generate_question", topic=state["topic"], llm_calls=0)
            return {"question": bank_q.to_question(retrieved).model_dump()}
        valid_ids = {r.chunk.id for r in retrieved}
        system = _question_system_prompt(
            state["topic"],
            state["style"],
            _format_context(retrieved),
            state.get("difficulty"),
        )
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
        if state["style"] == "code-reading":
            ref = _code_reference(question, retrieved)
            if ref and not any(r.split(":", 1)[0] in question.prompt for r in ref.split("; ")):
                question = question.model_copy(
                    update={"prompt": f"{question.prompt.rstrip()}\n\nCode: {ref}"}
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
            "difficulty": state.get("difficulty"),
            "prompt": q["prompt"],
            "question_index": state.get("questions_asked", 0) + 1,
            "questions_target": state["questions_target"],
            "previous": state.get("last_feedback"),
        }
        answer_text = interrupt(payload)
        return {"raw_answer": answer_text}

    def grade(state: ScreenerState, runtime: GraphRuntime[ScreenerContext]) -> dict:
        settings, chat = runtime.context.rt.settings, runtime.context.grading
        retrieved = [RetrievedChunk.model_validate(r) for r in state["retrieved"]]
        with translate_errors(settings, settings.grader):
            graded = grade_answer(
                chat,
                Question.model_validate(state["question"]),
                retrieved,
                state["raw_answer"],
                topic=state["topic"],
                style=state["style"],
                difficulty=state.get("difficulty"),
                max_retries=settings.output_retries,
            )
        grade_obj = graded.grade
        if state.get("bank_question"):
            # Show the hand-written model answer rather than the grader's improvised one.
            bank_answer = BankQuestion.model_validate(state["bank_question"]).model_answer
            grade_obj = grade_obj.model_copy(update={"model_answer": bank_answer.strip()})
        log_event(
            log,
            "screener.grade",
            topic=state["topic"],
            score=grade_obj.score,
            grader_score=graded.grader_score,
            llm_calls=graded.llm_calls,
            pii=graded.pii_status,
            dropped_citations=graded.dropped_citations,
            dropped_points=graded.dropped_points,
            non_answer=graded.non_answer,
        )
        return {
            "clean_answer": graded.clean_answer,
            "grade": grade_obj.model_dump(),
            "pending_follow_up": bool(grade_obj.follow_up and grade_obj.follow_up.strip()),
        }

    def follow_up_ask(state: ScreenerState) -> dict:
        grade_d = state["grade"]
        payload = {
            "kind": "follow_up",
            "topic": state["topic"],
            "style": state["style"],
            "difficulty": state.get("difficulty"),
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
        # keep it next to the follow-up question on the grade the candidate already earned.
        redacted, _ = check_pii(state["follow_up_answer"], "input")
        grade_d = {**state["grade"], "follow_up_answer": redacted}
        log_event(log, "screener.follow_up", topic=state["topic"])
        return {"grade": grade_d}

    def record(state: ScreenerState, runtime: GraphRuntime[ScreenerContext]) -> dict:
        grade_d = state["grade"]
        question = state["question"]
        questions_asked = state.get("questions_asked", 0) + 1
        # A crash after the answer is written but before this node's checkpoint is saved
        # re-runs the node on resume; the row is already there, so it is not written twice.
        progress_path = runtime.context.rt.settings.progress_db
        if progress.answers_recorded(progress_path, state["session_id"]) < questions_asked:
            progress.record_answer(
                progress_path,
                state["session_id"],
                state["topic"],
                state["style"],
                question["prompt"],
                grade_d["score"],
                questions_asked,
                state["questions_target"],
                difficulty=state.get("difficulty"),
            )
        entry = _feedback_entry(state)
        log_event(
            log,
            "screener.record",
            topic=state["topic"],
            score=grade_d["score"],
            asked=questions_asked,
        )
        # One new entry: the reducer on `history` appends it.
        return {"history": [entry], "questions_asked": questions_asked, "last_feedback": entry}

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

    # The Literal return types name the possible next nodes; LangGraph reads them as the edges.
    def route_after_grade(state: ScreenerState) -> Literal["follow_up_ask", "record"]:
        return "follow_up_ask" if state.get("pending_follow_up") else "record"

    def route_after_record(state: ScreenerState) -> Literal["pick_topic", "summarize"]:
        return "pick_topic" if state["questions_asked"] < state["questions_target"] else "summarize"

    graph = StateGraph(ScreenerState, context_schema=ScreenerContext)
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
    graph.add_conditional_edges("grade", route_after_grade)
    graph.add_edge("follow_up_ask", "fold_follow_up")
    graph.add_edge("fold_follow_up", "record")
    graph.add_conditional_edges("record", route_after_record)
    graph.add_edge("summarize", END)
    return graph


def build_graph(settings: Any, store: Any = None) -> tuple[CompiledStateGraph, sqlite3.Connection]:
    """Compile the screener graph with a SQLite checkpointer keyed by thread_id = session id.

    Returns the compiled graph and the open connection, so the caller controls its lifetime
    (closing it does not touch the checkpointed data, it just releases the file handle). The
    graph needs only `settings` (for the checkpoint path): running it takes a
    `ScreenerContext` per call (`screener_context()`), while `get_state` and
    `get_state_history` need none.

    `store` is an optional LangGraph `BaseStore` for long-term memory across sessions. The
    checkpointer only remembers one session (one thread); a store is shared by every thread,
    and a node reaches it as `runtime.store` (or a `store: BaseStore` parameter). None of the
    shipped nodes use it yet: it is the hook for a screener that remembers past sessions.
    """
    settings.checkpoints_db.parent.mkdir(parents=True, exist_ok=True)
    # check_same_thread=False: LangGraph writes checkpoints from a background thread, and
    # SqliteSaver serialises access to the connection with its own lock.
    conn = sqlite3.connect(str(settings.checkpoints_db), check_same_thread=False)
    saver = SqliteSaver(conn)
    saver.setup()
    compiled = _build_graph_def().compile(checkpointer=saver, store=store)
    return compiled, conn
