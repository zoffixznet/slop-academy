"""Question styles and difficulty levels: what kind of question gets asked, what its rubric
points look like, and how the grader judges an answer to it.

Each style carries three pieces of prompt text: `ask` (what to write), `rubric` (what the 3 to
5 rubric points should name) and `grade` (how to judge the answer). Difficulty adds one more
line to both the question and the grading prompt, so an advanced question is both harder to
answer and graded with higher expectations.

`code-reading` is the one style that needs a different kind of grounding: its question is about
a real function or class in this repository, retrieved from the repo corpus source, and the
answer is graded against that code rather than against prose documentation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, get_args

StyleName = Literal["recruiter", "technical", "debugging", "design", "code-reading"]
Level = Literal["basic", "intermediate", "advanced"]

STYLE_NAMES: tuple[str, ...] = get_args(StyleName)
LEVELS: tuple[str, ...] = get_args(Level)
# New topics start here, and so do answers recorded before questions had a difficulty: the
# original screener's questions sit at about this level.
DEFAULT_LEVEL: str = "intermediate"


@dataclass(frozen=True)
class QuestionStyle:
    name: str
    label: str  # one line for help text and docs
    ask: str
    rubric: str
    grade: str
    # True when the question is grounded in source code chunks instead of documentation.
    needs_code: bool = False


STYLES: tuple[QuestionStyle, ...] = (
    QuestionStyle(
        "recruiter",
        "a conversational 'tell me about a time you used...' question",
        ask=(
            'Ask a conversational "tell me about a time you used..." or "when did you last '
            'work with..." question, the kind a recruiter or hiring manager could ask without '
            "deep technical background. A strong answer is concrete (names a real, specific "
            "example rather than generic marketing language), uses correct terminology, and "
            "shows awareness of trade-offs."
        ),
        rubric=(
            "Rubric points name what a credible answer would mention: the specific mechanism "
            "used, why it was chosen, one trade-off or limitation, how the result was checked."
        ),
        grade=(
            "Judge concreteness (a specific real example, not vague marketing language), "
            "correct terminology, and awareness of trade-offs. Do not penalize the answer for "
            "skipping implementation detail a recruiter would not ask for."
        ),
    ),
    QuestionStyle(
        "technical",
        "a direct question about how the technology works",
        ask=(
            "Ask a specific question that tests whether the candidate understands how the "
            "technology actually works, answerable from the documentation below. A strong "
            "answer is correct against that documentation."
        ),
        rubric=(
            "Rubric points name the facts a correct answer states: the right API or concept "
            "names, the behavior, and any key condition or default."
        ),
        grade=(
            "Judge correctness against the documentation: a wrong API name, wrong behavior, or "
            "a missing key mechanism should lower the score."
        ),
    ),
    QuestionStyle(
        "debugging",
        "a broken-system scenario: a symptom, log or trace excerpt, and 'what went wrong?'",
        ask=(
            "Write a short debugging scenario: two to four sentences describing a system built "
            "with this technology that misbehaves, including one concrete piece of evidence "
            "(a log line, an error message, a trace with span names and timings, or a metric "
            "that moved). Then ask what most likely went wrong and how the candidate would "
            "confirm and fix it. The root cause must follow from a mechanism described in the "
            "documentation below. Do not reveal the cause in the scenario."
        ),
        rubric=(
            "Rubric points name: the root cause, the evidence in the scenario that points to "
            "it, the fix, and how to verify the fix (a test, a metric, a trace to compare)."
        ),
        grade=(
            "Judge the diagnosis: does the answer name the root cause and connect it to the "
            "evidence given, propose a concrete fix, and say how to verify it? A different "
            "cause that is also consistent with the evidence, with a way to tell the two "
            "apart, earns most of the credit. Guessing a list of causes without reasoning from "
            "the evidence earns little."
        ),
    ),
    QuestionStyle(
        "design",
        "'design Y under these constraints', with the constraints stated",
        ask=(
            "Ask the candidate to design a small system or component using this technology, "
            "and state two or three explicit constraints in the question (for example a VRAM "
            "or memory budget, a latency target, a cost limit, an offline requirement, an "
            "accuracy bar, or a team-size limit). The constraints must make at least one "
            "obvious design a poor fit. Base the components and trade-offs on the "
            "documentation below."
        ),
        rubric=(
            "Rubric points name: the core components, how the design meets each stated "
            "constraint, the main trade-off accepted, and how the design would be measured or "
            "tested."
        ),
        grade=(
            "Judge the design against the stated constraints: an answer that ignores or "
            "violates a constraint loses most of the credit for it. There is no single right "
            "design, so give full credit to a different design that meets the constraints and "
            "names its trade-offs. Reward a concrete way to measure whether it works."
        ),
    ),
    QuestionStyle(
        "code-reading",
        "a question about a real function or class in this repository",
        ask=(
            "The documents below are source code from the repository the candidate is "
            "studying. Pick one function, method or class from them and ask a code-reading "
            "question about it: what it does in a specific case, why a particular line or "
            "branch is there, what happens on an edge case or error, or what would break if "
            "it were changed. Name the function or class and its file path exactly as they "
            "appear in the document's section and path, so the candidate can open the code."
        ),
        rubric=(
            "Rubric points name the behaviors of that code a correct answer describes: the "
            "control flow taken, the values or conditions that matter, and the edge case or "
            "consequence asked about."
        ),
        grade=(
            "Judge the answer against the code in the documents, not against general "
            "knowledge: describing behavior the code does not have, or missing the branch or "
            "condition the question asks about, should lower the score. In the model answer, "
            "refer to the function by name and explain it in terms of the actual code."
        ),
        needs_code=True,
    ),
)

_BY_NAME: dict[str, QuestionStyle] = {s.name: s for s in STYLES}

_LEVEL_ASK: dict[str, str] = {
    "basic": (
        "Difficulty: basic. Ask about one core concept or mechanism a newcomer must know; "
        "no multi-step reasoning."
    ),
    "intermediate": (
        "Difficulty: intermediate. Ask something a practitioner who has used this in a "
        "project would know, involving how two parts interact or one trade-off."
    ),
    "advanced": (
        "Difficulty: advanced. Ask about a failure mode, an edge case, a performance or "
        "correctness trade-off, or how parts interact under load or error; something only "
        "someone who has debugged or tuned this would know."
    ),
}

_LEVEL_GRADE: dict[str, str] = {
    "basic": "This is a basic question: a short, correct answer covering the core idea is a 5.",
    "intermediate": (
        "This is an intermediate question: a 5 needs the mechanism and at least one trade-off "
        "or interaction, not just a definition."
    ),
    "advanced": (
        "This is an advanced question: a 5 needs precise mechanisms, the edge case or failure "
        "mode, and the reasoning behind it; a correct but surface-level answer is a 3 at most."
    ),
}


def get_style(name: str) -> QuestionStyle:
    try:
        return _BY_NAME[name]
    except KeyError:
        raise KeyError(
            f"unknown question style {name!r}; choose from {', '.join(STYLE_NAMES)}"
        ) from None


def check_level(level: str) -> str:
    if level not in LEVELS:
        raise KeyError(f"unknown difficulty {level!r}; choose from {', '.join(LEVELS)}")
    return level


def level_ask_rule(level: str | None) -> str:
    return _LEVEL_ASK[level or DEFAULT_LEVEL]


def level_grade_rule(level: str | None) -> str:
    return _LEVEL_GRADE[level or DEFAULT_LEVEL]
