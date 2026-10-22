"""A hand-written screener question bank, as an alternative to generating every question.

Generated questions are fresh every time but vary in quality, and their rubric is only as good
as the model that wrote it. Bank questions are fixed: each one has a prompt, 3 to 5 rubric
points, a difficulty and a model answer written by hand, so the same question can be asked
again and again (useful for spotting progress, and for measuring the grader itself).

Each question names the documents it is grounded in the same way eval datasets do: a corpus
source, a path, and an optional heading prefix (for Python, the qualified name), never a chunk
id. When a session asks a bank question, those documents are looked up in the index and handed
to the grader exactly like retrieved chunks, together with the model answer as one more
reference document. A document the index does not have (an older or partial ingest) is
replaced by an ordinary search on the question, so the grader always has something to cite.

Sessions draw from the bank with `slop screener --bank` or `SLOP_SCREENER_QUESTIONS=bank`.
"""

from __future__ import annotations

import random
import sqlite3
from collections import Counter
from collections.abc import Iterable, Sequence
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml
from pydantic import BaseModel, Field, ValidationError, model_validator
from qdrant_client import models

from ..errors import SlopError
from ..evals.datasets import ExpectedSource
from ..schemas import Chunk, Question, RetrievedChunk, RubricPoint
from .styles import LEVELS, STYLE_NAMES, Level, StyleName
from .topics import TOPIC_NAMES, get_topic

if TYPE_CHECKING:
    from ..runtime import Runtime

BANK_PATH = Path(__file__).resolve().parents[3] / "evals" / "screener" / "question-bank.yaml"

# The model answer goes to the grader as one more document, under this source name.
REFERENCE_SOURCE = "question-bank"
# How many chunks one named document may contribute: a heading prefix can match a whole page.
CHUNKS_PER_SOURCE = 2


class QuestionBankError(SlopError):
    """The question bank file is missing or does not validate."""

    exit_code = 2


class BankSource(ExpectedSource):
    """A document a bank question is grounded in: a corpus source, a path and an optional
    heading prefix, as in the eval datasets. For Python the heading is a qualified name, and a
    method also matches its class's chunk when the class was small enough to stay whole."""

    def matches(self, source: str, path: str, heading: str) -> bool:
        if super().matches(source, path, heading):
            return True
        if self.heading is None or source != self.source or path != self.path:
            return False
        return bool(heading) and self.heading.lower().startswith(heading.lower() + ".")


class BankRubricPoint(BaseModel):
    point: str = Field(min_length=3)
    source: int = Field(ge=1, description="1-based index into the question's sources")


class BankQuestion(BaseModel):
    id: str = Field(pattern=r"^[a-z0-9][a-z0-9-]*$")
    topic: str
    style: StyleName
    difficulty: Level
    prompt: str = Field(min_length=10)
    sources: list[BankSource] = Field(min_length=1)
    rubric: list[BankRubricPoint] = Field(min_length=3, max_length=5)
    model_answer: str = Field(min_length=20)

    @model_validator(mode="after")
    def _check(self) -> BankQuestion:
        if self.topic not in TOPIC_NAMES:
            raise ValueError(f"unknown topic {self.topic!r}; choose from {', '.join(TOPIC_NAMES)}")
        for p in self.rubric:
            if p.source > len(self.sources):
                raise ValueError(
                    f"rubric point {p.point!r} cites source {p.source}, but the question "
                    f"has {len(self.sources)} source(s)"
                )
        if self.style == "code-reading":
            if not get_topic(self.topic).supports("code-reading"):
                raise ValueError(f"topic {self.topic!r} has no code to ask a code-reading question")
            code = [s.path for s in self.sources if s.path.endswith(".py")]
            if not code:
                raise ValueError("a code-reading question needs a Python source")
            if not any(path in self.prompt for path in code):
                raise ValueError("a code-reading question must name its file path in the prompt")
        return self

    def to_question(self, retrieved: Sequence[RetrievedChunk]) -> Question:
        """The question as the screener asks it: each rubric point grounded in the first
        retrieved chunk of its named source, or in the reference answer when the index has
        nothing for that source."""
        reference = reference_chunk_id(self.id)
        rubric = []
        for p in self.rubric:
            want = self.sources[p.source - 1]
            hit = next(
                (
                    r.chunk.id
                    for r in retrieved
                    if want.matches(r.chunk.source, r.chunk.path, r.chunk.heading)
                ),
                reference,
            )
            rubric.append(RubricPoint(point=p.point, chunk_id=hit))
        return Question(topic=self.topic, style=self.style, prompt=self.prompt, rubric=rubric)


class QuestionBank(BaseModel):
    description: str = ""
    questions: list[BankQuestion] = Field(min_length=1)

    @model_validator(mode="after")
    def _unique_ids(self) -> QuestionBank:
        seen: set[str] = set()
        dupes = sorted({q.id for q in self.questions if q.id in seen or seen.add(q.id)})
        if dupes:
            raise ValueError(f"duplicate question ids: {', '.join(dupes)}")
        return self

    def get(self, question_id: str) -> BankQuestion:
        for q in self.questions:
            if q.id == question_id:
                return q
        raise KeyError(question_id)

    def matching(
        self,
        topics: Iterable[str] | None = None,
        styles: Iterable[str] | None = None,
    ) -> list[BankQuestion]:
        topics = set(topics or TOPIC_NAMES)
        styles = set(styles or STYLE_NAMES)
        return [q for q in self.questions if q.topic in topics and q.style in styles]


def bank_path(configured: Path | str | None = None) -> Path:
    return Path(configured).expanduser() if configured else BANK_PATH


def load_bank(path: Path | str | None = None) -> QuestionBank:
    """Load and validate a question bank. Raises QuestionBankError with every problem found,
    each prefixed by the question id (or position) it belongs to."""
    p = bank_path(path)
    try:
        raw = yaml.safe_load(p.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise QuestionBankError(f"question bank not found: {p}") from exc
    except yaml.YAMLError as exc:
        raise QuestionBankError(f"question bank {p} is not valid YAML: {exc}") from exc
    if not isinstance(raw, dict):
        raise QuestionBankError(f"question bank {p} must be a mapping with a `questions` list")
    try:
        return QuestionBank.model_validate(raw)
    except ValidationError as exc:
        raise QuestionBankError(f"question bank {p} is invalid: {_describe(exc, raw)}") from exc


@lru_cache(maxsize=4)
def _cached(path: str, mtime: float) -> QuestionBank:
    return load_bank(path)


def cached_bank(path: Path | str | None = None) -> QuestionBank:
    """load_bank, re-read only when the file changes."""
    p = bank_path(path)
    try:
        mtime = p.stat().st_mtime
    except FileNotFoundError as exc:
        raise QuestionBankError(f"question bank not found: {p}") from exc
    return _cached(str(p), mtime)


def _describe(exc: ValidationError, raw: dict) -> str:
    questions = raw.get("questions") if isinstance(raw.get("questions"), list) else []
    problems = []
    for e in exc.errors()[:10]:
        loc = list(e["loc"])
        where = ".".join(str(x) for x in loc) or "bank"
        if len(loc) >= 2 and loc[0] == "questions" and isinstance(loc[1], int):
            item = questions[loc[1]] if loc[1] < len(questions) else None
            qid = item.get("id") if isinstance(item, dict) else None
            rest = ".".join(str(x) for x in loc[2:])
            where = f"{qid or f'question #{loc[1] + 1}'}{'.' + rest if rest else ''}"
        problems.append(f"{where}: {e['msg']}")
    more = len(exc.errors()) - len(problems)
    return "; ".join(problems) + (f"; and {more} more" if more > 0 else "")


# -- choosing a question ------------------------------------------------------------------------


def asked_counts(progress_db: Path) -> Counter[str]:
    """How often each question text has been answered, from the progress database."""
    if not progress_db.exists():
        return Counter()
    conn = sqlite3.connect(progress_db)
    try:
        rows = conn.execute("SELECT question, COUNT(*) FROM answers GROUP BY question").fetchall()
    except sqlite3.OperationalError:
        return Counter()
    finally:
        conn.close()
    return Counter(dict(rows))


def choose_question(
    candidates: Sequence[BankQuestion],
    difficulty: str,
    rng: random.Random,
    asked: Counter[str] | None = None,
    avoid: Iterable[str] = (),
) -> BankQuestion:
    """Pick one question: the closest difficulty to the one wanted, then the least-answered
    prompt (so a bank is worked through before anything repeats), then at random. Questions
    whose prompt is in `avoid` (already asked this session) are only used when nothing else
    is left."""
    if not candidates:
        raise QuestionBankError("no bank question matches this topic and style")
    asked = asked or Counter()
    avoid = set(avoid)
    pool = [q for q in candidates if q.prompt not in avoid] or list(candidates)
    want = LEVELS.index(difficulty) if difficulty in LEVELS else 1

    def distance(q: BankQuestion) -> int:
        return abs(LEVELS.index(q.difficulty) - want)

    best = min(distance(q) for q in pool)
    pool = [q for q in pool if distance(q) == best]
    fewest = min(asked[q.prompt] for q in pool)
    pool = [q for q in pool if asked[q.prompt] == fewest]
    return rng.choice(sorted(pool, key=lambda q: q.id))


# -- grounding ----------------------------------------------------------------------------------


def reference_chunk_id(question_id: str) -> str:
    return f"bank-{question_id}"


def reference_chunk(q: BankQuestion) -> Chunk:
    """The model answer as a document the grader can read and cite."""
    return Chunk(
        id=reference_chunk_id(q.id),
        source=REFERENCE_SOURCE,
        path="evals/screener/question-bank.yaml",
        title="Question bank",
        heading=f"{q.id} > Model answer",
        text=q.model_answer.strip(),
    )


def _named_chunks(rt: Runtime, want: ExpectedSource) -> list[Chunk]:
    flt = models.Filter(
        must=[
            models.FieldCondition(key="source", match=models.MatchValue(value=want.source)),
            models.FieldCondition(key="path", match=models.MatchValue(value=want.path)),
        ]
    )
    hits = [c for c in rt.store.all_chunks(flt) if want.matches(c.source, c.path, c.heading)]
    hits.sort(key=lambda c: (c.line_start or 0, c.heading, c.id))
    return hits[:CHUNKS_PER_SOURCE]


def ground(rt: Runtime, q: BankQuestion) -> tuple[list[RetrievedChunk], int]:
    """The documents a bank question is graded against: the chunks of each named source that
    the index has, then a plain search on the question when one or more sources are missing,
    after the context guard. The model answer is always last. Returns the chunks and the
    number of named sources the index did not have."""
    chunks: list[Chunk] = []
    missing = 0
    for want in q.sources:
        found = _named_chunks(rt, want)
        if not found:
            missing += 1
        chunks.extend(c for c in found if c.id not in {x.id for x in chunks})
    retrieved = [RetrievedChunk(chunk=c, score=1.0, rank=i) for i, c in enumerate(chunks, 1)]
    if missing:
        have = {r.chunk.id for r in retrieved}
        extra = [r for r in rt.retriever.search(q.prompt) if r.chunk.id not in have]
        retrieved.extend(extra[: max(1, rt.retriever.top_k - len(retrieved))])
    kept, _ = rt.guardrails.check_context(retrieved)
    ref = RetrievedChunk(chunk=reference_chunk(q), score=1.0, rank=len(kept) + 1)
    return [*kept, ref], missing


def counts(bank: QuestionBank) -> dict[str, Any]:
    """Questions per topic, style and difficulty, for docs and tests."""
    return {
        "total": len(bank.questions),
        "topics": dict(Counter(q.topic for q in bank.questions)),
        "styles": dict(Counter(q.style for q in bank.questions)),
        "difficulty": dict(Counter(q.difficulty for q in bank.questions)),
    }
