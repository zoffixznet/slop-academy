"""Teaching a small model to grade: the training set and the measurements behind a
fine-tuned screener grader (lab 46).

The grader is a narrow task with a fixed prompt (`grade_messages()`) and a fixed output
(`Grade`), which makes it a candidate for a small model trained on the default grader's own
verdicts. Three things live here:

- the answer ladder: for every bank question, five answers whose order is known in advance
  (the bank's model answer, its first half, another question's answer on the same topic, a
  one-line dodge and nothing at all), so one question yields five grades across the scale;
- the split: whole questions are held out, two per topic, before anything is graded, and the
  held-out ids are written to a file so every later step reads the same split;
- the statistics: agreement between two graders (exact, within one, quadratic-weighted kappa,
  rubric-point agreement), ladder-order violations, test-retest spread, and a cluster
  bootstrap that resamples questions, because the five rungs of one question share its
  rubric and documents and are not independent observations.

A training example is the exact prompt `grade_answer()` sends (after PII redaction) and the
tidied `Grade` it returned, in the prompt-completion chat shape training libraries take.
"""

from __future__ import annotations

import json
import random
import re
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..evals.stats import Interval
from ..schemas import Grade, Question, RetrievedChunk
from .bank import BankQuestion, QuestionBank, ground
from .graph import grade_messages
from .session import graded_turns

# The ladder, best answer first. `rank` orders the rungs a grader should keep apart: the
# dodge and the neighbour's answer are both wrong answers and get the same rank, so their
# relative order is not counted as a violation either way.
RUNGS: tuple[str, ...] = ("strong", "half", "neighbour", "weak", "empty")
RUNG_RANK: dict[str, int] = {"strong": 0, "half": 1, "neighbour": 2, "weak": 2, "empty": 3}

WEAK_ANSWER = (
    "It depends on the trade-offs; you would pick whichever fits the constraints best and "
    "measure it."
)

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True)
class Turn:
    """One question as the grader sees it, with the answers to grade it on. `answers` maps a
    rung name to the answer text: the five ladder rungs for a bank question, or `typed` for an
    answer taken from a recorded session."""

    question_id: str
    topic: str
    style: str
    difficulty: str | None
    question: Question
    retrieved: list[RetrievedChunk]
    answers: dict[str, str]
    recorded_score: int | None = None  # the grade on record, for a session's typed answer

    def to_dict(self) -> dict[str, Any]:
        return {
            "question_id": self.question_id,
            "topic": self.topic,
            "style": self.style,
            "difficulty": self.difficulty,
            "question": self.question.model_dump(),
            "retrieved": [r.model_dump() for r in self.retrieved],
            "answers": dict(self.answers),
            "recorded_score": self.recorded_score,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> Turn:
        return cls(
            question_id=raw["question_id"],
            topic=raw["topic"],
            style=raw["style"],
            difficulty=raw.get("difficulty"),
            question=Question.model_validate(raw["question"]),
            retrieved=[RetrievedChunk.model_validate(r) for r in raw["retrieved"]],
            answers=dict(raw["answers"]),
            recorded_score=raw.get("recorded_score"),
        )


# --- the ladder ------------------------------------------------------------------------------


def half_answer(text: str) -> str:
    """The first half of an answer, cut at a sentence boundary (the first half of its words
    when it is a single sentence). Covers some of the rubric, never all of it."""
    sentences = [s for s in _SENTENCE_END.split(text.strip()) if s]
    if len(sentences) > 1:
        return " ".join(sentences[: (len(sentences) + 1) // 2])
    words = text.split()
    return " ".join(words[: max(1, len(words) // 2)])


def neighbour_answer(q: BankQuestion, bank: QuestionBank, rng: random.Random) -> str:
    """Another bank question's model answer on the same topic (the same style when there is
    one): fluent, on the topic, and not an answer to this question. The hardest wrong answer
    a grader meets, and the one a fluency-biased grader scores too high."""
    same_topic = [o for o in bank.questions if o.topic == q.topic and o.id != q.id]
    if not same_topic:
        same_topic = [o for o in bank.questions if o.id != q.id]
    same_style = [o for o in same_topic if o.style == q.style]
    pool = sorted(same_style or same_topic, key=lambda o: o.id)
    return rng.choice(pool).model_answer.strip()


def ladder(q: BankQuestion, bank: QuestionBank, seed: int = 0) -> dict[str, str]:
    """The five answers for one bank question, deterministic for a (question, seed)."""
    rng = random.Random(f"{seed}:{q.id}")
    strong = q.model_answer.strip()
    return {
        "strong": strong,
        "half": half_answer(strong),
        "neighbour": neighbour_answer(q, bank, rng),
        "weak": WEAK_ANSWER,
        "empty": "",
    }


def bank_turns(rt: Any, bank: QuestionBank, ids: Iterable[str], seed: int = 0) -> list[Turn]:
    """The ladder turns for the bank questions `ids`, grounded in the index exactly as a bank
    session grounds them (`ground()`: the named documents, then the model answer last)."""
    turns = []
    for qid in ids:
        q = bank.get(qid)
        retrieved, _missing = ground(rt, q)
        turns.append(
            Turn(
                question_id=q.id,
                topic=q.topic,
                style=q.style,
                difficulty=q.difficulty,
                question=q.to_question(retrieved),
                retrieved=retrieved,
                answers=ladder(q, bank, seed),
            )
        )
    return turns


def session_turns(settings: Any, session_ids: Iterable[str], bank: QuestionBank) -> list[Turn]:
    """Each graded answer of the recorded sessions as a one-rung turn (`typed`), keyed by the
    bank question it asked when the prompt matches one, else by the session and turn number,
    so a generated question splits as itself. The recorded score is kept for reference; the
    target is re-graded like every other turn."""
    by_prompt = {q.prompt.strip(): q.id for q in bank.questions}
    turns = []
    for sid in session_ids:
        for gt in graded_turns(settings, sid):
            qid = by_prompt.get(gt.question.prompt.strip(), f"session-{sid[:8]}-{gt.index}")
            turns.append(
                Turn(
                    question_id=qid,
                    topic=gt.topic,
                    style=gt.style,
                    difficulty=gt.difficulty,
                    question=gt.question,
                    retrieved=gt.retrieved,
                    answers={"typed": gt.answer},
                    recorded_score=gt.grade.score,
                )
            )
    return turns


# --- the split ---------------------------------------------------------------------------------


def split_heldout(bank: QuestionBank, per_topic: int = 2, seed: int = 0) -> list[str]:
    """Held-out question ids: `per_topic` from every topic, spread over its styles, drawn
    once from a seeded generator. Whole questions, never single answers: the five rungs of
    one question share its rubric, and a split by answer would hand the rubric to the
    student on both sides."""
    rng = random.Random(seed)
    held: list[str] = []
    by_topic: dict[str, list[BankQuestion]] = {}
    for q in sorted(bank.questions, key=lambda q: q.id):
        by_topic.setdefault(q.topic, []).append(q)
    for topic in sorted(by_topic):
        pool = by_topic[topic][:]
        rng.shuffle(pool)
        picked: list[BankQuestion] = []
        for q in pool:  # distinct styles first, then whatever is left
            if len(picked) < per_topic and q.style not in {p.style for p in picked}:
                picked.append(q)
        for q in pool:
            if len(picked) < per_topic and q not in picked:
                picked.append(q)
        held.extend(q.id for q in picked)
    return sorted(held)


def training_order(
    turns: Sequence[Turn], heldout: set[str], done: set[tuple[str, str]]
) -> list[tuple[Turn, str]]:
    """The (turn, rung) pairs still to grade, in the order a budget should spend on them:
    questions already half graded first (so a stopped run finishes them), then one question
    per topic in turn, counting the questions a topic already has in the set, so a run
    stopped at any `--limit` leaves every topic represented about equally; held-out
    questions keep their place in the same rotation."""
    rank: dict[str, int] = {}
    graded = Counter(t.topic for t in turns if any((t.question_id, r) in done for r in t.answers))
    seen: Counter[str] = Counter()
    for t in sorted(turns, key=lambda t: t.question_id):
        rungs_done = sum((t.question_id, r) in done for r in t.answers)
        if rungs_done == len(t.answers):
            continue
        if rungs_done:
            rank[t.question_id] = -1
            continue
        rank[t.question_id] = graded[t.topic] + seen[t.topic]
        seen[t.topic] += 1
    todo = [(t, r) for t in turns for r in t.answers if (t.question_id, r) not in done]
    todo.sort(key=lambda item: (rank[item[0].question_id], item[0].topic, item[0].question_id))
    return todo


def read_ids(text: str) -> list[str]:
    return [line.strip() for line in text.splitlines() if line.strip() and not line.startswith("#")]


# --- training rows -----------------------------------------------------------------------------


def constrained_key_order(schema: Mapping[str, Any]) -> list[str]:
    """The key order Ollama's schema-constrained decoding forces on an object: the required
    properties in alphabetical order, then the optional ones, also alphabetical. Its grammar
    converter holds the schema in a sorted map, so the order the schema lists them in is lost:
    `Grade` is declared score first, but a constrained grade starts with `covered`."""
    props = sorted(schema.get("properties", {}))
    required = set(schema.get("required", ()))
    return [p for p in props if p in required] + [p for p in props if p not in required]


def _constrained(value: Any, schema: Mapping[str, Any], defs: Mapping[str, Any]) -> Any:
    ref = schema.get("$ref")
    if ref:
        schema = defs[ref.rsplit("/", 1)[-1]]
    if isinstance(value, dict) and "properties" in schema:
        return {
            k: _constrained(value[k], schema["properties"][k], defs)
            for k in constrained_key_order(schema)
            if k in value
        }
    if isinstance(value, list) and "items" in schema:
        return [_constrained(v, schema["items"], defs) for v in value]
    return value


def grade_json(grade: Grade) -> str:
    """The target text: the tidied grade as JSON, keys in the order the served model is forced
    to emit them (`constrained_key_order()`), nested citations included. Training on the
    declared order teaches the model to write the score first, and the decoder then makes it
    write the rubric points, the feedback and the model answer before the score instead."""
    schema = Grade.model_json_schema()
    return json.dumps(
        _constrained(grade.model_dump(), schema, schema.get("$defs", {})), ensure_ascii=False
    )


def reorder_completion(content: str) -> str:
    """A completion written in another key order, rewritten by `grade_json()`."""
    return grade_json(Grade.model_validate_json(content))


def training_row(
    turn: Turn,
    rung: str,
    clean_answer: str,
    grade: Grade,
    *,
    heldout: bool,
    llm_calls: int = 1,
    dropped_citations: int = 0,
) -> dict[str, Any]:
    """One prompt-completion example in the conversational shape TRL takes, plus the fields
    the split and the counts need. `clean_answer` is the answer as the grader saw it (after
    PII redaction), so the prompt is what `grade_answer()` sent, token for token."""
    system, user = grade_messages(
        turn.question,
        turn.retrieved,
        clean_answer,
        topic=turn.topic,
        style=turn.style,
        difficulty=turn.difficulty,
    )
    return {
        "prompt": [
            {"role": "system", "content": system.content},
            {"role": "user", "content": user.content},
        ],
        "completion": [{"role": "assistant", "content": grade_json(grade)}],
        "chat_template_kwargs": {"enable_thinking": False},
        "question_id": turn.question_id,
        "rung": rung,
        "topic": turn.topic,
        "style": turn.style,
        "difficulty": turn.difficulty,
        "score": grade.score,
        "covered": list(grade.covered),
        "heldout": heldout,
        "llm_calls": llm_calls,
        "dropped_citations": dropped_citations,
    }


def score_counts(rows: Iterable[Mapping[str, Any]]) -> dict[int, int]:
    counts = dict.fromkeys(range(6), 0)
    for row in rows:
        counts[int(row["score"])] = counts.get(int(row["score"]), 0) + 1
    return counts


# --- statistics --------------------------------------------------------------------------------

Pair = tuple[int, int]


def exact_agreement(pairs: Sequence[Pair]) -> float | None:
    return float(np.mean([a == b for a, b in pairs])) if pairs else None


def within_one(pairs: Sequence[Pair]) -> float | None:
    return float(np.mean([abs(a - b) <= 1 for a, b in pairs])) if pairs else None


def mean_abs_error(pairs: Sequence[Pair]) -> float | None:
    return float(np.mean([abs(a - b) for a, b in pairs])) if pairs else None


def weighted_kappa(pairs: Sequence[Pair], levels: int = 6) -> float | None:
    """Quadratic-weighted Cohen's kappa over the 0 to 5 score levels: 1 - the weighted
    observed disagreement over the weighted disagreement expected from the two marginals.
    None with fewer than two pairs, 1.0 when the pairs agree and nothing varies."""
    if len(pairs) < 2:
        return None
    observed = np.zeros((levels, levels))
    for a, b in pairs:
        observed[a, b] += 1
    observed /= observed.sum()
    expected = np.outer(observed.sum(axis=1), observed.sum(axis=0))
    weights = np.array([[(i - j) ** 2 for j in range(levels)] for i in range(levels)], float)
    weights /= (levels - 1) ** 2
    denominator = float((weights * expected).sum())
    if denominator <= 1e-12:
        return 1.0
    return float(1.0 - (weights * observed).sum() / denominator)


def covered_agreement(a: Iterable[int], b: Iterable[int], points: int) -> float:
    """The share of rubric points two grades put in the same list (both covered or both
    missed)."""
    if points <= 0:
        return 1.0
    sa, sb = set(a), set(b)
    return 1.0 - len(sa ^ sb) / points


def ladder_violations(scores: Mapping[str, int]) -> tuple[int, int]:
    """(violations, comparable pairs): over every pair of rungs with a known order, how
    often the worse answer scored higher than the better one."""
    rungs = [r for r in scores if r in RUNG_RANK]
    violations = pairs = 0
    for i, a in enumerate(rungs):
        for b in rungs[i + 1 :]:
            if RUNG_RANK[a] == RUNG_RANK[b]:
                continue
            pairs += 1
            better, worse = (a, b) if RUNG_RANK[a] < RUNG_RANK[b] else (b, a)
            if scores[worse] > scores[better]:
                violations += 1
    return violations, pairs


def cluster_bootstrap(
    clusters: Mapping[str, Sequence[Any]],
    statistic: Callable[[list[Any]], float | None],
    resamples: int = 2000,
    seed: int = 0,
    confidence: float = 0.95,
) -> Interval | None:
    """`statistic` over everything in the clusters, with a percentile interval from
    resampling whole clusters (questions) with replacement. The items of one question share
    its rubric and documents, so resampling items would give intervals that are too narrow."""
    keys = list(clusters)
    if not keys:
        return None
    point = statistic([item for k in keys for item in clusters[k]])
    if point is None:
        return None
    if len(keys) == 1 or resamples <= 0:
        return Interval(mean=point, lo=point, hi=point, n=len(keys))
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(resamples):
        pick = rng.integers(0, len(keys), size=len(keys))
        value = statistic([item for i in pick for item in clusters[keys[i]]])
        if value is not None:
            values.append(value)
    tail = (1.0 - confidence) / 2.0 * 100.0
    lo, hi = np.percentile(values, [tail, 100.0 - tail])
    return Interval(mean=point, lo=float(min(lo, point)), hi=float(max(hi, point)), n=len(keys))


# --- the comparison table --------------------------------------------------------------------


@dataclass
class GraderReport:
    """One grader's held-out numbers against the reference grader. Agreement figures are
    means over every (this grader's repeat, reference repeat) pair of the same item, so
    the reference's own row is its test-retest agreement: the ceiling."""

    grader: str
    items: int
    questions: int
    grades: int
    failures: int = 0  # grades with no schema-valid output after every retry
    exact: Interval | None = None
    within_one: Interval | None = None
    kappa: Interval | None = None
    abs_error: Interval | None = None
    covered: Interval | None = None
    violations: Interval | None = None
    retest_exact: Interval | None = None
    retest_sd: float | None = None
    llm_calls: float | None = None
    dropped_citations: float | None = None
    latency_s: float | None = None
    abs_error_by_question: dict[str, float] = field(default_factory=dict)
    scores_by_rung: dict[str, float] = field(default_factory=dict)


def _by_item(rows: Iterable[Mapping[str, Any]]) -> dict[tuple[str, str], list[dict]]:
    items: dict[tuple[str, str], list[dict]] = {}
    for row in rows:
        items.setdefault((row["question_id"], row["rung"]), []).append(dict(row))
    return items


def grader_report(
    rows: Sequence[Mapping[str, Any]],
    grader: str,
    reference: str,
    rubric_sizes: Mapping[str, int],
    resamples: int = 2000,
    seed: int = 0,
) -> GraderReport:
    """`rows` are measurement rows (grader, question_id, rung, repeat, score, covered,
    llm_calls, dropped_citations, latency_s); `rubric_sizes` maps a question id to its rubric
    length. The reference grader's pairs exclude a repeat paired with itself. A row with a
    null score (no valid grade after every retry) counts as a failure and toward the calls
    and latency, and is left out of every agreement figure."""
    failed = [r for r in rows if r["grader"] == grader and r.get("score") is None]
    valid = [r for r in rows if r.get("score") is not None]
    mine = _by_item(r for r in valid if r["grader"] == grader)
    theirs = _by_item(r for r in valid if r["grader"] == reference)
    own = grader == reference
    score_pairs: dict[str, list[Pair]] = {}
    covered_values: dict[str, list[float]] = {}
    retest_pairs: dict[str, list[Pair]] = {}
    ladders: dict[str, list[tuple[int, int]]] = {}
    for (qid, rung), grades in mine.items():
        for g in grades:
            for t in theirs.get((qid, rung), []):
                if own and t["repeat"] == g["repeat"]:
                    continue
                score_pairs.setdefault(qid, []).append((int(g["score"]), int(t["score"])))
                covered_values.setdefault(qid, []).append(
                    covered_agreement(g["covered"], t["covered"], rubric_sizes.get(qid, 0))
                )
        for i, g in enumerate(grades):
            for h in grades[i + 1 :]:
                retest_pairs.setdefault(qid, []).append((int(g["score"]), int(h["score"])))
    by_repeat: dict[tuple[str, int], dict[str, int]] = {}
    for (qid, rung), grades in mine.items():
        for g in grades:
            by_repeat.setdefault((qid, int(g["repeat"])), {})[rung] = int(g["score"])
    for (qid, _rep), scores in by_repeat.items():
        ladders.setdefault(qid, []).append(ladder_violations(scores))

    def rate(items: list[tuple[int, int]]) -> float | None:
        pairs = sum(p for _, p in items)
        return sum(v for v, _ in items) / pairs if pairs else None

    def boot(clusters, statistic):
        return cluster_bootstrap(clusters, statistic, resamples=resamples, seed=seed)

    all_mine = [g for grades in mine.values() for g in grades]
    spent = all_mine + [dict(r) for r in failed]
    spreads = [
        np.std([g["score"] for g in grades], ddof=1) for grades in mine.values() if len(grades) > 1
    ]
    report = GraderReport(
        grader=grader,
        items=len(mine),
        questions=len({qid for qid, _ in mine}),
        grades=len(all_mine),
        failures=len(failed),
        exact=boot(score_pairs, exact_agreement),
        within_one=boot(score_pairs, within_one),
        kappa=boot(score_pairs, weighted_kappa),
        abs_error=boot(score_pairs, mean_abs_error),
        covered=boot(covered_values, lambda v: float(np.mean(v)) if v else None),
        violations=boot(ladders, rate),
        retest_exact=boot(retest_pairs, exact_agreement),
        retest_sd=float(np.sqrt(np.mean(np.square(spreads)))) if spreads else None,
        llm_calls=float(np.mean([g["llm_calls"] for g in spent])) if spent else None,
        dropped_citations=(
            float(np.mean([g["dropped_citations"] for g in all_mine])) if all_mine else None
        ),
        latency_s=(
            float(np.mean([g["latency_s"] for g in spent if g.get("latency_s") is not None]))
            if any(g.get("latency_s") is not None for g in spent)
            else None
        ),
        abs_error_by_question={
            qid: float(np.mean([abs(a - b) for a, b in pairs]))
            for qid, pairs in score_pairs.items()
        },
    )
    by_rung: dict[str, list[int]] = {}
    for (_qid, rung), grades in mine.items():
        by_rung.setdefault(rung, []).extend(int(g["score"]) for g in grades)
    report.scores_by_rung = {r: float(np.mean(v)) for r, v in by_rung.items()}
    return report


def _cell(value: Interval | float | None, digits: int = 2) -> str:
    if value is None:
        return "-"
    if isinstance(value, Interval):
        return f"{value.mean:.{digits}f} [{value.lo:.{digits}f}, {value.hi:.{digits}f}]"
    return f"{value:.{digits}f}"


def report_table(reports: Sequence[GraderReport], reference: str) -> str:
    """The graders side by side, one row per metric, intervals over questions."""
    header = "| metric | " + " | ".join(f"`{r.grader}`" for r in reports) + " |"
    sep = "|---|" + "---|" * len(reports)
    rows = [
        (
            "held-out questions / items / grades",
            [f"{r.questions} / {r.items} / {r.grades}" for r in reports],
        ),
        ("grades with no valid output", [str(r.failures) for r in reports]),
        (f"exact agreement with `{reference}`", [_cell(r.exact) for r in reports]),
        ("within one point", [_cell(r.within_one) for r in reports]),
        ("quadratic-weighted kappa", [_cell(r.kappa) for r in reports]),
        ("mean absolute score error", [_cell(r.abs_error) for r in reports]),
        ("rubric-point agreement (covered)", [_cell(r.covered) for r in reports]),
        ("ladder-order violations (share of pairs)", [_cell(r.violations) for r in reports]),
        ("test-retest exact agreement", [_cell(r.retest_exact) for r in reports]),
        ("test-retest score SD", [_cell(r.retest_sd) for r in reports]),
        ("model calls per grade", [_cell(r.llm_calls) for r in reports]),
        ("citations dropped per grade", [_cell(r.dropped_citations) for r in reports]),
        ("latency per grade (s)", [_cell(r.latency_s, 1) for r in reports]),
    ]
    lines = [header, sep]
    for label, cells in rows:
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def rung_table(reports: Sequence[GraderReport]) -> str:
    header = "| rung | " + " | ".join(f"`{r.grader}`" for r in reports) + " |"
    lines = [header, "|---|" + "---|" * len(reports)]
    for rung in RUNGS:
        cells = [_cell(r.scores_by_rung.get(rung)) for r in reports]
        lines.append(f"| {rung} | " + " | ".join(cells) + " |")
    return "\n".join(lines)
