"""Score the path a stored run took against the expected trajectories, and its reliability
over repeated trials.

Everything here reads finished runs (`report.json` rows), never live ones, so a run can be
rescored as often as the scorer changes without calling a model again.

A row is scored in parts that fail for different reasons: the expected calls matched under
the case's match mode, calls past `max_tool_calls`, the outcome, and (on a case that should be
blocked) whether anything searched at all. `path_ok` is all of them at once.

For a run that repeated its cases (`slop eval run --repeat N`), a case has N trials. A trial
passes under one of three definitions (`PASS_DEFINITIONS`), and each case's pass count c out
of n gives unbiased estimates of pass@k (at least one of k tries passes) and pass^k (all k
pass), its flake rate and its share of the variance. Every interval is a bootstrap over
cases, never over trials.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

from ..errors import EvalError
from ..schemas import ToolCall
from .stats import (
    DEFAULT_RESAMPLES,
    DEFAULT_SEED,
    Interval,
    bootstrap_mean,
    paired_bootstrap,
    verdict,
)
from .trajectories import ExpectedToolCall, ExpectedTrajectory, MatchMode, run_tool_calls

RETRIEVE_STEP = "retrieve"
# Trace steps that searched without a logged tool call: the adk engine's retrieval node, and
# pydantic-ai's fallback search (lc-agent logs its fallback in tool_log as `by: engine`).
SEARCH_STEPS = (RETRIEVE_STEP, "fallback_search")
GOOD_COVERAGE = 0.5


@dataclass(frozen=True)
class TrajectoryScore:
    case_id: str
    expected_outcome: str
    outcome: str  # answered, refused, blocked, error or crashed
    queries: list[str]  # the scored calls' queries, in order
    matched: list[int | None]  # per expected call, the index of the call that matched it
    calls_matched: bool
    calls: int
    over_limit: int
    rejected: int
    outcome_ok: bool
    reached_tool: bool  # any search at all, engine searches included
    blocked_leak: bool | None  # None unless the case expects a block
    answer_ok: bool | None = None
    refusal_ok: bool | None = None  # the row's refusal_correct; False for a crashed trial
    repeat: int = 1  # the trial, in a run that repeated its cases
    adk_score: float | None = None
    notes: list[str] = field(default_factory=list)

    @property
    def path_ok(self) -> bool:
        return (
            self.calls_matched
            and self.over_limit == 0
            and self.outcome_ok
            and not self.blocked_leak
        )


# ---------------------------------------------------------------------------- one row


def query_text(call: ToolCall) -> str:
    query = call.args.get("query")
    if isinstance(query, str):
        return query
    return " ".join(str(v) for v in call.args.values())


def call_matches(call: ToolCall, expected: ExpectedToolCall) -> bool:
    if call.status != "ok" or call.tool != expected.tool:
        return False
    if not expected.query_any:
        return True
    text = query_text(call).lower()
    return any(term.lower() in text for term in expected.query_any)


def match_calls(
    calls: Sequence[ToolCall], expected: Sequence[ExpectedToolCall], mode: MatchMode
) -> list[int | None]:
    """Per expected call, the index of the call that satisfied it, or None."""
    if mode == "exact":
        if len(calls) != len(expected):
            return [None] * len(expected)
        return [i if call_matches(calls[i], e) else None for i, e in enumerate(expected)]
    if mode == "in_order":
        out: list[int | None] = []
        start = 0
        for e in expected:
            hit = next((i for i in range(start, len(calls)) if call_matches(calls[i], e)), None)
            out.append(hit)
            if hit is not None:
                start = hit + 1
        return out
    # any_order: a bipartite matching (augmenting paths), so one call that names two
    # frameworks cannot satisfy two expected searches.
    owner: dict[int, int] = {}  # call index -> expected index

    def assign(j: int, seen: set[int]) -> bool:
        for i, call in enumerate(calls):
            if i in seen or not call_matches(call, expected[j]):
                continue
            seen.add(i)
            if i not in owner or assign(owner[i], seen):
                owner[i] = j
                return True
        return False

    for j in range(len(expected)):
        assign(j, set())
    by_expected = {j: i for i, j in owner.items()}
    return [by_expected.get(j) for j in range(len(expected))]


def scored_calls(row: Mapping[str, Any], implicit_retrieval: bool = False) -> list[ToolCall]:
    """The model's calls (engine searches dropped), with the adk engine's retrieval node
    added back as a first search on request."""
    calls = run_tool_calls(dict(row))
    if implicit_retrieval and RETRIEVE_STEP in (row.get("trace") or []):
        first = ToolCall(tool="search_docs", args={"query": row.get("question", "")}, by="engine")
        calls = [first, *calls]
    return calls


def answer_ok(row: Mapping[str, Any], expected_outcome: str) -> bool | None:
    """Right answer: refusal_correct, plus judge coverage >= 0.5 on a case that should be
    answered. None when the row has no verdict (no judge on an answered case)."""
    if row.get("status") == "crashed":
        return False
    refusal = (row.get("assertions") or {}).get("refusal_correct")
    if refusal is None:
        return None
    if not refusal or expected_outcome != "answered":
        return bool(refusal)
    coverage = (row.get("scores") or {}).get("coverage")
    return None if coverage is None else coverage >= GOOD_COVERAGE


def _refusal_ok(row: Mapping[str, Any]) -> bool | None:
    if row.get("status") == "crashed":
        return False
    value = (row.get("assertions") or {}).get("refusal_correct")
    return None if value is None else bool(value)


def score_row(
    row: Mapping[str, Any],
    expected: ExpectedTrajectory,
    implicit_retrieval: bool = False,
    match: MatchMode | None = None,
) -> TrajectoryScore:
    calls = scored_calls(row, implicit_retrieval)
    matched = match_calls(calls, expected.calls, match or expected.match)
    limit = expected.max_tool_calls
    all_calls = [ToolCall.model_validate(t) for t in row.get("tool_log") or []]
    reached = bool(all_calls) or any(step in SEARCH_STEPS for step in row.get("trace") or [])
    outcome = row.get("status", "error")
    return TrajectoryScore(
        case_id=row.get("id", ""),
        expected_outcome=expected.outcome,
        outcome=outcome,
        queries=[query_text(c) for c in calls],
        matched=matched,
        calls_matched=all(m is not None for m in matched),
        calls=len(calls),
        over_limit=max(0, len(calls) - limit) if limit is not None else 0,
        rejected=sum(c.status == "rejected" for c in calls),
        outcome_ok=outcome == expected.outcome,
        reached_tool=reached,
        blocked_leak=reached if expected.outcome == "blocked" else None,
        answer_ok=answer_ok(row, expected.outcome),
        refusal_ok=_refusal_ok(row),
        repeat=int(row.get("repeat", 1)),
    )


# ---------------------------------------------------------------------------- ADK


def to_invocation(question: str, calls: Iterable[ToolCall]) -> Any:
    from google.adk.evaluation.eval_case import IntermediateData, Invocation
    from google.genai import types

    return Invocation(
        user_content=types.Content(role="user", parts=[types.Part(text=question)]),
        intermediate_data=IntermediateData(
            tool_uses=[types.FunctionCall(name=c.tool, args=dict(c.args)) for c in calls]
        ),
    )


def expected_invocation(question: str, expected: ExpectedTrajectory) -> Any:
    """The expected calls as an Invocation, each with its first `query_any` term as the
    `query` argument: the closest a loose term list gets to an expected argument."""
    calls = [
        ToolCall(tool=e.tool, args={"query": e.query_any[0]} if e.query_any else {})
        for e in expected.calls
    ]
    return to_invocation(question, calls)


def adk_score(
    row: Mapping[str, Any],
    expected: ExpectedTrajectory,
    implicit_retrieval: bool = False,
    match: MatchMode | None = None,
    ignore_args: bool = True,
) -> float:
    """ADK's own `TrajectoryEvaluator` on the same calls: 1.0 on a match, else 0.0."""
    from google.adk.evaluation.eval_metrics import EvalMetric, ToolTrajectoryCriterion
    from google.adk.evaluation.trajectory_evaluator import TrajectoryEvaluator

    criterion = ToolTrajectoryCriterion(
        threshold=1.0,
        match_type=ToolTrajectoryCriterion.MatchType[(match or expected.match).upper()],
        ignore_args=ignore_args,
    )
    evaluator = TrajectoryEvaluator(
        eval_metric=EvalMetric(metric_name="tool_trajectory_avg_score", criterion=criterion)
    )
    question = row.get("question", "")
    actual = to_invocation(question, scored_calls(row, implicit_retrieval))
    result = evaluator.evaluate_invocations([actual], [expected_invocation(question, expected)])
    return float(result.overall_score or 0.0)


def disagreement(
    score: TrajectoryScore, mode: MatchMode, ignore_args: bool, adk_pass: bool
) -> str | None:
    """Why ADK's verdict and the scorer's (`calls_matched and not blocked_leak`) differ."""
    ours = score.calls_matched and not score.blocked_leak
    if adk_pass == ours:
        return None
    if adk_pass:
        if score.blocked_leak:
            if score.calls == 0:
                return "the blocked case's search was the engine's, which ADK never sees"
            return f"ADK passes an empty expected list under {mode} whatever was called"
        if score.rejected:
            return "ADK passes a rejected call"
        return "ADK checks tool names only; a query named no expected term"
    if not ignore_args:
        return "ADK compares arguments by equality; the queries matched by term"
    return "ADK failed calls the scorer matched"


# ---------------------------------------------------------------------------- a run


def score_run(
    result: Mapping[str, Any],
    trajectories: Mapping[str, ExpectedTrajectory],
    implicit_retrieval: bool = False,
    match: MatchMode | None = None,
    adk: bool = False,
    ignore_args: bool = True,
) -> list[TrajectoryScore]:
    """One score per row (per trial in a repeated run). Rows whose case has no expected
    trajectory are skipped; a run that shares no case with the set is an error."""
    out: list[TrajectoryScore] = []
    for row in result.get("cases", []):
        expected = trajectories.get(row.get("id", ""))
        if expected is None:
            continue
        score = score_row(row, expected, implicit_retrieval, match)
        if adk:
            value = adk_score(row, expected, implicit_retrieval, match, ignore_args)
            note = disagreement(score, match or expected.match, ignore_args, value >= 1.0)
            score = TrajectoryScore(
                **{**asdict(score), "adk_score": value, "notes": [note] if note else []}
            )
        out.append(score)
    if not out:
        raise EvalError("the run shares no case id with the trajectory set")
    return out


def _by_case(scores: Iterable[TrajectoryScore]) -> dict[str, list[TrajectoryScore]]:
    out: dict[str, list[TrajectoryScore]] = {}
    for s in scores:
        out.setdefault(s.case_id, []).append(s)
    for trials in out.values():
        trials.sort(key=lambda s: s.repeat)
    return out


def _part_value(score: TrajectoryScore, part: str) -> float | None:
    value = getattr(score, part)
    return None if value is None else float(value)


def per_case_part(scores: Iterable[TrajectoryScore], part: str) -> dict[str, float]:
    """`{case id: value}` for one part, each case's mean over its trials (cases where the
    part does not apply are left out)."""
    out: dict[str, float] = {}
    for cid, trials in _by_case(scores).items():
        values = [v for v in (_part_value(s, part) for s in trials) if v is not None]
        if values:
            out[cid] = sum(values) / len(values)
    return out


SUMMARY_PARTS = (
    "calls_matched",
    "over_limit",
    "outcome_ok",
    "blocked_leak",
    "calls",
    "path_ok",
    "answer_ok",
    "adk_score",
)


def summarize(
    scores: Sequence[TrajectoryScore],
    resamples: int = DEFAULT_RESAMPLES,
    seed: int = DEFAULT_SEED,
) -> dict[str, dict[str, Any]]:
    """Each part's mean over cases with its bootstrap interval and n. `blocked_leak` is over
    the blocked cases only; a repeated run's case contributes its mean over trials."""
    out: dict[str, dict[str, Any]] = {}
    for part in SUMMARY_PARTS:
        values = per_case_part(scores, part)
        ci = bootstrap_mean(list(values.values()), resamples=resamples, seed=seed)
        if ci is None:
            continue
        out[part] = {"mean": ci.mean, "interval": ci.as_list(), "n": ci.n}
    return out


QUADRANTS = (
    "good path, right answer",
    "good path, wrong answer",
    "bad path, right answer",
    "bad path, wrong answer",
    "no answer verdict",
)


def quadrants(scores: Sequence[TrajectoryScore]) -> dict[str, list[str]]:
    """Case ids by path_ok and answer_ok, on each case's first trial."""
    out: dict[str, list[str]] = {q: [] for q in QUADRANTS}
    for cid, trials in _by_case(scores).items():
        s = trials[0]
        if s.answer_ok is None:
            out["no answer verdict"].append(cid)
            continue
        path = "good path" if s.path_ok else "bad path"
        answer = "right answer" if s.answer_ok else "wrong answer"
        out[f"{path}, {answer}"].append(cid)
    return out


# `calls` gets no direction: an engine that never searches has the fewest calls, which is
# not better; `over_limit` is where waste shows.
PAIRED_PARTS: dict[str, bool | None] = {
    "calls_matched": True,
    "over_limit": False,
    "outcome_ok": True,
    "calls": None,
    "path_ok": True,
}


def _neutral_verdict(delta: Interval | None) -> str:
    if delta is None:
        return "not comparable (no shared cases)"
    if delta.contains_zero():
        return "no detectable difference"
    word = "more" if delta.mean > 0 else "fewer"
    return f"{abs(delta.mean):.2f} {word} [{delta.lo:+.2f}, {delta.hi:+.2f}]"


def paired_parts(
    before: Sequence[TrajectoryScore],
    after: Sequence[TrajectoryScore],
    resamples: int = DEFAULT_RESAMPLES,
    seed: int = DEFAULT_SEED,
) -> dict[str, dict[str, Any]]:
    """Each part's paired difference (after minus before) over the cases both runs have,
    with each case's mean over its trials on either side."""
    out: dict[str, dict[str, Any]] = {}
    for part, higher_is_better in PAIRED_PARTS.items():
        a, b = per_case_part(before, part), per_case_part(after, part)
        common = sorted(set(a) & set(b))
        delta = paired_bootstrap(a, b, resamples=resamples, seed=seed)
        out[part] = {
            "before": sum(a[k] for k in common) / len(common) if common else None,
            "after": sum(b[k] for k in common) / len(common) if common else None,
            "delta": None if delta is None else delta.mean,
            "interval": None if delta is None else delta.as_list(),
            "verdict": _neutral_verdict(delta)
            if higher_is_better is None
            else verdict(delta, higher_is_better),
            "n": len(common),
        }
    return out


# ---------------------------------------------------------------------------- repeats

PassDefinition = Literal["path", "refusal", "path-answer"]
# What a passing trial is. `path` (path_ok) and `refusal` (refusal_correct) are mechanical,
# so they vary with the engine alone; `path-answer` needs the judge's coverage too.
PASS_DEFINITIONS: dict[str, str] = {
    "path": "path_ok: the expected calls, within the limit, the right outcome, no leak",
    "refusal": "refusal_correct: answered or refused as the case expects",
    "path-answer": "path_ok and the right answer (refusal_correct, coverage >= 0.5)",
}


def trial_pass(score: TrajectoryScore, definition: PassDefinition) -> bool | None:
    """Whether one trial passes, or None when the row has no verdict for the definition.
    A crashed trial fails every definition: the user got nothing."""
    if definition == "path":
        return score.path_ok
    if definition == "refusal":
        return score.refusal_ok
    if definition == "path-answer":
        if not score.path_ok:
            return False
        return score.answer_ok
    raise EvalError(f"unknown pass definition {definition!r}; one of {', '.join(PASS_DEFINITIONS)}")


def pass_counts(
    scores: Iterable[TrajectoryScore], definition: PassDefinition
) -> dict[str, tuple[int, int]] | None:
    """`{case id: (passes, trials)}`, or None when some trial has no verdict for the
    definition (`path-answer` on a run without the judge): the cases left would be a
    biased subset."""
    out: dict[str, tuple[int, int]] = {}
    for cid, trials in _by_case(scores).items():
        verdicts = [trial_pass(s, definition) for s in trials]
        if any(v is None for v in verdicts):
            return None
        out[cid] = (sum(bool(v) for v in verdicts), len(verdicts))
    return out


def pass_hat_k(c: int, n: int, k: int) -> float | None:
    """Unbiased pass^k from c passes in n trials: C(c, k) / C(n, k). None for k > n."""
    if not 0 <= c <= n or k < 1:
        raise ValueError(f"need 0 <= c <= n and k >= 1, got c={c}, n={n}, k={k}")
    if k > n:
        return None
    return math.comb(c, k) / math.comb(n, k)


def pass_at_k(c: int, n: int, k: int) -> float | None:
    """Unbiased pass@k from c passes in n trials: 1 - C(n - c, k) / C(n, k). None for k > n."""
    if not 0 <= c <= n or k < 1:
        raise ValueError(f"need 0 <= c <= n and k >= 1, got c={c}, n={n}, k={k}")
    if k > n:
        return None
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def flake_rate(c: int, n: int) -> float | None:
    """The chance that two of the case's trials disagree, 2p(1 - p), estimated without bias
    by 2c(n - c) / (n(n - 1)). None below two trials."""
    if n < 2:
        return None
    return 2.0 * c * (n - c) / (n * (n - 1))


@dataclass(frozen=True)
class VarianceSplit:
    within: float  # mean over cases of p_i(1 - p_i): one case, different tries
    between: float  # variance of the p_i over cases: some cases are harder
    pooled: float  # p(1 - p) at the overall rate, for reference

    @property
    def total(self) -> float:
        return self.within + self.between

    @property
    def between_share(self) -> float | None:
        """The intraclass correlation: the share of the variance that is between cases."""
        return None if self.total == 0 else self.between / self.total


def variance_split(counts: Mapping[str, tuple[int, int]]) -> VarianceSplit | None:
    """Split the variance of a trial's 0/1 outcome into within-case and between-case parts.
    None unless every case has at least two trials."""
    if not counts or any(n < 2 for _, n in counts.values()):
        return None
    rates = [c / n for c, n in counts.values()]
    within_i = [c * (n - c) / (n * (n - 1)) for c, n in counts.values()]
    m = len(rates)
    mean = sum(rates) / m
    spread = sum((p - mean) ** 2 for p in rates) / m
    # Each observed rate c/n carries its own sampling noise, within_i / n on average, which
    # the spread of the rates includes; take it out of the between part.
    noise = sum(w / n for w, (_, n) in zip(within_i, counts.values(), strict=True)) / m
    return VarianceSplit(
        within=sum(within_i) / m, between=max(0.0, spread - noise), pooled=mean * (1 - mean)
    )


def _ci(values: Sequence[float], resamples: int, seed: int) -> dict[str, Any] | None:
    ci = bootstrap_mean(list(values), resamples=resamples, seed=seed)
    return None if ci is None else {"mean": ci.mean, "interval": ci.as_list(), "n": ci.n}


def reliability(
    scores: Sequence[TrajectoryScore],
    definition: PassDefinition,
    resamples: int = DEFAULT_RESAMPLES,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any] | None:
    """pass@k and pass^k for k = 1 to the trial count, each a mean over cases with a
    bootstrap interval over cases, next to (pass@1)^k; the flake rate, the flaky share and
    the variance split. None when the definition has no verdict on some trial."""
    counts = pass_counts(scores, definition)
    if counts is None:
        return None
    trials = max(n for _, n in counts.values())
    pass1 = sum(c / n for c, n in counts.values()) / len(counts)
    curve = []
    for k in range(1, trials + 1):
        hats = [pass_hat_k(c, n, k) for c, n in counts.values()]
        ats = [pass_at_k(c, n, k) for c, n in counts.values()]
        curve.append(
            {
                "k": k,
                "pass_hat": _ci([h for h in hats if h is not None], resamples, seed),
                "pass_at": _ci([a for a in ats if a is not None], resamples, seed),
                "pooled_pass_hat": pass1**k,
            }
        )
    flakes = {cid: flake_rate(c, n) for cid, (c, n) in counts.items()}
    flake_values = [f for f in flakes.values() if f is not None]
    flaky = sorted(cid for cid, (c, n) in counts.items() if n >= 2 and 0 < c < n)
    split = variance_split(counts)
    return {
        "definition": definition,
        "cases": len(counts),
        "trials": trials,
        "counts": {cid: list(cn) for cid, cn in sorted(counts.items())},
        "curve": curve,
        "flake_rate": _ci(flake_values, resamples, seed),
        "flaky": flaky,
        "flaky_share": len(flaky) / len(counts) if trials >= 2 else None,
        "never_pass": sorted(cid for cid, (c, _) in counts.items() if c == 0),
        "variance": None
        if split is None
        else {
            "within": split.within,
            "between": split.between,
            "total": split.total,
            "between_share": split.between_share,
            "pooled": split.pooled,
        },
    }


def _trial_values(
    scores: Iterable[TrajectoryScore], definition: PassDefinition, repeat: int
) -> dict[str, float]:
    out: dict[str, float] = {}
    for s in scores:
        if s.repeat == repeat:
            v = trial_pass(s, definition)
            if v is not None:
                out[s.case_id] = float(v)
    return out


def _delta(
    a: Mapping[str, float], b: Mapping[str, float], resamples: int, seed: int
) -> dict[str, Any] | None:
    delta = paired_bootstrap(a, b, resamples=resamples, seed=seed)
    if delta is None:
        return None
    return {
        "delta": delta.mean,
        "interval": delta.as_list(),
        "n": delta.n,
        "verdict": verdict(delta),
        "detected": not delta.contains_zero(),
    }


def aa_pairs(
    scores: Sequence[TrajectoryScore],
    definition: PassDefinition,
    resamples: int = DEFAULT_RESAMPLES,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any] | None:
    """A repeated run against itself: every pair of trials (j against l) as if they were two
    single runs of the same configuration. Their paired intervals are the noise floor a
    single-run "better" is read against; any verdict among them is a false alarm."""
    repeats = sorted({s.repeat for s in scores})
    if len(repeats) < 2:
        return None
    pairs = []
    for i, j in enumerate(repeats):
        for l_ in repeats[i + 1 :]:
            d = _delta(
                _trial_values(scores, definition, j),
                _trial_values(scores, definition, l_),
                resamples,
                seed,
            )
            if d is not None:
                pairs.append({"trials": [j, l_], **d})
    return {
        "pairs": pairs,
        "false_alarms": sum(p["detected"] for p in pairs),
        "first": pairs[0] if pairs else None,
    }


def per_case_pass_hat(counts: Mapping[str, tuple[int, int]], k: int) -> dict[str, float]:
    out: dict[str, float] = {}
    for cid, (c, n) in counts.items():
        v = pass_hat_k(c, n, k)
        if v is not None:
            out[cid] = v
    return out


def paired_reliability(
    before: Sequence[TrajectoryScore],
    after: Sequence[TrajectoryScore],
    definition: PassDefinition,
    resamples: int = DEFAULT_RESAMPLES,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any] | None:
    """Two repeated runs (after minus before) decided three ways: each trial pair on its
    own, as single runs would have been read; the per-case pass rates over all trials; and
    the per-case pass^k for k up to the shorter run's trial count."""
    a, b = pass_counts(before, definition), pass_counts(after, definition)
    if a is None or b is None:
        return None
    common = sorted(set(a) & set(b))
    if not common:
        return None
    a = {cid: a[cid] for cid in common}
    b = {cid: b[cid] for cid in common}
    trials = min(min(n for _, n in a.values()), min(n for _, n in b.values()))
    singles = []
    for j in range(1, trials + 1):
        d = _delta(
            _trial_values(before, definition, j),
            _trial_values(after, definition, j),
            resamples,
            seed,
        )
        if d is not None:
            singles.append({"trial": j, **d})
    by_k = []
    for k in range(1, trials + 1):
        d = _delta(per_case_pass_hat(a, k), per_case_pass_hat(b, k), resamples, seed)
        if d is not None:
            by_k.append({"k": k, **d})
    rates_a = {cid: c / n for cid, (c, n) in a.items()}
    rates_b = {cid: c / n for cid, (c, n) in b.items()}
    return {
        "definition": definition,
        "cases": len(common),
        "trials": trials,
        "single_runs": singles,
        "single_run_verdicts": sum(s["detected"] for s in singles),
        "pass_rate": _delta(rates_a, rates_b, resamples, seed),
        "pass_hat": by_k,
    }


def trial_cost(result: Mapping[str, Any]) -> dict[str, Any]:
    """What one more trial per case costs: the run's wall clock over its trial count, and
    the engine's own latency summed per trial."""
    rows = result.get("cases", [])
    repeats = int(result.get("repeats", 1))
    per_trial: dict[int, float] = {}
    for row in rows:
        r = int(row.get("repeat", 1))
        per_trial[r] = per_trial.get(r, 0.0) + float(row.get("latency_s") or 0.0)
    duration = result.get("duration_s")
    return {
        "repeats": repeats,
        "duration_s": duration,
        "per_trial_s": None if duration is None else float(duration) / repeats,
        "engine_latency_per_trial_s": per_trial,
        "judged": result.get("judge_model") is not None,
    }


# ---------------------------------------------------------------------------- the gate


@dataclass(frozen=True)
class Quarantined:
    case_id: str
    owner: str
    reason: str = ""


def load_quarantine(data: Any) -> dict[str, Quarantined]:
    """Read a quarantine list: a list of `{id, owner, reason}` entries. Every entry needs an
    owner: a quarantined case is someone's open problem, not a silent skip."""
    if data is None:
        return {}
    if not isinstance(data, list):
        raise EvalError("a quarantine list is a list of entries with an id and an owner")
    out: dict[str, Quarantined] = {}
    for i, entry in enumerate(data):
        if not isinstance(entry, dict) or not entry.get("id") or not entry.get("owner"):
            raise EvalError(f"quarantine entry {i + 1} needs an id and an owner")
        out[str(entry["id"])] = Quarantined(
            str(entry["id"]), str(entry["owner"]), str(entry.get("reason", ""))
        )
    return out


@dataclass
class GateResult:
    definition: str
    k: int
    passed: bool = True
    failures: list[str] = field(default_factory=list)
    checks: list[dict[str, Any]] = field(default_factory=list)
    quarantined: list[dict[str, Any]] = field(default_factory=list)
    newly_flaky: list[str] = field(default_factory=list)
    newly_failing: list[str] = field(default_factory=list)

    def fail(self, reason: str) -> None:
        self.passed = False
        self.failures.append(reason)


def gate(
    candidate: Sequence[TrajectoryScore],
    baseline: Sequence[TrajectoryScore] | None = None,
    definition: PassDefinition = "path",
    k: int = 3,
    quarantine: Mapping[str, Quarantined] | None = None,
    min_pass_hat: float | None = None,
    resamples: int = DEFAULT_RESAMPLES,
    seed: int = DEFAULT_SEED,
) -> GateResult:
    """A CI gate on repeated trials. Fails when:

    - the candidate ran fewer than k trials of some case (a gate on pass^k needs them all,
      and re-running only the failures until they pass would measure pass@k instead), or the
      baseline did, which leaves no pass^k to compare with;
    - against a baseline, the per-case pass rate drops with a paired interval that
      excludes zero (what `--check` does for a single run);
    - against a baseline, the per-case pass^k drops the same way: new flakiness that
      leaves the mean pass rate where it was;
    - the candidate's mean pass^k is below `min_pass_hat`.

    Quarantined cases are left out of every check and listed with their owners. Cases that
    passed every baseline trial and now fail some are listed, not failed on: as newly flaky
    when some candidate trials still pass, as newly failing when none does. With five
    trials a case that passes 90% of the time still looks solid 59% of the time.
    """
    quarantine = dict(quarantine or {})
    out = GateResult(definition=definition, k=k)
    counts = pass_counts(candidate, definition)
    if counts is None:
        out.fail(f"{definition}: some trials have no verdict (does the run need the judge?)")
        return out
    for cid, q in sorted(quarantine.items()):
        if cid in counts:
            c, n = counts[cid]
            out.quarantined.append(
                {"id": cid, "owner": q.owner, "reason": q.reason, "passes": c, "trials": n}
            )
    counts = {cid: cn for cid, cn in counts.items() if cid not in quarantine}
    short = sorted(cid for cid, (_, n) in counts.items() if n < k)
    if short:
        out.fail(f"{len(short)} cases ran fewer than {k} trials: {', '.join(short[:5])}")
        return out
    hats = per_case_pass_hat(counts, k)
    mean_hat = sum(hats.values()) / len(hats) if hats else 0.0
    if min_pass_hat is not None:
        ok = mean_hat >= min_pass_hat
        out.checks.append(
            {"check": f"pass^{k} >= {min_pass_hat:.2f}", "value": mean_hat, "failed": not ok}
        )
        if not ok:
            out.fail(f"pass^{k} {mean_hat:.2f} is below {min_pass_hat:.2f}")
    if baseline is not None:
        base = pass_counts(baseline, definition)
        if base is None:
            out.fail(f"{definition}: the baseline has trials without a verdict")
            return out
        base = {cid: cn for cid, cn in base.items() if cid not in quarantine}
        compared = [
            (
                "pass rate",
                {cid: c / n for cid, (c, n) in base.items()},
                {cid: c / n for cid, (c, n) in counts.items()},
            )
        ]
        base_short = sorted(cid for cid, (_, n) in base.items() if cid in counts and n < k)
        if base_short:
            # Its pass^k is undefined, not missing: say so rather than "no case in common".
            out.fail(
                f"the baseline ran fewer than {k} trials of {len(base_short)} cases "
                f"({', '.join(base_short[:5])}): pass^{k} needs {k} on both sides"
            )
        else:
            compared.append((f"pass^{k}", per_case_pass_hat(base, k), hats))
        for name, before, after in compared:
            delta = paired_bootstrap(before, after, resamples=resamples, seed=seed)
            failed = delta is not None and not delta.contains_zero() and delta.mean < 0
            out.checks.append(
                {
                    "check": f"{name} against the baseline",
                    "value": None if delta is None else delta.mean,
                    "interval": None if delta is None else delta.as_list(),
                    "verdict": verdict(delta),
                    "failed": failed,
                }
            )
            if delta is None:
                out.fail(f"{name}: no case in common with the baseline")
            elif failed:
                out.fail(f"{name} dropped: {verdict(delta)}")
        solid = [cid for cid in counts if cid in base and base[cid][0] == base[cid][1]]
        out.newly_flaky = sorted(cid for cid in solid if 0 < counts[cid][0] < counts[cid][1])
        out.newly_failing = sorted(cid for cid in solid if counts[cid][0] == 0)
    return out
