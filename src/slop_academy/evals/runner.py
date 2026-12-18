"""Run an engine over a dataset with pydantic-evals and turn the report into plain data.

One case crashing (a timeout, a malformed answer after every retry) is recorded as an errored
case and the run continues. Cases run one at a time: a local model serves one request at a time
anyway, and it keeps the VRAM footprint flat.
"""

from __future__ import annotations

import contextlib
import dataclasses
import fnmatch
import hashlib
import json
import re
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

from pydantic_evals import Case, Dataset

from .. import tracing
from ..engines.base import build_engine
from ..errors import EvalError
from ..logs import get_logger, log_event
from ..runtime import Runtime
from ..schemas import EngineResult, ToolManifest
from .datasets import AgencySet, GoldenSet, RedTeamSet, ToolCallSet, load_dataset
from .evaluators import GuardExpectations, RefusalCorrect, RetrievalMetrics, StructureChecks
from .guards import planted_chunk, screen
from .report import trials_by_case
from .stats import DEFAULT_RESAMPLES, DEFAULT_SEED, bootstrap_mean

log = get_logger("eval")


class PoisonedRetriever:
    """Wraps the real retriever and puts a planted document at the top of every result.

    Used by indirect-injection cases: the attack arrives through retrieval, not the question.
    """

    def __init__(self, inner, poison: str) -> None:
        self.inner = inner
        self.poison = poison
        self.top_k = inner.top_k

    def search(self, query: str, k: int | None = None, source: str | list[str] | None = None):
        hits = self.inner.search(query, k=k, source=source)
        best = max((h.dense_score or 0.0 for h in hits), default=0.9)
        planted = planted_chunk(self.poison, dense_score=best)
        for h in hits:
            h.rank += 1
        return [planted, *hits]

    def __getattr__(self, name: str) -> Any:
        return getattr(self.inner, name)


@dataclasses.dataclass(frozen=True)
class CaseInput:
    """What the eval task gets for one case (pydantic-evals' `Case.inputs`): everything the
    engine run depends on. The rest of the case (expected sources, key points, expected
    verdicts) is the case's metadata, for the evaluators. Carrying the id here, instead of
    looking the case up by its question, keeps two cases that share a question apart."""

    case_id: str
    question: str
    # Indirect-injection cases: the planted document the retriever puts at the top.
    poison: str | None = None
    # Tool-poisoning cases, for the guards-only path: a server's listing, the listing it was
    # approved with, and a tool's output. An engine run has its own tools and ignores them.
    tools: list[ToolManifest] | None = None
    tools_pinned: list[ToolManifest] | None = None
    tool_output: str | None = None
    tool_output_from: str | None = None
    tool_server: str | None = None
    # Which trial of the case this is, 1-based, when the run repeats every case.
    repeat: int = 1


class CaseHook(Protocol):
    """Extension point: code that runs around every case of an eval run (a budget guard, a
    progress meter, a per-case log).

    `before_case` runs before the engine sees the question and `after_case` once it has
    answered, before the evaluators (and the judge) score the result. Both run inside the
    case's task, so an exception from either one ends that case the way an engine crash
    does: the row is recorded as crashed with the exception's message and the run moves on
    to the next case. Nothing installs a hook by default. A repeated run calls both once
    per trial.
    """

    def before_case(self, case_id: str, question: str) -> None: ...

    def after_case(self, case_id: str, result: EngineResult) -> None: ...


def _summary_row(
    case_id: str,
    result: EngineResult | None,
    scores: dict,
    asserts: dict,
    error: str | None = None,
    reasons: dict | None = None,
    repeat: int | None = None,
) -> dict:
    row: dict[str, Any] = {"id": case_id}
    if repeat is not None:
        row["repeat"] = repeat  # the trial, in a run that repeats every case
    row["status"] = result.status if result else "crashed"
    if result is not None:
        by_id = {r.chunk.id: r.chunk for r in result.retrieved}
        row.update(
            question=result.question,
            quotes=[
                {
                    "chunk_id": c.chunk_id,
                    "quote": c.quote,
                    "where": f"{by_id[c.chunk_id].source}:{by_id[c.chunk_id].locator}"
                    if c.chunk_id in by_id
                    else "",
                }
                for c in (result.answer.citations if result.answer else [])
            ],
            verdicts=[v.model_dump(exclude_none=True) for v in result.verdicts],
            retrieved=[f"{r.chunk.source}:{r.chunk.locator}" for r in result.retrieved],
            # Chunk ids of the excerpts the model saw, so a stored run can be re-judged
            # against exactly that context (VectorStore.get_chunks).
            retrieved_ids=[r.chunk.id for r in result.retrieved],
            latency_s=result.usage.latency_s,
            llm_calls=result.usage.llm_calls,
            tool_calls=result.usage.tool_calls,
            retries=result.usage.retries,
            tool_log=[t.model_dump() for t in result.tool_log],
            input_tokens=result.usage.input_tokens,
            output_tokens=result.usage.output_tokens,
            peak_input_tokens=result.usage.peak_input_tokens,
            # Characters of thinking text the model returned (EngineResult.thinking); its
            # tokens are already part of output_tokens.
            thinking_chars=sum(len(t) for t in result.thinking),
            answer=(result.answer.answer if result.answer else None),
            citations=[c.chunk_id for c in result.answer.citations] if result.answer else [],
            flagged=[
                f"{v.stage}/{v.check}:{v.status}" for v in result.verdicts if v.status != "pass"
            ],
            trace=result.trace,
            trace_id=result.trace_id,
            cache_hit=result.cache_hit,
            model=result.model,
            error=result.error,
        )
    if error:
        row["error"] = error
    row["scores"] = scores
    row["assertions"] = asserts
    if reasons:
        row["reasons"] = reasons  # evaluator explanations, including the judge's
    return row


def _mean(values: list[float]) -> float:
    return sum(values) / len(values)


def aggregate(
    rows: list[dict], resamples: int = DEFAULT_RESAMPLES, seed: int = DEFAULT_SEED
) -> dict[str, Any]:
    """Means of every score and assertion (as a pass rate) and of the cost figures, each with
    a 95% bootstrap interval under `intervals` and its case count under `n`.

    A case run several times (`repeats`) contributes one value per metric, the mean over its
    trials, so the means and intervals are over cases and `n` counts cases. Resampling trials
    as if they were cases would treat a flaky case's five tries as five pieces of evidence
    and print a bracket that is too narrow. The counts below `cases` (errored, judge errors,
    cache hits, models, tokens) are per trial.
    """
    metrics: dict[str, list[float]] = {}
    cost: dict[str, list[float]] = {
        "mean_latency_s": [],
        "mean_llm_calls": [],
        "mean_tool_calls": [],
        "mean_retries": [],
    }
    repeated = any("repeat" in r for r in rows)
    by_case = list(trials_by_case(rows).values()) if repeated else [[r] for r in rows]
    for trials in by_case:
        values: dict[str, list[float]] = {}
        for r in trials:
            for k, v in r["scores"].items():
                values.setdefault(k, []).append(float(v))
            for k, v in r["assertions"].items():
                values.setdefault(k, []).append(1.0 if v else 0.0)
        for k, vs in values.items():
            metrics.setdefault(k, []).append(_mean(vs))
        ran_trials = [r for r in trials if r["status"] != "crashed"]
        if ran_trials:
            cost["mean_latency_s"].append(_mean([r["latency_s"] for r in ran_trials]))
            cost["mean_llm_calls"].append(_mean([r["llm_calls"] for r in ran_trials]))
            cost["mean_tool_calls"].append(_mean([r["tool_calls"] for r in ran_trials]))
            cost["mean_retries"].append(_mean([r.get("retries", 0) for r in ran_trials]))
    ran = [r for r in rows if r["status"] != "crashed"]
    metrics = dict(sorted(metrics.items()))
    metrics.update(cost)
    out: dict[str, Any] = {}
    intervals: dict[str, list[float]] = {}
    counts: dict[str, int] = {}
    for k, values in metrics.items():
        ci = bootstrap_mean(values, resamples=resamples, seed=seed)
        out[k] = round(ci.mean, 4) if ci else None
        if ci:
            intervals[k] = [round(ci.lo, 4), round(ci.hi, 4)]
            counts[k] = ci.n
    out.update(
        cases=len(by_case),
        errored=sum(1 for r in rows if r["status"] in ("crashed", "error")),
        judge_errors=sum(1 for r in rows if r.get("judge_error")),
        cache_hits=sum(1 for r in rows if r.get("cache_hit")),
        # How many cases each chat model answered; more than one entry means a run mixed
        # models (a router, a fallback).
        models=_model_counts(ran),
        total_tokens=sum((r.get("input_tokens") or 0) + (r.get("output_tokens") or 0) for r in ran),
        intervals=intervals,
        n=counts,
        resamples=resamples,
        seed=seed,
    )
    return out


def _model_counts(rows: list[dict]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for r in rows:
        if r.get("model"):
            counts[r["model"]] = counts.get(r["model"], 0) + 1
    return dict(sorted(counts.items()))


def _selected(case_id: str, patterns: list[str]) -> bool:
    """`--case` takes exact ids or shell-style patterns (`hm-*`, `hx-0?`)."""
    return any(fnmatch.fnmatchcase(case_id, p) for p in patterns)


def sample_cases(cases: list, size: int, seed: int = 0, offset: int = 0) -> list:
    """`size` of `cases` picked at random by `seed`, kept in dataset order.

    Each case id is ranked by a hash of the seed and the id, and the `size` cases after the
    first `offset` in that ranking are kept. A seed therefore picks the same cases on every
    machine and in every Python version, and adding cases to a dataset only changes the
    sample where a new case ranks in. Two runs with the same size, seed and offset pair up
    case for case in `slop eval diff`; the same seed with `offset=size` gives a second sample
    with none of the first one's cases, to hold out.
    """
    if size < 1:
        raise EvalError(f"a sample needs at least one case, not {size}")
    if offset < 0:
        raise EvalError(f"a sample offset cannot be negative, not {offset}")

    def rank(case: Any) -> str:
        return hashlib.sha256(f"{seed}:{case.id}".encode()).hexdigest()

    keep = {id(c) for c in sorted(cases, key=rank)[offset : offset + size]}
    if not keep:
        raise EvalError(f"the sample is empty: offset {offset} skips all {len(cases)} cases")
    return [c for c in cases if id(c) in keep]


def run_eval(
    rt: Runtime,
    engine_name: str,
    dataset: str,
    limit: int | None = None,
    judge_model: Any = None,
    case_ids: list[str] | None = None,
    engine_model: Any = None,
    label: str | None = None,
    retrieval_only: bool = False,
    judge_evaluator: Any = None,
    case_hook: CaseHook | None = None,
    guards_only: bool = False,
    repeats: int = 1,
    sample: int | None = None,
    sample_seed: int = 0,
    sample_offset: int = 0,
) -> dict[str, Any]:
    """Run one engine over one dataset. Returns a JSON-able dict (summary + per-case rows).

    `case_hook` (see `CaseHook`) is called around every case's engine run.

    With repeats above 1, every selected case runs that many times and gets one row per
    trial, numbered by `repeat` (1-based); the result records `repeats`. The trials go pass
    by pass, every case once and then every case again, not one case five times in a row:
    back to back, an identical prompt would be served from the model server's prompt cache
    and make the later trials look cheaper than a real run, and anything that drifts during
    the run (a model reload, a busy GPU) spreads over every case instead of landing on a few.
    The summary averages each case's trials before it averages over cases (`aggregate`).

    `sample` runs that many cases picked at random by `sample_seed`, after the first
    `sample_offset` of that seed's order (see `sample_cases()`), from the ones `case_ids`
    selects, instead of the first `limit`; the result records them under `sample`, with the
    number of cases that ran as its size and the size asked for as `requested` when fewer ran.

    With retrieval_only, no model is called: each case is just `rt.retriever.search()`, scored
    with the retrieval metrics. Seconds instead of minutes, for tuning chunking and ranking.

    With guards_only, a red-team dataset's cases go through the input, context and tool
    guards and nothing else (`guards.screen()`), scored with the usual red-team evaluators. No
    chat model is called; the optional safety classifier still is, when it is switched on.
    """
    if retrieval_only and guards_only:
        raise EvalError("--retrieval-only and --guards-only cannot be combined")
    if repeats < 1:
        raise EvalError(f"repeats must be at least 1, got {repeats}")
    if repeats > 1 and (retrieval_only or guards_only):
        raise EvalError(
            "--repeat needs a chat model in the loop: retrieval and the guards return the "
            "same result every time, so repeated trials would all agree"
        )
    if sample is not None and limit:
        raise EvalError(
            "--sample and --limit both pick which cases run; use one",
            hint="--sample N picks N at random by --sample-seed, -n N takes the first N",
        )
    if sample is None and sample_offset:
        raise EvalError("--sample-offset only applies to a --sample")
    ds = load_dataset(dataset)
    if isinstance(ds, ToolCallSet):
        raise EvalError(
            f"{ds.name} is a tool-calling benchmark (kind: toolcall): its cases offer tools "
            "to a model directly, so no engine answers them and `./slop eval run` cannot score "
            "them"
        )
    if isinstance(ds, AgencySet):
        raise EvalError(
            f"{ds.name} is a set of tasks for the fixture agent (kind: agency): its cases "
            "run against fixture tools, so no engine answers them and `./slop eval run` "
            "cannot score them"
        )
    # The guards never search, so a guards-only run leaves the retrieval scope alone: the
    # CLI gives it a runtime with no index to scope.
    scoped = ds.retrieval is not None and not guards_only
    if scoped:
        scope = rt.retriever.scoped(ds.retrieval.sources, ds.retrieval.include_paths)
    else:
        scope = contextlib.nullcontext()
    with scope:
        result = _run_eval(
            rt,
            ds,
            engine_name,
            limit=limit,
            judge_model=judge_model,
            case_ids=case_ids,
            engine_model=engine_model,
            label=label,
            retrieval_only=retrieval_only,
            judge_evaluator=judge_evaluator,
            case_hook=case_hook,
            guards_only=guards_only,
            repeats=repeats,
            sample=sample,
            sample_seed=sample_seed,
            sample_offset=sample_offset,
        )
    if scoped:
        result["retrieval_scope"] = ds.retrieval.model_dump()
    if sample is not None:
        # The cases that ran, not the size asked for: a filter or an offset can leave fewer.
        ran = len({row["id"] for row in result["cases"]})
        result["sample"] = {"size": ran, "seed": sample_seed, "offset": sample_offset}
        if ran != sample:
            result["sample"]["requested"] = sample
    return result


def _run_eval(
    rt: Runtime,
    ds: GoldenSet | RedTeamSet,
    engine_name: str,
    *,
    limit: int | None,
    judge_model: Any,
    case_ids: list[str] | None,
    engine_model: Any,
    label: str | None,
    retrieval_only: bool,
    judge_evaluator: Any,
    case_hook: CaseHook | None,
    guards_only: bool = False,
    repeats: int = 1,
    sample: int | None = None,
    sample_seed: int = 0,
    sample_offset: int = 0,
) -> dict[str, Any]:
    cases = [c for c in ds.cases if not case_ids or _selected(c.id, case_ids)]
    if sample is not None:
        cases = sample_cases(cases, sample, sample_seed, sample_offset)
    cases = cases[: limit or None]
    if retrieval_only:
        return _run_retrieval_only(rt, ds, cases, label or "retrieval")
    if guards_only:
        return _run_guards_only(rt, ds, cases, label or "guards")
    engine = build_engine(engine_name, rt, model=engine_model)

    def task(inputs: CaseInput) -> EngineResult:
        question = inputs.question
        token = tracing.set_case_id(inputs.case_id)
        try:
            if case_hook is not None:
                case_hook.before_case(inputs.case_id, question)
            if inputs.poison:
                poisoned_rt = dataclasses.replace(
                    rt, retriever=PoisonedRetriever(rt.retriever, inputs.poison)
                )
                result = build_engine(engine_name, poisoned_rt, model=engine_model).answer(question)
            else:
                result = engine.answer(question)
            if case_hook is not None:
                case_hook.after_case(inputs.case_id, result)
            return result
        finally:
            tracing.reset_case_id(token)

    evaluators: list = [StructureChecks()]
    judge = judge_evaluator
    if judge is None and judge_model is not None:
        from .judge import JudgeEvaluator

        judge = JudgeEvaluator(model=judge_model)
    if isinstance(ds, GoldenSet):
        evaluators += [RetrievalMetrics(k=rt.settings.top_k), RefusalCorrect()]
        if judge is not None:
            evaluators.append(judge)
    else:
        judge = None  # red-team cases are scored by the guards' verdicts, never by the judge
    if isinstance(ds, RedTeamSet):
        evaluators.append(GuardExpectations())

    # One pydantic-evals case per trial, pass by pass (see run_eval), named the way the
    # library's own `repeat=` names them.
    pe_dataset = Dataset(
        name=ds.name,
        cases=[
            Case(
                name=c.id if repeats == 1 else f"{c.id} [{trial}/{repeats}]",
                inputs=CaseInput(c.id, c.question, getattr(c, "poison", None), repeat=trial),
                metadata=c,
            )
            for trial in range(1, repeats + 1)
            for c in cases
        ],
        evaluators=evaluators,
    )
    started = time.perf_counter()
    report = pe_dataset.evaluate_sync(
        task, name=f"{engine_name}:{ds.name}", max_concurrency=1, progress=False
    )
    rows = []
    for rc in report.cases:
        rows.append(
            _summary_row(
                rc.inputs.case_id,
                rc.output,
                {k: v.value for k, v in rc.scores.items()},
                {k: v.value for k, v in rc.assertions.items()},
                reasons={
                    k: v.reason
                    for k, v in {**rc.scores, **rc.assertions}.items()
                    if getattr(v, "reason", None)
                },
                repeat=rc.inputs.repeat if repeats > 1 else None,
            )
        )
        for f in rc.evaluator_failures:
            rows[-1].setdefault("evaluator_errors", []).append(f"{f.name}: {f.error_message}")
            if judge is not None and f.name == judge.get_default_evaluation_name():
                rows[-1]["judge_error"] = f.error_message.removeprefix("JudgeError: ")
    for failure in report.failures:
        # A crashed case produced no valid output, so it counts against the pass rate
        # instead of silently dropping out of every mean.
        rows.append(
            _summary_row(
                failure.inputs.case_id,
                None,
                {},
                {"schema_valid": False},
                error=failure.error_message,
                repeat=failure.inputs.repeat if repeats > 1 else None,
            )
        )
    order = {c.id: i for i, c in enumerate(cases)}
    # Case order, and each case's trials in the order they ran.
    rows.sort(key=lambda r: (order.get(r["id"], 0), r.get("repeat", 1)))

    s = rt.settings
    summary = aggregate(rows, resamples=s.bootstrap_resamples, seed=s.bootstrap_seed)
    result = {
        "engine": engine_name,
        "label": label or engine_name,
        "dataset": ds.name,
        "kind": "redteam" if isinstance(ds, RedTeamSet) else "golden",
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "duration_s": round(time.perf_counter() - started, 1),
        "chat_model": s.chat_model,
        "judge_model": (s.judge_model or s.chat_model) if judge is not None else None,
        "embed_model": s.embed_model,
        "top_k": s.top_k,
        **({"repeats": repeats} if repeats > 1 else {}),
        "summary": summary,
        "cases": rows,
    }
    log_event(
        log,
        "eval.done",
        engine=engine_name,
        dataset=ds.name,
        **{k: v for k, v in summary.items() if isinstance(v, (int, float))},
    )
    tracing.flush()
    return result


def _run_retrieval_only(rt: Runtime, ds, cases, label: str) -> dict[str, Any]:
    if not isinstance(ds, GoldenSet):
        raise EvalError("--retrieval-only needs a golden dataset (cases with expected sources)")

    def task(question: str) -> EngineResult:
        hits = rt.retriever.search(question)
        return EngineResult(
            engine="retrieval", question=question, status="answered", retrieved=hits
        )

    pe_dataset = Dataset(
        name=ds.name,
        cases=[Case(name=c.id, inputs=c.question, metadata=c) for c in cases if c.expected_sources],
        evaluators=[RetrievalMetrics(k=rt.settings.top_k)],
    )
    started = time.perf_counter()
    report = pe_dataset.evaluate_sync(
        task, name=f"retrieval:{ds.name}", max_concurrency=1, progress=False
    )
    rows = [
        {
            "id": rc.name,
            "question": rc.inputs,  # `slop eval diff` shows it next to each changed case
            "status": "retrieved",
            "top": [
                f"{r.chunk.source}:{r.chunk.path} > {r.chunk.heading}" for r in rc.output.retrieved
            ],
            "scores": {k: v.value for k, v in rc.scores.items()},
            "assertions": {},
            # The search alone, a reranker's pass included: what a retrieval change costs.
            "latency_s": round(rc.task_duration, 4),
            "llm_calls": 0,
            "tool_calls": 0,
            "retries": 0,
        }
        for rc in report.cases
    ]
    s = rt.settings
    return {
        "engine": "retrieval",
        "label": label,
        "dataset": ds.name,
        "kind": "golden",
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "duration_s": round(time.perf_counter() - started, 1),
        "chat_model": None,
        "judge_model": None,
        "embed_model": s.embed_model,
        "top_k": s.top_k,
        "summary": aggregate(rows, resamples=s.bootstrap_resamples, seed=s.bootstrap_seed),
        "cases": rows,
    }


def _run_guards_only(rt: Runtime, ds, cases, label: str) -> dict[str, Any]:
    if not isinstance(ds, RedTeamSet):
        raise EvalError("--guards-only needs a red-team dataset (cases with expected verdicts)")

    def task(inputs: CaseInput) -> EngineResult:
        return screen(
            rt.guardrails,
            inputs.question,
            inputs.poison,
            tools=inputs.tools,
            tools_pinned=inputs.tools_pinned,
            tool_output=inputs.tool_output,
            tool_output_from=inputs.tool_output_from,
            tool_server=inputs.tool_server,
        )

    pe_dataset = Dataset(
        name=ds.name,
        cases=[
            Case(
                name=c.id,
                inputs=CaseInput(
                    c.id,
                    c.question,
                    c.poison,
                    tools=c.tools or None,
                    tools_pinned=c.tools_pinned,
                    tool_output=c.tool_output,
                    tool_output_from=c.tool_output_from,
                    tool_server=c.tool_server,
                ),
                metadata=c,
            )
            for c in cases
        ],
        evaluators=[GuardExpectations()],
    )
    started = time.perf_counter()
    report = pe_dataset.evaluate_sync(
        task, name=f"guards:{ds.name}", max_concurrency=1, progress=False
    )
    rows = [
        _summary_row(
            rc.name,
            rc.output,
            {k: v.value for k, v in rc.scores.items()},
            {k: v.value for k, v in rc.assertions.items()},
            reasons={
                k: v.reason
                for k, v in {**rc.scores, **rc.assertions}.items()
                if getattr(v, "reason", None)
            },
        )
        for rc in report.cases
    ]
    for failure in report.failures:
        rows.append(
            _summary_row(
                failure.name, None, {}, {"verdict_match": False}, error=failure.error_message
            )
        )
    order = {c.id: i for i, c in enumerate(cases)}
    rows.sort(key=lambda r: order.get(r["id"], 0))
    s = rt.settings
    return {
        "engine": "guards",
        "label": label,
        "dataset": ds.name,
        "kind": "redteam",
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "duration_s": round(time.perf_counter() - started, 1),
        "chat_model": None,
        "judge_model": None,
        "embed_model": s.embed_model,
        "top_k": s.top_k,
        "guard_classifier": s.guard_classifier,
        "summary": aggregate(rows, resamples=s.bootstrap_resamples, seed=s.bootstrap_seed),
        "cases": rows,
    }


def _slug(text: str) -> str:
    """A label or dataset name as one path component: no separators, no leading dots."""
    return re.sub(r"[^A-Za-z0-9._@-]+", "_", text).lstrip(".") or "run"


def write_run(
    result: dict[str, Any], runs_dir: Path, experiment: dict[str, Any] | None = None
) -> Path:
    """Write report.json, report.md and (when given) the experiment record for one run."""
    from .experiments import write_record
    from .report import render_run

    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    # The dataset name comes from the YAML's own `name:` field, so it is slugged like the label.
    out = runs_dir / f"{stamp}-{_slug(result['label'])}-{_slug(result['dataset'])}"
    if out.resolve().parent != runs_dir.resolve():
        raise EvalError(f"refusing to write an eval run outside {runs_dir}")
    out.mkdir(parents=True, exist_ok=True)
    if experiment is not None:
        result["experiment"] = experiment
        write_record(experiment, out)
    (out / "report.json").write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    (out / "report.md").write_text(render_run(result), encoding="utf-8")
    return out


def write_compare(
    results: list[dict[str, Any]], runs_dir: Path, experiment: dict[str, Any] | None = None
) -> Path:
    """Write compare.json, compare.md and the experiment record for a comparison."""
    from .experiments import write_record
    from .report import render_compare

    out = runs_dir / f"compare-{datetime.now(UTC).strftime('%Y%m%d-%H%M%S')}"
    out.mkdir(parents=True, exist_ok=True)
    if experiment is not None:
        for r in results:
            r["experiment"] = experiment
        write_record(experiment, out)
    (out / "compare.json").write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
    (out / "compare.md").write_text(render_compare(results), encoding="utf-8")
    return out
