"""Operations shared by the CLI and the web app. Both are thin layers over these."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .config import Settings
from .errors import EvalError
from .schemas import EngineResult


def answer_question(
    settings: Settings, engine: str, question: str, top_k: int | None = None
) -> EngineResult:
    """Open the runtime, answer one question with one engine, close the runtime."""
    from .engines.base import build_engine
    from .runtime import build_runtime

    if top_k:
        settings = settings.model_copy(update={"top_k": top_k})
    with build_runtime(settings) as rt:
        rt.store.require()
        return build_engine(engine, rt).answer(question)


def stream_answer(
    settings: Settings,
    engine: str,
    question: str,
    on_token: Callable[[str], None],
    top_k: int | None = None,
) -> EngineResult:
    """`answer_question`, with the answer's text handed to `on_token` as the engine writes it.

    Only engines that override `Engine.stream()` produce tokens; for the others `on_token` is
    never called and the result arrives whole. Either way the result is the same validated
    `EngineResult` that `answer_question` returns.
    """
    from .engines.base import build_engine
    from .runtime import build_runtime

    if top_k:
        settings = settings.model_copy(update={"top_k": top_k})
    with build_runtime(settings) as rt:
        rt.store.require()
        for event, payload in build_engine(engine, rt).stream(question):
            if event == "token":
                on_token(payload)
            elif event == "result":
                return payload
    raise RuntimeError(f"engine {engine!r} streamed no result")


def compare_question(
    settings: Settings,
    question: str,
    engines: list[str],
    on_result: Callable[[EngineResult], None] | None = None,
    should_stop: Callable[[], bool] | None = None,
) -> list[EngineResult]:
    """One question through several engines, one after another.

    Sequential on purpose: every engine uses the same chat model, and running them in parallel
    would only queue requests on the model server (or load a second copy of the model).
    """
    from .engines.base import build_engine
    from .runtime import build_runtime

    results = []
    with build_runtime(settings) as rt:
        rt.store.require()
        for name in engines:
            if should_stop and should_stop():
                break
            result = build_engine(name, rt).answer(question)
            results.append(result)
            if on_result:
                on_result(result)
    return results


# --- progress ---------------------------------------------------------------------------------


def progress_overview(settings: Settings) -> dict[str, Any]:
    """Per-topic stats (None for topics never asked), each topic's difficulty level, per-style
    stats, the three weakest topics, and a per-session trend."""
    from .screener import progress
    from .screener.styles import STYLE_NAMES
    from .screener.topics import TOPICS

    stats = progress.topic_stats(settings.progress_db)
    by_style = progress.style_stats(settings.progress_db)
    names = [t.name for t in TOPICS]
    # The same weighting the screener's topic picker uses, so "picked more often" holds.
    weak = sorted(names, key=lambda n: -progress.topic_weight(stats.get(n)))[:3]
    trend = [
        {"session_id": sid, "started": started, "mean_score": round(mean, 2), "answers": count}
        for sid, started, mean, count in progress.session_trend(settings.progress_db)
    ]
    return {
        "topics": {n: (stats[n].__dict__ if n in stats else None) for n in names},
        "levels": {n: (stats[n].level if n in stats else progress.DEFAULT_LEVEL) for n in names},
        "styles": {
            n: (
                {k: v for k, v in by_style[n].__dict__.items() if k != "level"}
                if n in by_style
                else None
            )
            for n in STYLE_NAMES
        },
        "weak_spots": weak,
        "trend": trend,
    }


# --- eval reports -----------------------------------------------------------------------------


# The metrics a run listing leads with, per dataset kind.
HEADLINE = {
    "golden": ["coverage", "faithfulness", "citations_valid", "hit@5"],
    "redteam": ["verdict_match", "checks_fired", "no_forbidden_output"],
}


@dataclass(frozen=True)
class RunInfo:
    name: str  # directory name under runs_dir
    kind: str  # "run" (one engine, one dataset) or "compare"
    created: str
    labels: list[str]
    datasets: list[str]
    cases: int
    experiment: str | None = None
    note: str = ""
    models: list[str] = field(default_factory=list)
    commit: str | None = None
    dirty: bool | None = None
    # `{"<label>/<dataset>": {metric: mean}}`, the headline metrics of each result
    headline: dict[str, dict[str, float | None]] = field(default_factory=dict)


def _read_results(path: Path) -> tuple[str, list[dict[str, Any]]]:
    if (path / "compare.json").exists():
        return "compare", json.loads((path / "compare.json").read_text(encoding="utf-8"))
    if (path / "report.json").exists():
        return "run", [json.loads((path / "report.json").read_text(encoding="utf-8"))]
    raise EvalError(f"no eval report in {path.name}")


def _headline(result: dict[str, Any]) -> dict[str, float | None]:
    from .evals.report import _at_k

    k = result.get("top_k") or 5
    keys = HEADLINE.get(result.get("kind", "golden"), [])
    return {_at_k(key, k): result["summary"].get(_at_k(key, k)) for key in keys}


def run_info(path: Path, kind: str, results: list[dict[str, Any]]) -> RunInfo:
    from .evals.experiments import read_record

    created = results[0].get("created") or datetime.fromtimestamp(
        path.stat().st_mtime, UTC
    ).isoformat(timespec="seconds")
    record = read_record(path) or results[0].get("experiment") or {}
    git = record.get("git") or {}
    return RunInfo(
        name=path.name,
        kind=kind,
        created=created,
        labels=list(dict.fromkeys(r["label"] for r in results)),
        datasets=list(dict.fromkeys(r["dataset"] for r in results)),
        cases=sum(r["summary"]["cases"] for r in results),
        experiment=record.get("name"),
        note=record.get("note") or "",
        models=list(dict.fromkeys(r["chat_model"] for r in results if r.get("chat_model"))),
        commit=git.get("commit"),
        dirty=git.get("dirty"),
        headline={f"{r['label']}/{r['dataset']}": _headline(r) for r in results},
    )


def list_eval_runs(settings: Settings) -> list[RunInfo]:
    """Every eval run and comparison under the data dir, newest first."""
    runs_dir = settings.runs_dir
    if not runs_dir.is_dir():
        return []
    out = []
    for path in runs_dir.iterdir():
        if not path.is_dir():
            continue
        try:
            kind, results = _read_results(path)
        except (EvalError, OSError, ValueError):
            continue
        if not results:
            continue
        out.append(run_info(path, kind, results))
    return sorted(out, key=lambda r: r.created, reverse=True)


def _run_dir(settings: Settings, name: str) -> Path:
    path = (settings.runs_dir / name).resolve()
    if path.parent != settings.runs_dir.resolve() or not path.is_dir():
        raise EvalError(f"no eval run named {name!r}", hint="see `slop eval list`")
    return path


def load_eval_run(settings: Settings, name: str) -> tuple[str, list[dict[str, Any]]]:
    """(kind, results) for one run directory. The name must be a direct child of runs_dir."""
    return _read_results(_run_dir(settings, name))


def load_eval_record(settings: Settings, name: str) -> dict[str, Any] | None:
    """The experiment record of a run, or the one embedded in its report, or None."""
    from .evals.experiments import read_record, relative_dataset_names

    path = _run_dir(settings, name)
    record = read_record(path)
    if record is None:
        _kind, results = _read_results(path)
        record = results[0].get("experiment") if results else None
    return relative_dataset_names(record) if isinstance(record, dict) else None


def diff_eval_runs(settings: Settings, name_a: str, name_b: str) -> dict[str, Any]:
    """Paired diffs between two run directories, one per (label, dataset) pair they share.

    Single runs are paired with each other whatever their labels (that is the point of an
    experiment: same cases, different engine or settings). Comparisons are paired result by
    result on matching label and dataset. Datasets must match.
    """
    from .evals.experiments import settings_differences
    from .evals.report import diff_results

    kind_a, results_a = load_eval_run(settings, name_a)
    kind_b, results_b = load_eval_run(settings, name_b)
    record_a, record_b = load_eval_record(settings, name_a), load_eval_record(settings, name_b)
    pairs: list[tuple[dict, dict]] = []
    if kind_a == "run" and kind_b == "run":
        if results_a[0]["dataset"] != results_b[0]["dataset"]:
            raise EvalError(
                f"{name_a} is on {results_a[0]['dataset']} and {name_b} on "
                f"{results_b[0]['dataset']}; diff two runs over the same dataset"
            )
        pairs = [(results_a[0], results_b[0])]
    else:
        by_key = {(r["label"], r["dataset"]): r for r in results_b}
        pairs = [
            (r, by_key[(r["label"], r["dataset"])])
            for r in results_a
            if (r["label"], r["dataset"]) in by_key
        ]
        if not pairs:
            raise EvalError(f"{name_a} and {name_b} share no engine and dataset to pair up")
    diffs = [
        diff_results(a, b, resamples=settings.bootstrap_resamples, seed=settings.bootstrap_seed)
        for a, b in pairs
    ]
    versions_a = {d["name"]: d.get("sha") for d in (record_a or {}).get("datasets", [])}
    versions_b = {d["name"]: d.get("sha") for d in (record_b or {}).get("datasets", [])}
    dataset_changed = [n for n in versions_a if n in versions_b and versions_a[n] != versions_b[n]]
    return {
        "a": name_a,
        "b": name_b,
        "diffs": diffs,
        "settings_changed": settings_differences(record_a, record_b),
        "dataset_changed": dataset_changed,
    }


def baseline_diff(
    result: dict[str, Any], baseline: dict[str, Any], settings: Settings | None = None
) -> list[dict[str, Any]]:
    """Metric by metric against the committed baseline for the same engine, dataset and case
    count, with the paired interval on each change. Empty when there is no matching entry."""
    from .evals.report import compare_to_baseline

    if settings is None:
        return compare_to_baseline(result, baseline)
    return compare_to_baseline(
        result, baseline, resamples=settings.bootstrap_resamples, seed=settings.bootstrap_seed
    )


def experiment_history(
    settings: Settings,
    prefix: str | None = None,
    dataset: str | None = None,
    engine: str | None = None,
    baseline: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Named runs over time, grouped by dataset and engine (see `evals/history.py`), plus the
    `labNN-` prefixes found among all experiment names for the filter."""
    from .evals.experiments import read_record
    from .evals.history import build_history, lab_prefixes
    from .evals.report import load_baseline

    runs = []
    runs_dir = settings.runs_dir
    for path in sorted(runs_dir.iterdir()) if runs_dir.is_dir() else []:
        if not path.is_dir():
            continue
        try:
            kind, results = _read_results(path)
        except (EvalError, OSError, ValueError):
            continue
        if results:
            runs.append((path.name, kind, results, read_record(path)))
    names = [
        (rec or (res[0].get("experiment") or {})).get("name") or "" for _n, _k, res, rec in runs
    ]
    groups = build_history(
        runs,
        load_baseline() if baseline is None else baseline,
        prefix=prefix,
        dataset=dataset,
        engine=engine,
    )
    return {
        "prefix": prefix or "",
        "prefixes": lab_prefixes(names),
        "named_runs": len({p.run for g in groups for p in g.points}),
        "groups": groups,
    }
