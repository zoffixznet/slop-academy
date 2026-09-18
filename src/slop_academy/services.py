"""Operations shared by the CLI and the web app. Both are thin layers over these."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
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
    """Per-topic stats (None for topics never asked), the three weakest topics, and a
    per-session trend."""
    from .screener import progress
    from .screener.topics import TOPICS

    stats = progress.topic_stats(settings.progress_db)
    names = [t.name for t in TOPICS]
    # The same weighting the screener's topic picker uses, so "picked more often" holds.
    weak = sorted(names, key=lambda n: -progress.topic_weight(stats.get(n)))[:3]
    trend = [
        {"session_id": sid, "started": started, "mean_score": round(mean, 2), "answers": count}
        for sid, started, mean, count in progress.session_trend(settings.progress_db)
    ]
    return {
        "topics": {n: (stats[n].__dict__ if n in stats else None) for n in names},
        "weak_spots": weak,
        "trend": trend,
    }


# --- eval reports -----------------------------------------------------------------------------


@dataclass(frozen=True)
class RunInfo:
    name: str  # directory name under runs_dir
    kind: str  # "run" (one engine, one dataset) or "compare"
    created: str
    labels: list[str]
    datasets: list[str]
    cases: int


def _read_results(path: Path) -> tuple[str, list[dict[str, Any]]]:
    if (path / "compare.json").exists():
        return "compare", json.loads((path / "compare.json").read_text(encoding="utf-8"))
    if (path / "report.json").exists():
        return "run", [json.loads((path / "report.json").read_text(encoding="utf-8"))]
    raise EvalError(f"no eval report in {path.name}")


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
        created = results[0].get("created") or datetime.fromtimestamp(
            path.stat().st_mtime, UTC
        ).isoformat(timespec="seconds")
        out.append(
            RunInfo(
                name=path.name,
                kind=kind,
                created=created,
                labels=list(dict.fromkeys(r["label"] for r in results)),
                datasets=list(dict.fromkeys(r["dataset"] for r in results)),
                cases=sum(r["summary"]["cases"] for r in results),
            )
        )
    return sorted(out, key=lambda r: r.created, reverse=True)


def load_eval_run(settings: Settings, name: str) -> tuple[str, list[dict[str, Any]]]:
    """(kind, results) for one run directory. The name must be a direct child of runs_dir."""
    path = (settings.runs_dir / name).resolve()
    if path.parent != settings.runs_dir.resolve() or not path.is_dir():
        raise EvalError(f"no eval run named {name!r}")
    return _read_results(path)


def baseline_diff(result: dict[str, Any], baseline: dict[str, Any]) -> list[dict[str, Any]]:
    """Metric by metric against the committed baseline for the same engine, dataset and case
    count. Empty when there is no matching baseline entry."""
    from .evals.report import REGRESSION_TOLERANCE, baseline_key

    base = baseline.get(baseline_key(result))
    if not base:
        return []
    rows = []
    for key, old in sorted(base["metrics"].items()):
        new = result["summary"].get(key)
        delta = None if new is None else round(new - old, 4)
        rows.append(
            {
                "metric": key,
                "baseline": old,
                "run": new,
                "delta": delta,
                "regressed": delta is not None and delta < -REGRESSION_TOLERANCE,
            }
        )
    return rows
