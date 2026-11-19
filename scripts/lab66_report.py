"""Lab 66 measurements the eval report does not print by itself.

    uv run python scripts/lab66_report.py calls RUN [RUN ...]
    uv run python scripts/lab66_report.py trajectories KEEP_RUN STRIP_RUN

`calls` reads each run's report rows and counts how often each kind of bad call or dropped
reply showed up: rejected tool calls by reason, the trace steps the raw engine writes for a
cut-off reply and a call written as text, the searches the engine ran on the model's behalf,
the answer retries and the failed runs. `trajectories` scores two runs of the trajectory set
against the expected calls (`load_trajectories()`, `run_tool_calls()`), pairs them by case and
prints trajectory accuracy and `peak_input_tokens` with paired bootstrap intervals.

A RUN is a directory under the runs dir (`slop eval list` names them) or its report.json.
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

from slop_academy.config import get_settings
from slop_academy.evals.stats import bootstrap_mean, paired_bootstrap
from slop_academy.evals.trajectories import (
    ExpectedTrajectory,
    load_trajectories,
    run_tool_calls,
)
from slop_academy.schemas import ToolCall


def report(name: str) -> dict:
    path = Path(name)
    if not path.exists():
        path = get_settings().runs_dir / name
    if path.is_dir():
        path = path / "report.json"
    return json.loads(path.read_text(encoding="utf-8"))


def reason_kind(reason: str) -> str:
    """A rejected call's reason with the parts that vary (names, numbers) taken out."""
    reason = re.sub(r"'[^']*'", "'…'", reason)
    return re.sub(r"\d+", "N", reason.split(":")[0] if "rejected:" in reason else reason)


def calls(names: list[str]) -> None:
    for name in names:
        rep = report(name)
        rows = rep["cases"]
        kinds: Counter[str] = Counter()
        for row in rows:
            for t in row.get("tool_log") or []:
                if t["status"] == "rejected":
                    kinds[f"rejected: {reason_kind(t['reason'])}"] += 1
                if t.get("by") == "engine":
                    kinds["search by the engine"] += 1
            for step in row.get("trace") or []:
                if step in ("reply_cut_off", "tool_call_as_text", "fallback_search"):
                    kinds[f"step: {step}"] += 1
            if row.get("retries"):
                kinds["rows with an answer retry"] += 1
            if row.get("status") == "error":
                kinds[f"error: {(row.get('error') or '')[:60]}"] += 1
        print(f"{rep['engine']} {name} ({len(rows)} rows)")
        for kind, n in sorted(kinds.items(), key=lambda kv: (-kv[1], kv[0])):
            print(f"  {n:4d}  {kind}")


def matches(expected: ExpectedTrajectory, made: list[ToolCall]) -> bool:
    """Whether the calls a run made match the expected ones under the case's match mode."""

    def hit(want, got: ToolCall) -> bool:
        query = str(got.args.get("query", "")).lower()
        return got.tool == want.tool and (
            not want.query_any or any(term.lower() in query for term in want.query_any)
        )

    if expected.match == "exact":
        return len(made) == len(expected.calls) and all(
            hit(w, g) for w, g in zip(expected.calls, made, strict=True)
        )
    if expected.match == "in_order":
        it = iter(made)
        return all(any(hit(w, g) for g in it) for w in expected.calls)
    left = list(made)
    for want in expected.calls:
        found = next((g for g in left if hit(want, g)), None)
        if found is None:
            return False
        left.remove(found)
    return True


def trajectory_scores(rep: dict, cases: dict) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for row in rep["cases"]:
        case = cases.get(row["id"])
        if case is None:
            continue
        expected = case.trajectory
        made = [c for c in run_tool_calls(row) if c.status == "ok"]
        outcome = {"answered": "answered", "refused": "refused", "blocked": "blocked"}.get(
            row.get("status"), "error"
        )
        path_ok = matches(expected, made)
        within = expected.max_tool_calls is None or len(made) <= expected.max_tool_calls
        out[row["id"]] = {
            "trajectory_ok": float(path_ok and within and outcome == expected.outcome),
            "path_ok": float(path_ok),
            "within_limit": float(within),
            "outcome_ok": float(outcome == expected.outcome),
            "model_searches": float(len(made)),
            "peak_input_tokens": float(row.get("peak_input_tokens") or 0),
            "llm_calls": float(row.get("llm_calls") or 0),
            "thinking_chars": float(row.get("thinking_chars") or 0),
        }
    return out


def trajectories(keep_name: str, strip_name: str) -> None:
    cases = {c.id: c for c in load_trajectories().cases}
    keep = trajectory_scores(report(keep_name), cases)
    strip = trajectory_scores(report(strip_name), cases)
    print(f"keep {keep_name} ({len(keep)} cases), strip {strip_name} ({len(strip)} cases)")
    for metric in next(iter(keep.values())):
        a = {k: v[metric] for k, v in keep.items()}
        b = {k: v[metric] for k, v in strip.items()}
        diff = paired_bootstrap(a, b)
        print(
            f"  {metric:18s} keep {bootstrap_mean(list(a.values()))}  "
            f"strip {bootstrap_mean(list(b.values()))}  strip-keep {diff}"
        )
    changed = sorted(
        k for k in keep if k in strip and keep[k]["trajectory_ok"] != strip[k]["trajectory_ok"]
    )
    print(f"  cases whose trajectory verdict changed: {', '.join(changed) or 'none'}")


def main(argv: list[str]) -> int:
    if len(argv) >= 2 and argv[0] == "calls":
        calls(argv[1:])
        return 0
    if len(argv) == 3 and argv[0] == "trajectories":
        trajectories(argv[1], argv[2])
        return 0
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
