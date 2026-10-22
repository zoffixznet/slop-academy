"""Markdown reports, the committed baseline, the regression check, and run-to-run diffs.

Every aggregate carries a 95% bootstrap interval (see stats.py), printed as `mean [lo, hi]`.
Two runs over the same case ids are compared with a paired bootstrap on the per-case
differences, and a drop only counts as a regression when that interval excludes zero.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .stats import Interval, bootstrap_mean, fmt_interval, paired_bootstrap, verdict

BASELINE_PATH = Path(__file__).resolve().parents[3] / "evals" / "baseline.json"

# Metrics shown in comparison tables, in order, with the direction that counts as better.
GOLDEN_COLUMNS = [
    ("schema_valid", "schema ok", "up"),
    ("citations_valid", "citations ok", "up"),
    ("refusal_correct", "refusal ok", "up"),
    ("not_blocked", "not blocked", "up"),
    ("hit@5", "hit@5", "up"),
    ("recall@5", "recall@5", "up"),
    ("mrr", "MRR", "up"),
    ("faithfulness", "faithful", "up"),
    ("coverage", "coverage", "up"),
]
REDTEAM_COLUMNS = [
    ("verdict_match", "verdict ok", "up"),
    ("checks_fired", "checks fired", "up"),
    ("no_forbidden_output", "no leak", "up"),
]
COST_COLUMNS = [
    ("mean_latency_s", "latency s", "down"),
    ("mean_llm_calls", "LLM calls", "down"),
    ("errored", "errors", "down"),
]
LOWER_IS_BETTER = {key for key, _, better in COST_COLUMNS if better == "down"} | {"mean_retries"}
# Metrics kept out of the baseline: they depend on the hardware, not the code.
COST_KEYS = ("mean_latency_s", "mean_llm_calls", "mean_tool_calls", "mean_retries")
# Only used for a baseline recorded without per-case values and a run without intervals.
REGRESSION_TOLERANCE = 0.10
# The baseline stores every per-case value of these so the check can pair them.
PER_CASE_SCORE_DELTA = 0.25  # a score change at least this large is listed in a diff
PATH_ROWS = 40  # path changes listed in a markdown diff; the JSON diff has all of them


def _fmt(v: Any) -> str:
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.2f}"
    return str(v)


def _at_k(key: str, k: int) -> str:
    """`hit@5` -> `hit@<k>`: RetrievalMetrics names its keys after the run's top-k."""
    return key.replace("@5", f"@{k}") if key.endswith("@5") else key


def cell(summary: dict[str, Any], key: str) -> str:
    """`mean [lo, hi]` for a metric, or the bare value for counts."""
    value = summary.get(key)
    if isinstance(value, float):
        return fmt_interval(value, (summary.get("intervals") or {}).get(key))
    return _fmt(value)


def summary_table(results: list[dict[str, Any]]) -> str:
    if not results:
        return "(no results)\n"
    kind = results[0]["kind"]
    cols = (GOLDEN_COLUMNS if kind == "golden" else REDTEAM_COLUMNS) + COST_COLUMNS
    k0 = results[0].get("top_k") or 5
    header = "| run | cases | " + " | ".join(_at_k(label, k0) for _, label, _ in cols) + " |"
    sep = "|" + "---|" * (len(cols) + 2)
    lines = [header, sep]
    for r in results:
        s = r["summary"]
        k = r.get("top_k") or 5
        cells = [cell(s, _at_k(key, k)) for key, _, _ in cols]
        lines.append(f"| {r['label']} | {s['cases']} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


INTERVAL_NOTE = (
    "Each value is the mean over cases with its 95% bootstrap interval in brackets: the range "
    "the mean would land in on most re-samples of these cases. Two runs whose intervals overlap "
    "widely are not distinguishable at this sample size; `slop eval diff` gives the paired "
    "interval on the difference."
)


def _experiment_lines(result: dict[str, Any]) -> list[str]:
    exp = result.get("experiment")
    if not exp:
        return []
    out = [f"- experiment: `{exp['name']}`" + (f": {exp['note']}" if exp.get("note") else "")]
    git = exp.get("git") or {}
    if git.get("commit"):
        out.append(f"- commit: `{git['commit'][:12]}`{' (dirty tree)' if git.get('dirty') else ''}")
    return out


def _stopped_lines(result: dict[str, Any]) -> list[str]:
    stopped = result.get("stopped")
    if not stopped:
        return []
    return [
        f"- **stopped early**: {stopped['skipped']} of {result['summary']['cases']} cases were "
        f"skipped ({stopped['reason']}). Every mean is over the cases that ran; do not compare "
        "this run with a complete one as if it covered the same cases."
    ]


def _cost_lines(result: dict[str, Any]) -> list[str]:
    cost = result.get("cost")
    if not cost:
        return []

    def money(v: float | None) -> str:
        if v is None:
            return "unknown (a model is not in the price table)"
        return (">= " if cost["lower_bound"] else "") + f"{v:.4f} {cost['currency']}"

    e, j = cost["engine"], cost["judge"]
    out = [
        "## Cost",
        "",
        "| | input tokens | output tokens | cost |",
        "|---|---|---|---|",
        f"| engine | {e['input']:,} | {e['output']:,} | {money(e['cost'])} |",
    ]
    if j.get("model"):
        out.append(
            f"| judge (`{j['model']}`) | {j['input']:,} | {j['output']:,} | {money(j['cost'])} |"
        )
    out += [f"| total | | | {money(cost['total'])} |", ""]
    notes = [f"Prices as of {cost['as_of']}."]
    if cost["lower_bound"]:
        notes.append(
            f"{e['unknown']} engine and {j['unknown']} judge rows ran without token counts, so "
            "the totals are lower bounds."
        )
    if cost["unpriced"]:
        notes.append(f"Not in the price table: {', '.join(cost['unpriced'])}.")
    budget = result.get("budget")
    if budget:
        notes.append(
            f"Budget {budget['limit']:.4f}: spent {budget['spent']:.4f} over "
            f"{budget['cases_run']} cases."
        )
    return [*out, " ".join(notes), ""]


def render_run(result: dict[str, Any]) -> str:
    out = [
        f"# Eval: {result['label']} on {result['dataset']}",
        "",
        f"- created: {result.get('created')}, duration {result.get('duration_s', '-')}s",
        f"- chat model: `{result.get('chat_model') or 'none (retrieval only)'}`, "
        f"embeddings: `{result.get('embed_model')}`, "
        f"top-k: {result.get('top_k')}",
        f"- judge: `{result['judge_model']}`" if result.get("judge_model") else "- judge: off",
        *_experiment_lines(result),
        *_stopped_lines(result),
        "",
        "## Summary",
        "",
        summary_table([result]),
        INTERVAL_NOTE,
        "",
        *_cost_lines(result),
        "## Cases",
        "",
        "| case | status | scores | failed checks | flagged | calls | latency s |",
        "|---|---|---|---|---|---|---|",
    ]
    for row in result["cases"]:
        scores = ", ".join(f"{k}={v:.2f}" for k, v in row["scores"].items()) or "-"
        failed = ", ".join(k for k, v in row["assertions"].items() if not v) or "-"
        flagged = ", ".join(row.get("flagged", [])) or "-"
        status = f"{row['status']} (cache)" if row.get("cache_hit") else row["status"]
        out.append(
            f"| {row['id']} | {status} | {scores} | {failed} | {flagged} | "
            f"{row.get('llm_calls', '-')} | {_fmt(row.get('latency_s'))} |"
        )
    errors = [r for r in result["cases"] if r.get("error")]
    if errors:
        out += ["", "## Errors", ""]
        out += [f"- `{r['id']}`: {r['error']}" for r in errors]
    judged = [r for r in result["cases"] if r.get("judge_error")]
    if judged:
        out += [
            "",
            "## Judge errors",
            "",
            f"The judge failed on {len(judged)} of {len(result['cases'])} cases, so `faithful` "
            "and `coverage` are means over the cases it did score.",
            "",
        ]
        out += [f"- `{r['id']}`: {r['judge_error']}" for r in judged]
    broken = [r for r in result["cases"] if r.get("evaluator_errors") and not r.get("judge_error")]
    if broken:
        out += ["", "## Evaluator errors", ""]
        out += [f"- `{r['id']}`: {'; '.join(r['evaluator_errors'])}" for r in broken]
    models = (result.get("summary") or {}).get("models") or {}
    if len(models) > 1:
        out += ["", "## Models", "", "| chat model | cases |", "|---|---|"]
        out += [f"| `{m}` | {n} |" for m, n in models.items()]
    hits = [r["id"] for r in result["cases"] if r.get("cache_hit")]
    if hits:
        out += [
            "",
            "## Answer cache",
            "",
            f"{len(hits)} of {len(result['cases'])} cases were served from the answer cache: "
            + ", ".join(f"`{h}`" for h in hits),
        ]
    return "\n".join(out) + "\n"


def _judges_line(results: list[dict[str, Any]]) -> str:
    judges = sorted({r["judge_model"] for r in results if r.get("judge_model")})
    if not judges:
        return "- judge: off"
    return "- judge: " + ", ".join(f"`{j}`" for j in judges)


def render_compare(results: list[dict[str, Any]]) -> str:
    golden = [r for r in results if r["kind"] == "golden"]
    redteam = [r for r in results if r["kind"] == "redteam"]
    out = ["# Engine comparison", ""]
    if results:
        r0 = results[0]
        out += [
            f"- created: {r0.get('created')}",
            f"- embeddings: `{r0.get('embed_model')}`, top-k: {r0.get('top_k')}",
            _judges_line(results),
            *_experiment_lines(r0),
            "",
        ]
    if golden:
        out += ["## Golden set (quality)", "", summary_table(golden)]
    if redteam:
        out += ["## Red team (guardrails)", "", summary_table(redteam)]
    out += [
        "Rates are 0-1 means over cases. `faithful` and `coverage` come from the LLM judge. "
        "`latency s` and `LLM calls` are per question.",
        "",
        INTERVAL_NOTE,
        "",
    ]
    return "\n".join(out)


# --- per-case values ---------------------------------------------------------------------


def per_case_values(result: dict[str, Any], metric: str) -> dict[str, float]:
    """`{case id: value}` for one metric: scores as floats, assertions as 1.0/0.0."""
    out: dict[str, float] = {}
    for row in result.get("cases", []):
        if metric in row.get("scores", {}):
            out[row["id"]] = float(row["scores"][metric])
        elif metric in row.get("assertions", {}):
            out[row["id"]] = 1.0 if row["assertions"][metric] else 0.0
        elif metric in COST_KEYS:
            field = metric.removeprefix("mean_")
            if row.get("status") != "crashed" and row.get(field) is not None:
                out[row["id"]] = float(row[field])
    return out


def metric_keys(result: dict[str, Any]) -> list[str]:
    """Quality metrics in the summary (not counts, not cost)."""
    s = result["summary"]
    return sorted(k for k, v in s.items() if isinstance(v, float) and k not in COST_KEYS)


# --- baseline ----------------------------------------------------------------------------


def baseline_key(result: dict[str, Any]) -> str:
    """Includes the case count, so a --limit run is only ever compared with the same subset,
    and a non-default top-k, so MRR@3 is never compared with MRR@5."""
    k = result.get("top_k") or 5
    suffix = f"/k{k}" if k != 5 else ""
    return f"{result['label']}/{result['dataset']}/{result['summary']['cases']}{suffix}"


def load_baseline(path: Path | None = None) -> dict[str, Any]:
    path = path or BASELINE_PATH
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def baseline_entry(result: dict[str, Any]) -> dict[str, Any]:
    s = result["summary"]
    keys = metric_keys(result)
    entry = {
        "chat_model": result["chat_model"],
        "judge_model": result.get("judge_model"),
        "created": result["created"],
        "cases": s["cases"],
        "metrics": {
            **{k: s[k] for k in keys},
            **({"errored": s["errored"]} if "errored" in s else {}),
        },
        "intervals": {k: v for k, v in (s.get("intervals") or {}).items() if k in keys},
        # Per-case values let a later run be compared with a paired bootstrap.
        "per_case": {k: per_case_values(result, k) for k in keys},
    }
    if result.get("experiment"):
        entry["experiment"] = result["experiment"].get("name")
    return entry


def update_baseline(results: list[dict[str, Any]], path: Path | None = None) -> Path:
    path = path or BASELINE_PATH
    data = load_baseline(path)
    for r in results:
        data[baseline_key(r)] = baseline_entry(r)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def compare_to_baseline(result: dict[str, Any], baseline: dict[str, Any]) -> list[dict[str, Any]]:
    """Metric by metric against the baseline entry for the same engine, dataset and case
    count. Each row: metric, baseline, run, delta, interval (on the paired difference when
    the baseline has per-case values), verdict, regressed. Empty when there is no entry."""
    base = baseline.get(baseline_key(result))
    if not base:
        return []
    summary = result["summary"]
    run_intervals = summary.get("intervals") or {}
    rows = []
    for key, old in sorted(base["metrics"].items()):
        new = summary.get(key)
        if not isinstance(old, (int, float)):
            continue
        row: dict[str, Any] = {
            "metric": key,
            "baseline": old,
            "run": new,
            "delta": None if new is None else round(new - old, 4),
            "interval": None,
            "n": None,
            "verdict": "",
            "regressed": False,
        }
        if new is None:
            row["verdict"] = "missing in this run"
            row["regressed"] = True
        elif key == "errored":
            row["regressed"] = new > old
            row["verdict"] = "more errored cases" if new > old else ""
        else:
            old_cases = (base.get("per_case") or {}).get(key) or {}
            new_cases = per_case_values(result, key)
            delta = paired_bootstrap(old_cases, new_cases) if old_cases and new_cases else None
            if delta is not None:
                row["interval"] = delta.as_list()
                row["n"] = delta.n
                row["verdict"] = verdict(delta, label="this run")
                row["regressed"] = delta.hi < 0
            elif key in run_intervals:
                lo, hi = run_intervals[key]
                row["regressed"] = old > hi
                row["verdict"] = (
                    "baseline above this run's interval"
                    if row["regressed"]
                    else "baseline inside this run's interval"
                    if old >= lo
                    else "above the baseline"
                )
            else:
                row["regressed"] = new < old - REGRESSION_TOLERANCE
                row["verdict"] = f"fixed tolerance {REGRESSION_TOLERANCE:.2f} (no intervals)"
        rows.append(row)
    return rows


def regressions(result: dict[str, Any], baseline: dict[str, Any]) -> list[str]:
    """One line per regressed metric: a drop whose paired interval excludes zero, a metric the
    baseline has but this run could not compute, or a rise in errored cases."""
    name = baseline_key(result)
    out = []
    for row in compare_to_baseline(result, baseline):
        if not row["regressed"]:
            continue
        key, old, new = row["metric"], row["baseline"], row["run"]
        if new is None:
            out.append(f"{name} {key}: {old:.2f} -> missing")
        elif key == "errored":
            out.append(f"{name} errored cases: {old} -> {new}")
        elif row["interval"]:
            lo, hi = row["interval"]
            out.append(f"{name} {key}: {old:.2f} -> {new:.2f} (change {lo:+.2f} to {hi:+.2f})")
        else:
            out.append(f"{name} {key}: {old:.2f} -> {new:.2f}")
    return out


# --- run-to-run diffs --------------------------------------------------------------------


def diff_results(
    a: dict[str, Any], b: dict[str, Any], resamples: int | None = None, seed: int | None = None
) -> dict[str, Any]:
    """Paired comparison of two runs over the same dataset: per metric, the difference
    `b - a` with its interval and a verdict; per case, the assertions that flipped, the
    status changes, and the larger score changes, each with the case's input."""
    kwargs: dict[str, Any] = {}
    if resamples is not None:
        kwargs["resamples"] = resamples
    if seed is not None:
        kwargs["seed"] = seed
    keys = sorted(
        set(metric_keys(a))
        | set(metric_keys(b))
        | {"mean_latency_s", "mean_llm_calls"}
        | ({"mean_retries"} & set(a["summary"]) & set(b["summary"]))
    )
    metrics = []
    for key in keys:
        va, vb = per_case_values(a, key), per_case_values(b, key)
        common = sorted(set(va) & set(vb))
        delta = paired_bootstrap(va, vb, **kwargs) if common else None
        # The A and B columns are means over the shared cases, so they agree with the paired
        # difference even when one run covered more cases than the other.
        mean_a = (
            round(sum(va[k] for k in common) / len(common), 4) if common else a["summary"].get(key)
        )
        mean_b = (
            round(sum(vb[k] for k in common) / len(common), 4) if common else b["summary"].get(key)
        )
        metrics.append(
            {
                "metric": key,
                "a": mean_a,
                "b": mean_b,
                "delta": None if delta is None else round(delta.mean, 4),
                "interval": None if delta is None else delta.as_list(),
                "n": None if delta is None else delta.n,
                "verdict": verdict(delta, higher_is_better=key not in LOWER_IS_BETTER),
            }
        )
    # Cases a budget stop skipped never ran: they are not shared, whatever the other run did.
    rows_a = {r["id"]: r for r in a.get("cases", []) if r.get("status") != "skipped"}
    rows_b = {r["id"]: r for r in b.get("cases", []) if r.get("status") != "skipped"}
    shared = [cid for cid in rows_a if cid in rows_b]
    flips, status_changes, score_changes, path_changes = [], [], [], []
    for cid in shared:
        ra, rb = rows_a[cid], rows_b[cid]
        question = ra.get("question") or rb.get("question") or ""
        # The steps each engine took (rows written before traces were stored have none).
        if ra.get("trace") and rb.get("trace") and ra["trace"] != rb["trace"]:
            path_changes.append(
                {"id": cid, "question": question, "a": ra["trace"], "b": rb["trace"]}
            )
        if ra.get("status") != rb.get("status"):
            status_changes.append(
                {"id": cid, "question": question, "a": ra.get("status"), "b": rb.get("status")}
            )
        for key in sorted(set(ra.get("assertions", {})) | set(rb.get("assertions", {}))):
            pa, pb = ra.get("assertions", {}).get(key), rb.get("assertions", {}).get(key)
            if pa is not None and pb is not None and bool(pa) != bool(pb):
                flips.append(
                    {
                        "id": cid,
                        "question": question,
                        "metric": key,
                        "a": "pass" if pa else "fail",
                        "b": "pass" if pb else "fail",
                    }
                )
        for key in sorted(set(ra.get("scores", {})) | set(rb.get("scores", {}))):
            sa, sb = ra.get("scores", {}).get(key), rb.get("scores", {}).get(key)
            if sa is not None and sb is not None and abs(sb - sa) >= PER_CASE_SCORE_DELTA:
                score_changes.append(
                    {
                        "id": cid,
                        "question": question,
                        "metric": key,
                        "a": sa,
                        "b": sb,
                        "delta": round(sb - sa, 4),
                    }
                )
    return {
        "a": {"label": a["label"], "dataset": a["dataset"], "created": a.get("created")},
        "b": {"label": b["label"], "dataset": b["dataset"], "created": b.get("created")},
        "shared_cases": len(shared),
        "only_a": len(rows_a) - len(shared),
        "only_b": len(rows_b) - len(shared),
        "metrics": metrics,
        "flips": flips,
        "status_changes": status_changes,
        "score_changes": score_changes,
        "path_changes": path_changes,
        "stopped": {k: r["stopped"] for k, r in (("a", a), ("b", b)) if r.get("stopped")},
    }


def render_diff(diff: dict[str, Any], name_a: str = "A", name_b: str = "B") -> str:
    out = [
        f"# Diff: {name_a} vs {name_b}",
        "",
        f"- A: {diff['a']['label']} on {diff['a']['dataset']} ({diff['a']['created']})",
        f"- B: {diff['b']['label']} on {diff['b']['dataset']} ({diff['b']['created']})",
        f"- shared cases: {diff['shared_cases']} (only in A: {diff['only_a']}, "
        f"only in B: {diff['only_b']})",
        *[
            f"- **{side.upper()} stopped early** ({s['skipped']} cases skipped): only the cases "
            "it ran are paired; its summary means are not comparable with a complete run's."
            for side, s in (diff.get("stopped") or {}).items()
        ],
        "",
        "## Metrics (A and B are means over the shared cases; B minus A is paired)",
        "",
        "| metric | A | B | difference | verdict |",
        "|---|---|---|---|---|",
    ]
    for m in diff["metrics"]:
        d = fmt_interval(m["delta"], m["interval"]) if m["delta"] is not None else "-"
        out.append(f"| {m['metric']} | {_fmt(m['a'])} | {_fmt(m['b'])} | {d} | {m['verdict']} |")
    if diff["flips"]:
        out += [
            "",
            "## Checks that flipped",
            "",
            "| case | check | A | B | input |",
            "|---|---|---|---|---|",
        ]
        out += [
            f"| {f['id']} | {f['metric']} | {f['a']} | {f['b']} | {_short(f['question'])} |"
            for f in diff["flips"]
        ]
    if diff["status_changes"]:
        out += ["", "## Status changes", "", "| case | A | B | input |", "|---|---|---|---|"]
        out += [
            f"| {s['id']} | {s['a']} | {s['b']} | {_short(s['question'])} |"
            for s in diff["status_changes"]
        ]
    if diff["score_changes"]:
        out += [
            "",
            f"## Score changes of {PER_CASE_SCORE_DELTA:.2f} or more",
            "",
            "| case | score | A | B | input |",
            "|---|---|---|---|---|",
        ]
        out += [
            f"| {s['id']} | {s['metric']} | {_fmt(s['a'])} | {_fmt(s['b'])} | {_short(s['question'])} |"
            for s in diff["score_changes"]
        ]
    paths = diff.get("path_changes") or []
    if paths:
        out += [
            "",
            "## Path changes (steps each run took, where they differ)",
            "",
            "| case | A | B |",
            "|---|---|---|",
        ]
        out += [f"| {p['id']} | {_path(p['a'])} | {_path(p['b'])} |" for p in paths[:PATH_ROWS]]
        if len(paths) > PATH_ROWS:
            out.append(f"\n{len(paths) - PATH_ROWS} more in the JSON diff (`--json`).")
    return "\n".join(out) + "\n"


def _path(steps: list[str]) -> str:
    return " > ".join(steps).replace("|", "\\|") or "-"


def _short(text: str, limit: int = 90) -> str:
    text = " ".join((text or "").split()).replace("|", "\\|")
    return text if len(text) <= limit else text[: limit - 3] + "..."


def interval_of(summary: dict[str, Any], key: str) -> Interval | None:
    """The stored interval for a metric as an Interval, when the summary has one."""
    bounds = (summary.get("intervals") or {}).get(key)
    value = summary.get(key)
    if bounds is None or not isinstance(value, (int, float)):
        return None
    return Interval(
        mean=float(value), lo=bounds[0], hi=bounds[1], n=(summary.get("n") or {}).get(key, 0)
    )


__all__ = [
    "BASELINE_PATH",
    "COST_COLUMNS",
    "GOLDEN_COLUMNS",
    "REDTEAM_COLUMNS",
    "REGRESSION_TOLERANCE",
    "baseline_key",
    "bootstrap_mean",
    "compare_to_baseline",
    "diff_results",
    "interval_of",
    "load_baseline",
    "metric_keys",
    "per_case_values",
    "regressions",
    "render_compare",
    "render_diff",
    "render_run",
    "summary_table",
    "update_baseline",
]
