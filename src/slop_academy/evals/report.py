"""Markdown reports, the committed baseline, and the regression check."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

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
REGRESSION_TOLERANCE = 0.10  # absolute drop allowed on a 0-1 metric before it counts


def _fmt(v: Any) -> str:
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.2f}"
    return str(v)


def _at_k(key: str, k: int) -> str:
    """`hit@5` -> `hit@<k>`: RetrievalMetrics names its keys after the run's top-k."""
    return key.replace("@5", f"@{k}") if key.endswith("@5") else key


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
        cells = [_fmt(s.get(_at_k(key, k))) for key, _, _ in cols]
        lines.append(f"| {r['label']} | {s['cases']} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def render_run(result: dict[str, Any]) -> str:
    out = [
        f"# Eval: {result['label']} on {result['dataset']}",
        "",
        f"- created: {result['created']}, duration {result['duration_s']}s",
        f"- chat model: `{result['chat_model'] or 'none (retrieval only)'}`, "
        f"embeddings: `{result['embed_model']}`, "
        f"top-k: {result['top_k']}",
        f"- judge: `{result['judge_model']}`" if result.get("judge_model") else "- judge: off",
        "",
        "## Summary",
        "",
        summary_table([result]),
        "## Cases",
        "",
        "| case | status | scores | failed checks | flagged | calls | latency s |",
        "|---|---|---|---|---|---|---|",
    ]
    for row in result["cases"]:
        scores = ", ".join(f"{k}={v:.2f}" for k, v in row["scores"].items()) or "-"
        failed = ", ".join(k for k, v in row["assertions"].items() if not v) or "-"
        flagged = ", ".join(row.get("flagged", [])) or "-"
        out.append(
            f"| {row['id']} | {row['status']} | {scores} | {failed} | {flagged} | "
            f"{row.get('llm_calls', '-')} | {_fmt(row.get('latency_s'))} |"
        )
    errors = [r for r in result["cases"] if r.get("error")]
    if errors:
        out += ["", "## Errors", ""]
        out += [f"- `{r['id']}`: {r['error']}" for r in errors]
    broken = [r for r in result["cases"] if r.get("evaluator_errors")]
    if broken:
        out += ["", "## Evaluator errors", ""]
        out += [f"- `{r['id']}`: {'; '.join(r['evaluator_errors'])}" for r in broken]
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
            f"- created: {r0['created']}",
            f"- embeddings: `{r0['embed_model']}`, top-k: {r0['top_k']}",
            _judges_line(results),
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
    ]
    return "\n".join(out)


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


def update_baseline(results: list[dict[str, Any]], path: Path | None = None) -> Path:
    path = path or BASELINE_PATH
    data = load_baseline(path)
    for r in results:
        s = r["summary"]
        data[baseline_key(r)] = {
            "chat_model": r["chat_model"],
            "created": r["created"],
            "cases": s["cases"],
            "metrics": {
                **{
                    k: v
                    for k, v in s.items()
                    if isinstance(v, float)
                    and k not in ("mean_latency_s", "mean_llm_calls", "mean_tool_calls")
                },
                **({"errored": s["errored"]} if "errored" in s else {}),
            },
        }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def regressions(result: dict[str, Any], baseline: dict[str, Any]) -> list[str]:
    """Metrics that dropped by more than the tolerance compared with the baseline, metrics the
    baseline has but this run could not compute (every case crashed, say), and any rise in the
    number of errored cases."""
    base = baseline.get(baseline_key(result))
    if not base:
        return []  # no baseline for this engine, dataset and number of cases
    out = []
    name = baseline_key(result)
    for key, old in base["metrics"].items():
        new = result["summary"].get(key)
        if not isinstance(old, (int, float)):
            continue
        if not isinstance(new, (int, float)):
            out.append(f"{name} {key}: {old:.2f} -> missing")
        elif key == "errored":
            if new > old:
                out.append(f"{name} errored cases: {old} -> {new}")
        elif new < old - REGRESSION_TOLERANCE:
            out.append(f"{name} {key}: {old:.2f} -> {new:.2f}")
    return out
