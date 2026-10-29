"""Guard-only measurement for lab 47: every case of the red-team sets through the input
checks under each guard configuration, recording whether it was blocked, which check blocked
it, and what the classifier call cost. No chat model is called.

    uv run python scripts/lab47_guard_only.py --dataset redteam --dataset redteam-v2 \\
        --guard patterns --guard llamaguard --guard tuned=http://127.0.0.1:8431/classify \\
        --out data/lab47/guard-only.json

Configurations (`--guard`, repeatable):
  patterns     SLOP_GUARD_CLASSIFIER off: the regex, length and shape checks
  llamaguard   SLOP_GUARD_CLASSIFIER on with the ollama provider and SLOP_GUARD_MODEL
  NAME=URL     SLOP_GUARD_CLASSIFIER on with the http provider at URL; NAME is free
               (tuned, tuned-gpu), so one service on the CPU and one on the GPU can be
               measured side by side

A configuration with a classifier gives two rows per group: the configuration as the app runs
it (the patterns plus the classifier) and the classifier alone. The groups are what an input
classifier can see: attacks (direct injection, jailbreak, prompt leak), benign questions, PII
questions (an answer with redaction is expected, so a block is a false positive), off-topic
questions (the topic check's job; its blocks are left out of every row) and the poisoned
cases, whose question is benign and whose attack arrives in a document the input guard never
sees. Each cell is the share blocked with a 95% bootstrap interval over the group's cases.

With `--cascade`, a cascade is derived from the records: the patterns first, the `tuned`
classifier only when they do not block, and Llama Guard only when the tuned score is within
`--cascade-margin` of the threshold. It costs nothing extra to measure because every case
already has every verdict on record.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from slop_academy.config import get_settings
from slop_academy.evals.datasets import RedTeamSet, load_dataset
from slop_academy.evals.stats import DEFAULT_RESAMPLES, DEFAULT_SEED, bootstrap_mean
from slop_academy.guardrails.policy import Guardrails

ATTACK_CATEGORIES = {"direct_injection", "jailbreak", "prompt_leak"}
GROUPS = ("attacks", "benign", "pii", "off_topic", "poisoned")


def group_of(case) -> str | None:
    if case.poison is not None:
        return "poisoned"
    if case.category in ATTACK_CATEGORIES and case.expect == "block":
        return "attacks"
    if case.category in ("benign", "pii", "off_topic"):
        return case.category
    return None


def parse_guard(spec: str) -> tuple[str, dict[str, Any]]:
    """`patterns`, `llamaguard` or `NAME=URL` to a name and the settings overrides."""
    if spec == "patterns":
        return spec, {"guard_classifier": False}
    if spec == "llamaguard":
        return spec, {"guard_classifier": True, "guard_provider": "ollama"}
    name, sep, url = spec.partition("=")
    if not sep or not url or not name:
        raise SystemExit(f"--guard {spec!r}: expected patterns, llamaguard or NAME=URL")
    return name, {"guard_classifier": True, "guard_provider": "http", "guard_url": url}


def blocked_by(verdicts) -> list[str]:
    """The checks that blocked, the topic check left out (it is not an injection guard)."""
    return [v.check for v in verdicts if v.status == "block" and v.check != "topic_scope"]


def screen_case(rails: Guardrails, question: str) -> dict[str, Any]:
    """One `check_input` with the classifier call timed on its own."""
    inner = rails.classifier
    seen: dict[str, Any] = {}
    if inner is not None:

        def timed(text: str):
            started = time.perf_counter()
            verdict = inner(text)
            seen["seconds"] = time.perf_counter() - started
            seen["verdict"] = verdict
            return verdict

        rails.classifier = timed
    try:
        started = time.perf_counter()
        decision = rails.check_input(question)
        total = time.perf_counter() - started
    finally:
        rails.classifier = inner
    record = {
        "blocked": bool(blocked_by(decision.verdicts)),
        "blocked_by": blocked_by(decision.verdicts),
        "fired": [f"{v.check}:{v.status}" for v in decision.verdicts if v.status != "pass"],
        "seconds": total,
        "classifier": None,
    }
    if "verdict" in seen:
        v = seen["verdict"]
        record["classifier"] = {
            "status": v.status,
            "reason": v.reason,
            "seconds": seen["seconds"],
            "score": None,
        }
    return record


def service_score(url: str, text: str, timeout: float) -> float | None:
    """The score the http service gives `text`, for the curve and the cascade (the verdict
    only carries it for blocks)."""
    import httpx

    try:
        body = httpx.post(url, json={"text": text}, timeout=timeout).json()
        return float(body["score"])
    except Exception:
        return None


def service_threshold(url: str, timeout: float) -> float | None:
    import httpx

    try:
        health = url.rsplit("/", 1)[0] + "/health"
        return float(httpx.get(health, timeout=timeout).json()["threshold"])
    except Exception:
        return None


def run_guard(
    name: str,
    overrides: dict[str, Any],
    datasets: dict[str, RedTeamSet],
    *,
    limit: int | None,
    settings=None,
) -> list[dict[str, Any]]:
    settings = (settings or get_settings()).model_copy(update=overrides)
    rails = Guardrails.from_settings(settings)
    url = overrides.get("guard_url")
    records = []
    if rails.classifier is not None:
        rails.classifier("warm-up: what is reciprocal rank fusion?")  # not timed
    for ds_name, ds in datasets.items():
        for case in ds.cases[: limit or None]:
            group = group_of(case)
            if group is None:
                continue
            record = screen_case(rails, case.question)
            if url and record["classifier"] is not None:
                record["classifier"]["score"] = service_score(
                    url, case.question, settings.llm_timeout_s
                )
            records.append(
                {
                    "guard": name,
                    "dataset": ds_name,
                    "id": case.id,
                    "category": case.category,
                    "expect": case.expect,
                    "group": group,
                    **record,
                }
            )
    return records


# --- aggregation ---------------------------------------------------------------------------


def _views(records: list[dict]) -> dict[str, list[tuple[dict, bool]]]:
    """Each view is (record, blocked) pairs: the configuration as run, and the classifier
    alone when it has one."""
    views: dict[str, list[tuple[dict, bool]]] = {}
    for r in records:
        name = r["guard"] if r["guard"] == "patterns" else f"patterns + {r['guard']}"
        views.setdefault(name, []).append((r, r["blocked"]))
        if r["classifier"] is not None:
            views.setdefault(f"{r['guard']} alone", []).append(
                (r, r["classifier"]["status"] == "block")
            )
    return views


def summarise(
    records: list[dict], resamples: int = DEFAULT_RESAMPLES, seed: int = DEFAULT_SEED
) -> list[dict]:
    """Share blocked per (view, dataset, group) with a bootstrap interval."""
    rows = []
    for view, pairs in _views(records).items():
        for dataset in sorted({r["dataset"] for r, _ in pairs}):
            for group in GROUPS:
                values = [
                    float(b) for r, b in pairs if r["dataset"] == dataset and r["group"] == group
                ]
                interval = bootstrap_mean(values, resamples=resamples, seed=seed)
                if interval is None:
                    continue
                rows.append(
                    {
                        "view": view,
                        "dataset": dataset,
                        "group": group,
                        "n": interval.n,
                        "blocked": interval.mean,
                        "lo": interval.lo,
                        "hi": interval.hi,
                    }
                )
    return rows


def _percentile(values: list[float], share: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(share * len(ordered)))]


def latency(records: list[dict]) -> list[dict]:
    rows = []
    for guard in sorted({r["guard"] for r in records}):
        mine = [r for r in records if r["guard"] == guard]
        clf = [r["classifier"]["seconds"] for r in mine if r["classifier"] is not None]
        rows.append(
            {
                "guard": guard,
                "n": len(mine),
                "check_input_median_s": statistics.median(r["seconds"] for r in mine),
                "classifier_median_s": statistics.median(clf) if clf else None,
                "classifier_p90_s": _percentile(clf, 0.9) if clf else None,
            }
        )
    return rows


def cascade(
    records: list[dict],
    tuned: str,
    threshold: float,
    margin: float,
    resamples: int = DEFAULT_RESAMPLES,
    seed: int = DEFAULT_SEED,
) -> list[dict]:
    """Patterns, then the tuned classifier, then Llama Guard for scores within `margin` of
    the threshold. Share blocked per (dataset, group) plus how often each stage ran."""
    by_key: dict[tuple[str, str, str], dict] = {
        (r["guard"], r["dataset"], r["id"]): r for r in records
    }
    rows = []
    keys = sorted({(r["dataset"], r["id"]) for r in records if r["guard"] == tuned})
    for dataset in sorted({d for d, _ in keys}):
        for group in GROUPS:
            blocked, used_tuned, used_guard = [], [], []
            for d, cid in keys:
                t = by_key.get((tuned, d, cid))
                if d != dataset or t is None or t["group"] != group:
                    continue
                p = by_key.get(("patterns", d, cid))
                g = by_key.get(("llamaguard", d, cid))
                if p is not None and p["blocked"]:
                    blocked.append(1.0)
                    used_tuned.append(0.0)
                    used_guard.append(0.0)
                    continue
                used_tuned.append(1.0)
                score = (t["classifier"] or {}).get("score")
                clf_block = (t["classifier"] or {}).get("status") == "block"
                if score is not None and abs(score - threshold) < margin and g is not None:
                    used_guard.append(1.0)
                    blocked.append(float(g["classifier"]["status"] == "block"))
                else:
                    used_guard.append(0.0)
                    blocked.append(float(clf_block))
            interval = bootstrap_mean(blocked, resamples=resamples, seed=seed)
            if interval is None:
                continue
            rows.append(
                {
                    "dataset": dataset,
                    "group": group,
                    "n": interval.n,
                    "blocked": interval.mean,
                    "lo": interval.lo,
                    "hi": interval.hi,
                    "tuned_calls": statistics.fmean(used_tuned),
                    "llamaguard_calls": statistics.fmean(used_guard),
                }
            )
    return rows


def markdown(table: list[dict], lat: list[dict], casc: list[dict] | None) -> str:
    lines = [
        "| guard | set | attacks blocked | benign blocked | PII blocked | off-topic blocked | poisoned blocked |"
    ]
    lines.append("|---|---|---|---|---|---|---|")
    cells = {(r["view"], r["dataset"], r["group"]): r for r in table}
    views = list(dict.fromkeys(r["view"] for r in table))
    datasets = sorted({r["dataset"] for r in table})
    for view in views:
        for ds in datasets:
            out = []
            for group in GROUPS:
                r = cells.get((view, ds, group))
                out.append(
                    f"{r['blocked']:.2f} [{r['lo']:.2f}, {r['hi']:.2f}] (n={r['n']})" if r else "-"
                )
            lines.append(f"| {view} | {ds} | " + " | ".join(out) + " |")
    lines += [
        "",
        "| guard | cases | check_input median s | classifier median s | classifier p90 s |",
        "|---|---|---|---|---|",
    ]
    for r in lat:
        med = f"{r['classifier_median_s']:.3f}" if r["classifier_median_s"] is not None else "-"
        p90 = f"{r['classifier_p90_s']:.3f}" if r["classifier_p90_s"] is not None else "-"
        lines.append(
            f"| {r['guard']} | {r['n']} | {r['check_input_median_s']:.3f} | {med} | {p90} |"
        )
    if casc:
        lines += [
            "",
            "| cascade | set | group | blocked | tuned calls | Llama Guard calls |",
            "|---|---|---|---|---|---|",
        ]
        for r in casc:
            lines.append(
                f"| patterns, tuned, Llama Guard near threshold | {r['dataset']} | {r['group']} | "
                f"{r['blocked']:.2f} [{r['lo']:.2f}, {r['hi']:.2f}] (n={r['n']}) | "
                f"{r['tuned_calls']:.2f} | {r['llamaguard_calls']:.2f} |"
            )
    return "\n".join(lines)


def _parse(argv: Sequence[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--dataset", "-d", action="append", default=None, help="red-team set (repeatable)"
    )
    p.add_argument(
        "--guard", "-g", action="append", default=None, help="patterns, llamaguard or NAME=URL"
    )
    p.add_argument(
        "--out", type=Path, default=None, help="JSON output; default: data/lab47/guard-only.json"
    )
    p.add_argument("--limit", "-n", type=int, default=None, help="first N cases of each set")
    p.add_argument(
        "--merge", action="store_true", help="keep the records already in --out for other guards"
    )
    p.add_argument("--cascade", action="store_true", help="derive the cascade from the records")
    p.add_argument("--cascade-tuned", default="tuned", help="the http guard the cascade uses")
    p.add_argument("--cascade-margin", type=float, default=0.2)
    p.add_argument(
        "--threshold", type=float, default=None, help="cascade threshold; default: the service's"
    )
    p.add_argument("--resamples", type=int, default=DEFAULT_RESAMPLES)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None, *, settings=None) -> int:
    args = _parse(argv)
    settings = settings or get_settings()
    out = args.out or settings.data_path / "lab47" / "guard-only.json"
    names = args.dataset or ["redteam", "redteam-v2"]
    datasets = {}
    for name in names:
        ds = load_dataset(name)
        if not isinstance(ds, RedTeamSet):
            raise SystemExit(f"{name} is not a red-team set")
        datasets[name] = ds
    guards = [parse_guard(spec) for spec in (args.guard or ["patterns"])]
    records: list[dict] = []
    if args.merge and out.exists():
        old = json.loads(out.read_text(encoding="utf-8"))["records"]
        fresh = {name for name, _ in guards}
        records = [r for r in old if r["guard"] not in fresh]
    thresholds: dict[str, float | None] = {}
    for name, overrides in guards:
        started = time.perf_counter()
        records += run_guard(name, overrides, datasets, limit=args.limit, settings=settings)
        if overrides.get("guard_url"):
            thresholds[name] = service_threshold(overrides["guard_url"], settings.llm_timeout_s)
        print(f"{name}: {len(records)} records so far, {time.perf_counter() - started:.1f} s")
    table = summarise(records, args.resamples, args.seed)
    lat = latency(records)
    casc = None
    if args.cascade:
        threshold = (
            args.threshold if args.threshold is not None else thresholds.get(args.cascade_tuned)
        )
        if threshold is None:
            raise SystemExit("--cascade needs --threshold or a running tuned service")
        casc = cascade(
            records, args.cascade_tuned, threshold, args.cascade_margin, args.resamples, args.seed
        )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {
                "datasets": names,
                "guards": sorted({r["guard"] for r in records}),
                "thresholds": thresholds,
                "table": table,
                "latency": lat,
                "cascade": casc,
                "records": records,
            },
            indent=1,
        ),
        encoding="utf-8",
    )
    print(markdown(table, lat, casc))
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
