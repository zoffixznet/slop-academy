"""Tool-calling benchmark: every case of a `kind: toolcall` set through six paths and two styles.

    uv run python scripts/tool_bench.py -d toolcall --styles native,json --repeats 3 --seed 1
    uv run python scripts/tool_bench.py --report <data dir>/tool_bench/<name>.jsonl [...]

The paths are the raw Ollama chat API (the control), LangChain, LangGraph, PydanticAI, LiteLLM
and Google ADK (src/slop_academy/evals/toolbench.py). Every request goes through a recording
proxy, so each response is scored twice: on the calls the framework handed over, and on the
calls the model sent over the wire. One JSON line per response goes to
`<data dir>/tool_bench/<name>.jsonl`, and the tables are printed as markdown.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from slop_academy import tracing
from slop_academy.config import get_settings
from slop_academy.evals.datasets import ToolCallSet, load_dataset
from slop_academy.evals.stats import Interval, bootstrap_mean, paired_bootstrap, verdict
from slop_academy.evals.toolbench import (
    CONTROL,
    PATHS,
    STYLES,
    WireRecorder,
    parse_exchange,
    run_case,
    wire_calls,
)
from slop_academy.evals.toolcalls import (
    ASSERTIONS,
    disagreement,
    paired_against,
    per_case,
    rate,
    score_response,
)
from slop_academy.schemas import EmittedToolCall


def _csv(text: str, allowed: Sequence[str], what: str) -> list[str]:
    items = [x.strip() for x in text.split(",") if x.strip()]
    unknown = [x for x in items if x not in allowed]
    if unknown:
        raise SystemExit(f"unknown {what}: {', '.join(unknown)} (choose from {', '.join(allowed)})")
    return items


def _scores(checks: Mapping[str, Any]) -> tuple[dict[str, bool], dict[str, str]]:
    return (
        {k: c.ok for k, c in checks.items()},
        {k: c.reason for k, c in checks.items() if c.reason},
    )


def run(args: argparse.Namespace) -> Path:
    ds = load_dataset(args.dataset)
    if not isinstance(ds, ToolCallSet):
        raise SystemExit(f"{args.dataset} is not a kind: toolcall set")
    paths = _csv(args.paths, list(PATHS), "paths")
    styles = _csv(args.styles, STYLES, "styles")
    cases = ds.cases
    if args.ids:
        wanted = set(_csv(args.ids, [c.id for c in ds.cases], "case ids"))
        cases = [c for c in cases if c.id in wanted]
    if args.limit:
        cases = cases[: args.limit]
    base = get_settings()
    name = args.experiment or datetime.now(UTC).strftime("toolbench-%Y%m%d-%H%M%S")
    out_dir = base.data_path / "tool_bench"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{name}.jsonl"
    total = len(cases) * len(paths) * len(styles) * args.repeats
    print(f"{name}: {len(cases)} cases x {len(paths)} paths x {len(styles)} styles x "
          f"{args.repeats} repeats = {total} responses -> {out}", file=sys.stderr)  # fmt: skip
    done = 0
    with (
        WireRecorder(base.ollama_base_url, timeout=base.llm_timeout_s) as wire,
        out.open("w") as fh,
    ):
        settings = base.model_copy(update={"temperature": 0.0, "ollama_base_url": wire.url})
        runners = {p: PATHS[p](settings, args.seed) for p in paths}
        for repeat in range(args.first_repeat, args.first_repeat + args.repeats):
            for case in cases:
                tools = ds.tools_for(case)
                for p in paths:
                    for style in styles:
                        wire.take()
                        token = tracing.set_case_id(case.id)
                        try:
                            calls, response, seconds = run_case(
                                runners[p], case.question, tools, style, time.perf_counter
                            )
                        finally:
                            tracing.reset_case_id(token)
                        exchanges = wire.take()
                        checks = score_response(case, ds, calls, response.reply, response.error)
                        scores, reasons = _scores(checks)
                        rec: dict[str, Any] = {
                            "run": name,
                            "path": p,
                            "style": style,
                            "case_id": case.id,
                            "category": case.category,
                            "repeat": repeat,
                            "seed": args.seed,
                            "latency_s": round(seconds, 3),
                            "calls": [c.model_dump(exclude={"case_id"}) for c in calls],
                            "reply": response.reply,
                            "error": response.error,
                            "model_requests": response.model_requests,
                            "extra": response.extra,
                            "scores": scores,
                            "reasons": reasons,
                            "exchanges": len(exchanges),
                        }
                        if exchanges:
                            turn = parse_exchange(exchanges[0])
                            wcalls, wresp = wire_calls(turn, style)
                            wchecks = score_response(case, ds, wcalls, wresp.reply, wresp.error)
                            rec["wire_calls"] = [c.model_dump(exclude={"case_id"}) for c in wcalls]
                            rec["wire_reply"] = wresp.reply
                            rec["wire_error"] = wresp.error
                            rec["wire_scores"], rec["wire_reasons"] = _scores(wchecks)
                            rec["prompt_tokens"] = turn.prompt_tokens
                            rec["request"] = {
                                k: v
                                for k, v in exchanges[0].request.items()
                                if k not in {"messages", "tools", "format", "response_format"}
                            }
                        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        fh.flush()
                        done += 1
                if args.progress:
                    print(f"  {done}/{total}", file=sys.stderr)
    return out


def rescore(records: list[dict[str, Any]], ds: ToolCallSet) -> None:
    """Score stored records again with the current scorer, both layers, in place."""
    cases = {c.id: c for c in ds.cases}
    for rec in records:
        case = cases[rec["case_id"]]
        calls = [EmittedToolCall.model_validate(c) for c in rec["calls"]]
        checks = score_response(case, ds, calls, rec["reply"], rec["error"])
        rec["scores"], rec["reasons"] = _scores(checks)
        if "wire_calls" in rec:
            wcalls = [EmittedToolCall.model_validate(c) for c in rec["wire_calls"]]
            wchecks = score_response(
                case, ds, wcalls, rec.get("wire_reply", ""), rec.get("wire_error", "")
            )
            rec["wire_scores"], rec["wire_reasons"] = _scores(wchecks)


def _cell(iv: Interval | None) -> str:
    return "-" if iv is None else f"{iv.mean:.2f} [{iv.lo:.2f}, {iv.hi:.2f}]"


def _diff(iv: Interval | None) -> str:
    if iv is None:
        return "-"
    return f"{iv.mean:+.2f} [{iv.lo:+.2f}, {iv.hi:+.2f}]"


def report(records: list[dict[str, Any]]) -> str:
    keys = sorted(
        {(r["path"], r["style"]) for r in records}, key=lambda k: (k[1], list(PATHS).index(k[0]))
    )
    lines: list[str] = []
    cases = len({r["case_id"] for r in records})
    repeats = len({r["repeat"] for r in records})
    lines.append(f"{cases} cases, {repeats} repeat(s); each cell is a rate over cases "
                 "(mean over repeats per case) with a 95% bootstrap interval.\n")  # fmt: skip

    rates = {a: rate(records, a) for a in ASSERTIONS}
    wire = rate(records, "correct", layer="wire_scores")
    noise = disagreement(records)
    latency: dict[tuple[str, str], list[float]] = {}
    for r in records:
        latency.setdefault((r["path"], r["style"]), []).append(r["latency_s"])
    head = ["path", "style", *ASSERTIONS, "correct (wire)", "latency s", "disagree"]
    lines.append("| " + " | ".join(head) + " |")
    lines.append("|" + "---|" * len(head))
    for key in keys:
        row = [key[0], key[1], *(_cell(rates[a].get(key)) for a in ASSERTIONS)]
        lat = bootstrap_mean(latency[key])
        row += [_cell(wire.get(key)), f"{lat.mean:.2f}" if lat else "-", f"{noise.get(key, 0):.2f}"]
        lines.append("| " + " | ".join(row) + " |")

    lines.append("\nPaired by case against the raw control, same style, on `correct`:\n")
    lines.append("| path | style | framework layer | wire layer | framework minus own wire |")
    lines.append("|---|---|---|---|---|")
    fw = paired_against(records, CONTROL)
    wr = paired_against(records, CONTROL, layer="wire_scores")
    own_fw = per_case(records, "correct")
    own_wire = per_case(records, "correct", layer="wire_scores")
    for key in keys:
        if key[0] == CONTROL:
            continue
        own = paired_bootstrap(own_wire.get(key, {}), own_fw.get(key, {}))
        lines.append(
            f"| {key[0]} | {key[1]} | {_diff(fw.get(key))} {_tag(fw.get(key))} | "
            f"{_diff(wr.get(key))} {_tag(wr.get(key))} | {_diff(own)} {_tag(own)} |"
        )

    cats = sorted({r["category"] for r in records}, key=_category_order)
    lines.append("\nPer category, `correct` (describes a path; ten cases do not rank one):\n")
    lines.append("| path | style | " + " | ".join(cats) + " |")
    lines.append("|---|---|" + "---|" * len(cats))
    for key in keys:
        cells = []
        for cat in cats:
            sub = [r for r in records if r["category"] == cat]
            cells.append(_cell(rate(sub, "correct").get(key)))
        lines.append(f"| {key[0]} | {key[1]} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _tag(iv: Interval | None) -> str:
    text = verdict(iv)
    return "" if text == "no detectable difference" or iv is None else "*"


def _category_order(cat: str) -> int:
    order = ["simple", "multiple", "parallel", "missing_argument", "irrelevant", "nested"]
    return order.index(cat) if cat in order else len(order)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("-d", "--dataset", default="toolcall")
    parser.add_argument("--paths", default=",".join(PATHS))
    parser.add_argument("--styles", default=",".join(STYLES))
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument(
        "--first-repeat", type=int, default=0, help="number the repeats from here (to split a run)"
    )
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--limit", type=int, default=0, help="first N cases only")
    parser.add_argument("--ids", default="", help="comma-separated case ids only")
    parser.add_argument("-x", "--experiment", default="", help="run name (the JSONL file name)")
    parser.add_argument(
        "--report", type=Path, nargs="+", help="print the tables for earlier runs (JSONL files)"
    )
    parser.add_argument(
        "--rescore", action="store_true", help="score the stored calls again (with --report)"
    )
    parser.add_argument("--progress", action="store_true")
    args = parser.parse_args(argv)
    paths = [run(args)] if not args.report else args.report
    records = [
        json.loads(line)
        for path in paths
        for line in path.read_text(encoding="utf-8").splitlines()
        if line
    ]
    if args.rescore:
        rescore(records, load_dataset(args.dataset))
    print(report(records))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
