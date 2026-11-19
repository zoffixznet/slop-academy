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
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

from slop_academy import tracing
from slop_academy.config import get_settings
from slop_academy.evals.datasets import ToolCallCase, ToolCallSet, ToolSpec, load_dataset
from slop_academy.evals.stats import Interval, bootstrap_mean, paired_bootstrap, verdict
from slop_academy.evals.tool_stubs import render_stubs
from slop_academy.evals.toolbench import (
    CONTROL,
    PATHS,
    STYLES,
    SYSTEM_PROMPT,
    Response,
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
from slop_academy.evals.toolsearch import (
    SEARCH_SYSTEM_PROMPT,
    SEARCH_TOOL,
    SearchOutcome,
    ToolIndex,
    expected_tools,
    pad_tools,
    position_third,
    recall_at_k,
    search_turn,
    window_share,
)
from slop_academy.schemas import EmittedToolCall
from slop_academy.store.embeddings import dense_encoder
from slop_academy.tracing import capture_tool_calls
from slop_academy.vram import chat_context_window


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


def _sizes(text: str) -> list[int]:
    try:
        sizes = [int(x) for x in text.split(",") if x.strip()]
    except ValueError:
        raise SystemExit(f"--tools takes tool counts, for example 5,20,50: {text!r}") from None
    if any(n < 0 for n in sizes):
        raise SystemExit("--tools: a tool count cannot be negative")
    return sizes


@dataclass
class Offer:
    """What one case is offered in one variant of a run."""

    # "case" (part 1), "n=50", "none", "top5@100", "top5+search@100", "top5+search+prompt@100"
    variant: str
    tools: list[ToolSpec]
    universe: list[str] = field(default_factory=list)  # the padded list retrieval chose from
    positions: dict[str, int] = field(default_factory=dict)
    search_k: int = 0  # matches per search_tools call (0: as many as the first turn offered)


def offers(
    case: ToolCallCase,
    ds: ToolCallSet,
    pool: list[ToolSpec],
    sizes: list[int],
    seed: int,
    retrieve: int = 0,
    search: bool = False,
    index: ToolIndex | None = None,
    search_prompt: bool = False,
    search_k: int = 0,
) -> list[Offer]:
    """The variants one case runs in: its own tools (no sizes), no tools at all (size 0), or
    padded to each size; with `retrieve`, the top-k of each padded list instead. With `search`
    and no `retrieve`, the first turn offers `search_tools` alone (deferred tools).
    `search_prompt` marks a search variant that runs with `SEARCH_SYSTEM_PROMPT` instead of
    part 1's."""
    own = ds.tools_for(case)
    if not sizes:
        return [Offer("case", own)]
    out = []
    for n in sizes:
        if n == 0:
            out.append(Offer("none", []))
            continue
        padded = pad_tools(case.id, own, pool, n, seed)
        if not retrieve and not search:
            out.append(Offer(f"n={n}", padded.tools, positions=padded.positions))
            continue
        assert index is not None
        top = index.top_k(case.question, retrieve, among=padded.names) if retrieve else []
        extra = ("+search" if search else "") + ("+prompt" if search_prompt else "")
        label = f"top{retrieve}{extra}@{n}"
        out.append(
            Offer(label, top, universe=padded.names, positions=padded.positions, search_k=search_k)
        )
    return out


def scored_case(case: ToolCallCase, ds: ToolCallSet, offered: list[str]) -> ToolCallCase:
    """The case as the scorer should see it: offering what it was offered, so a call to a
    distractor is a wrong function and a call to a tool never offered a hallucinated one."""
    return case if not offered else case.model_copy(update={"tools": offered})


def _exchange_summary(ex: Any) -> dict[str, Any]:
    turn = parse_exchange(ex)
    out: dict[str, Any] = {"status": ex.status, "prompt_tokens": turn.prompt_tokens}
    if ex.status >= 400:
        out["error"] = ex.body[:300]
    return out


def run(args: argparse.Namespace) -> Path:
    ds = load_dataset(args.dataset)
    if not isinstance(ds, ToolCallSet):
        raise SystemExit(f"{args.dataset} is not a kind: toolcall set")
    paths = _csv(args.paths, list(PATHS), "paths")
    styles = _csv(args.styles, STYLES, "styles")
    sizes = _sizes(args.tools)
    pool: list[ToolSpec] = []
    if args.pool:
        pool_set = load_dataset(args.pool)
        if not isinstance(pool_set, ToolCallSet):
            raise SystemExit(f"{args.pool} is not a kind: toolcall set")
        pool = pool_set.tools
    if any(sizes) and not pool:
        raise SystemExit("--tools needs --pool")
    if (args.retrieve or args.search_tool) and (len(sizes) != 1 or not sizes[0]):
        raise SystemExit("--retrieve and --search-tool take one --tools size, the pool to search")
    if args.search_tool and (paths != ["raw"] or styles != ["native"]):
        raise SystemExit("--search-tool runs on --paths raw --styles native")
    if args.search_tool and not (args.retrieve or args.search_k):
        raise SystemExit("--search-tool needs --retrieve, or --search-k to search from nothing")
    if args.search_prompt and not args.search_tool:
        raise SystemExit("--search-prompt goes with --search-tool")
    scoring = ds.model_copy(update={"tools": [*ds.tools, *pool, SEARCH_TOOL]}) if pool else ds
    cases = ds.cases
    if args.ids:
        wanted = set(_csv(args.ids, [c.id for c in ds.cases], "case ids"))
        cases = [c for c in cases if c.id in wanted]
    if args.limit:
        cases = cases[: args.limit]
    base = get_settings()
    index = None
    if args.retrieve or args.search_tool:
        index = ToolIndex([*ds.tools, *pool], dense_encoder(base))
    window = chat_context_window(base)
    name = args.experiment or datetime.now(UTC).strftime("toolbench-%Y%m%d-%H%M%S")
    out_dir = base.data_path / "tool_bench"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{name}.jsonl"
    variants = max(1, len(sizes))
    total = len(cases) * len(paths) * len(styles) * args.repeats * variants
    print(f"{name}: {len(cases)} cases x {variants} variants x {len(paths)} paths x "
          f"{len(styles)} styles x {args.repeats} repeats = {total} responses -> {out}",
          file=sys.stderr)  # fmt: skip
    done = 0
    with (
        WireRecorder(base.ollama_base_url, timeout=base.llm_timeout_s) as wire,
        out.open("w") as fh,
    ):
        settings = base.model_copy(update={"temperature": 0.0, "ollama_base_url": wire.url})
        runners = {p: PATHS[p](settings, args.seed) for p in paths}
        for repeat in range(args.first_repeat, args.first_repeat + args.repeats):
            for case in cases:
                for offer in offers(
                    case,
                    ds,
                    pool,
                    sizes,
                    args.seed,
                    args.retrieve,
                    args.search_tool,
                    index,
                    args.search_prompt,
                    args.search_k,
                ):
                    for p in paths:
                        for style in styles:
                            rec = _one(args, wire, runners[p], case, offer, style, scoring, index)
                            rec.update(run=name, repeat=repeat, seed=args.seed, window=window)
                            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                            fh.flush()
                            done += 1
                if args.progress:
                    print(f"  {done}/{total}", file=sys.stderr)
    after = chat_context_window(base)
    if after != window:
        print(f"the chat model's window was {window} before the run and {after} after",
              file=sys.stderr)  # fmt: skip
    return out


def _search_chat(runner: Any) -> Any:
    def chat(messages: list[dict[str, Any]], tools: list[ToolSpec]) -> dict[str, Any]:
        return runner._chat({"messages": messages, "tools": [t.openai_tool() for t in tools]})

    return chat


def _run_offer(
    runner: Any, case: ToolCallCase, offer: Offer, style: str, index: ToolIndex | None
) -> tuple[list[EmittedToolCall], Response, float, SearchOutcome | None]:
    if not offer.variant.startswith("top") or "+search" not in offer.variant:
        calls, response, seconds = run_case(
            runner, case.question, offer.tools, style, time.perf_counter
        )
        return calls, response, seconds, None
    assert index is not None
    k = offer.search_k or len(offer.tools)

    def search(query: str, exclude: Sequence[str]) -> list[ToolSpec]:
        among = [n for n in offer.universe if n not in set(exclude)]
        return index.top_k(query, k, among=among)

    system = SEARCH_SYSTEM_PROMPT if "+prompt" in offer.variant else SYSTEM_PROMPT
    start = time.perf_counter()
    outcome = None
    with capture_tool_calls() as captured:
        try:
            outcome = search_turn(
                _search_chat(runner),
                [{"role": "system", "content": system},
                 {"role": "user", "content": case.question}],
                offer.tools,
                search,
                source=runner.name,
            )  # fmt: skip
            response = Response(reply=outcome.reply, model_requests=outcome.turns)
        except Exception as exc:  # a failed request is a result, as on every path
            response = Response(error=f"{type(exc).__name__}: {exc}"[:500])
    return list(captured), response, time.perf_counter() - start, outcome


def _one(
    args: argparse.Namespace,
    wire: WireRecorder,
    runner: Any,
    case: ToolCallCase,
    offer: Offer,
    style: str,
    scoring: ToolCallSet,
    index: ToolIndex | None,
) -> dict[str, Any]:
    wire.take()
    token = tracing.set_case_id(case.id)
    try:
        calls, response, seconds, outcome = _run_offer(runner, case, offer, style, index)
        again = None
        if args.twice:  # the same request straight after: does a cached prefix show?
            first = wire.take()
            _, _, seconds2, _ = _run_offer(runner, case, offer, style, index)
            second = wire.take()
            again = {
                "latency_s": round(seconds2, 3),
                "exchanges": [_exchange_summary(e) for e in second],
            }
            wire_exchanges = first
        else:
            wire_exchanges = None
    finally:
        tracing.reset_case_id(token)
    exchanges = wire_exchanges if wire_exchanges is not None else wire.take()
    offered = [t.name for t in (outcome.offered if outcome else offer.tools)]
    padded = offer.variant != "case"
    target = scored_case(case, scoring, offered) if padded else case
    checks = score_response(target, scoring, calls, response.reply, response.error)
    scores, reasons = _scores(checks)
    rec: dict[str, Any] = {
        "path": runner.name,
        "style": style,
        "case_id": case.id,
        "category": case.category,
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
    if padded:
        summaries = [_exchange_summary(e) for e in exchanges]
        specs = {t.name: t for t in scoring.tools}
        wanted = expected_tools(case)
        near = sorted({n for n in offered for w in wanted if f"near:{w}" in specs[n].tags})
        rec.update(
            variant=offer.variant,
            expected=wanted,
            first_offered=[t.name for t in offer.tools],
            near_misses_offered=near,
            wrong_kinds=[_kind(c.name, case, specs) for c in calls if c.name not in case.tools],
            offered=offered,
            positions=offer.positions,
            wire=summaries,
            prompt_tokens_total=sum(e["prompt_tokens"] or 0 for e in summaries),
        )
        if again is not None:
            rec["again"] = again
        if outcome is not None:
            rec["search"] = {
                "queries": outcome.queries,
                "searched_again": outcome.searched_again,
                "first_turn_calls": outcome.first_turn_calls,
                "turns": outcome.turns,
            }
    if exchanges:
        turn = parse_exchange(exchanges[0])
        wcalls, wresp = wire_calls(turn, style)
        wchecks = score_response(target, scoring, wcalls, wresp.reply, wresp.error)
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
    return rec


def _kind(name: str, case: ToolCallCase, specs: Mapping[str, ToolSpec]) -> str:
    """What kind of tool a wrong call went to: a near-miss or unrelated distractor, another
    tool of the set, or one that is not in the set or the pool at all."""
    spec = specs.get(name)
    if spec is None:
        return "unknown"
    for kind in ("near-miss", "unrelated"):
        if kind in spec.tags:
            return kind
    return "set"


def rescore(records: list[dict[str, Any]], ds: ToolCallSet, pool: Sequence[ToolSpec] = ()) -> None:
    """Score stored records again with the current scorer, both layers, in place. Records of
    padded runs are scored against what they were offered, with the pool's specs."""
    cases = {c.id: c for c in ds.cases}
    scoring = ds.model_copy(update={"tools": [*ds.tools, *pool, SEARCH_TOOL]}) if pool else ds
    for rec in records:
        case = cases[rec["case_id"]]
        if rec.get("offered"):
            case = scored_case(case, scoring, rec["offered"])
        calls = [EmittedToolCall.model_validate(c) for c in rec["calls"]]
        checks = score_response(case, scoring, calls, rec["reply"], rec["error"])
        rec["scores"], rec["reasons"] = _scores(checks)
        if "wire_calls" in rec and not rec.get("search"):
            wcalls = [EmittedToolCall.model_validate(c) for c in rec["wire_calls"]]
            wchecks = score_response(
                case, scoring, wcalls, rec.get("wire_reply", ""), rec.get("wire_error", "")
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


# --- part 2: many tools ------------------------------------------------------------------------


NO_CALL = ("irrelevant", "missing_argument")


def _variant_order(v: str) -> tuple[int, int, str]:
    if v == "none":
        return (0, 0, v)
    if v.startswith("n="):
        return (1, int(v[2:]), v)
    return (2, 0, v)


def _did_not_fit(rec: Mapping[str, Any]) -> bool:
    return any(e.get("status", 200) >= 400 for e in rec.get("wire", []))


def _came_back(rec: Mapping[str, Any]) -> str:
    """A short label for what a request that did not fit returned to the harness."""
    err = rec.get("error") or ""
    if not err:
        return "a reply"
    for marker in ("exceed_context_size_error", "context"):
        if marker in err:
            return f"{err.split(':')[0]} ({marker})"
    return err.split(":")[0]


def _mean(values: Sequence[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _fmt(x: float | None, digits: int = 0) -> str:
    return "-" if x is None else f"{x:,.{digits}f}"


def scaling_report(records: list[dict[str, Any]], at: int = 50) -> str:
    """Tables for padded and retrieval runs: one row per (path, variant)."""
    recs = [{**r, "style": r["variant"]} for r in records if r.get("variant")]
    if not recs:
        return ""
    keys = sorted({(r["path"], r["style"]) for r in recs},
                  key=lambda k: (list(PATHS).index(k[0]), _variant_order(k[1])))  # fmt: skip
    window = next((r.get("window") for r in recs if r.get("window")), None)
    cases = len({r["case_id"] for r in recs})
    head = ["path", "variant", "correct", "right_function", "exact_arguments",
            "no_unnecessary_call", "prompt tokens", "share of window", "tokens per tool",
            "did not fit", "what came back", "latency s", "model calls", "searched"]  # fmt: skip
    lines = [f"{cases} cases; window {window} tokens; rates over cases with 95% bootstrap "
             "intervals; prompt tokens are the first turn's prompt_eval_count.\n",
             "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]  # fmt: skip
    rates = {a: rate(recs, a) for a in ("correct", "right_function", "exact_arguments",
                                        "no_unnecessary_call")}  # fmt: skip
    none_tokens = {
        (r["path"], r["case_id"]): r["prompt_tokens"]
        for r in recs
        if r["style"] == "none" and r.get("prompt_tokens")
    }
    for key in keys:
        rows = [r for r in recs if (r["path"], r["style"]) == key]
        toks = [r["prompt_tokens"] for r in rows if r.get("prompt_tokens")]
        mean_tok = _mean(toks)
        per_tool = []
        for r in rows:
            n = len(r.get("offered") or [])
            base = none_tokens.get((r["path"], r["case_id"]))
            if n and base and r.get("prompt_tokens") and "+search" not in key[1]:
                per_tool.append((r["prompt_tokens"] - base) / n)
        unfit = [r for r in rows if _did_not_fit(r)]
        back = sorted({_came_back(r) for r in unfit})
        share = window_share(round(mean_tok) if mean_tok else None, window)
        searched = [bool((r.get("search") or {}).get("queries")) for r in rows]
        row = [
            key[0],
            key[1],
            *(_cell(rates[a].get(key)) for a in rates),
            _fmt(mean_tok),
            "-" if share is None else f"{share:.2f}",
            _fmt(_mean(per_tool)),
            f"{len(unfit)}/{len(rows)}",
            "; ".join(back) or "-",
            _fmt(_mean([r["latency_s"] for r in rows]), 2),
            _fmt(_mean([len(r.get("wire") or []) or 1 for r in rows]), 2),
            f"{sum(searched) / len(rows):.2f}" if any("search" in r for r in rows) else "-",
        ]
        lines.append("| " + " | ".join(row) + " |")

    by_case = per_case(recs, "correct")
    lines.append("\nPaired by case on `correct` (variant minus reference):\n")
    lines.append("| path | variant | against the smallest | against the largest that fits |")
    lines.append("|---|---|---|---|")
    for path in sorted({k[0] for k in keys}, key=list(PATHS).index):
        sized = sorted(
            (k[1] for k in keys if k[0] == path and k[1].startswith("n=")), key=_variant_order
        )
        if not sized:
            continue
        fits = [v for v in sized
                if not any(_did_not_fit(r) for r in recs if (r["path"], r["style"]) == (path, v))]  # fmt: skip
        refs = (sized[0], fits[-1] if fits else None)
        for key in (k for k in keys if k[0] == path and k[1] != "none"):
            cells = []
            for ref in refs:
                if ref is None or ref == key[1]:
                    cells.append("-")
                    continue
                iv = paired_bootstrap(by_case.get((path, ref), {}), by_case.get(key, {}))
                cells.append(f"{_diff(iv)} vs {ref} {_tag(iv)}".rstrip())
            lines.append(f"| {path} | {key[1]} | {cells[0]} | {cells[1]} |")

    label = f"n={at}"
    sub = [r for r in recs if r["style"] == label and r["category"] not in NO_CALL]
    if sub:
        lines.append(f"\nAt {at} tools, `correct` on cases that need a tool, by where the first "
                     "needed tool sat and by whether a near-miss of it was offered:\n")  # fmt: skip
        lines.append("| path | first third | middle third | last third | near-miss offered | "
                     "no near-miss | wrong calls: near-miss / unrelated |")  # fmt: skip
        lines.append("|---|---|---|---|---|---|---|")
        for path in sorted({r["path"] for r in sub}, key=list(PATHS).index):
            rows = [r for r in sub if r["path"] == path]
            groups: dict[str, list[float]] = {}
            for r in rows:
                pos = [r["positions"][n] for n in r.get("positions", {}) if n in _needed(r)]
                if pos:
                    third = position_third(min(pos), len(r["offered"]))
                    groups.setdefault(third, []).append(float(r["scores"]["correct"]))
                near = "near" if r.get("near_misses_offered") else "clear"
                groups.setdefault(near, []).append(float(r["scores"]["correct"]))
            all_rows = [r for r in recs if r["style"] == label and r["path"] == path]
            kinds = [k for r in all_rows for k in r.get("wrong_kinds", [])]
            cells = []
            for g in ("first", "middle", "last", "near", "clear"):
                v = groups.get(g, [])
                cells.append(f"{_cell(bootstrap_mean(v))} (n={len(v)})" if v else "-")
            lines.append(f"| {path} | " + " | ".join(cells)
                         + f" | {kinds.count('near-miss')} / {kinds.count('unrelated')} |")  # fmt: skip

    again = [r for r in recs if r.get("again")]
    if again:
        lines.append("\nThe same request twice in a row:\n")
        lines.append(
            "| variant | requests | prompt tokens, first | second | latency s, first | second |"
        )
        lines.append("|---|---|---|---|---|---|")
        for v in sorted({r["style"] for r in again}, key=_variant_order):
            rows = [r for r in again if r["style"] == v]
            t1 = [r["prompt_tokens"] for r in rows if r.get("prompt_tokens")]
            t2 = [e["prompt_tokens"] for r in rows for e in r["again"]["exchanges"][:1]
                  if e.get("prompt_tokens")]  # fmt: skip
            l1 = [r["latency_s"] for r in rows]
            l2 = [r["again"]["latency_s"] for r in rows]
            lines.append(f"| {v} | {len(rows)} | {_fmt(_mean(t1))} | {_fmt(_mean(t2))} | "
                         f"{_fmt(_mean(l1), 2)} | {_fmt(_mean(l2), 2)} |")  # fmt: skip

    searched = [r for r in recs if r.get("search")]
    if searched:
        lines.append("\nSearch on demand, by category: share of cases that searched, and of "
                     "those, how many found a needed tool the top-k had missed:\n")  # fmt: skip
        lines.append("| category | searched | found a missed tool | searched twice |")
        lines.append("|---|---|---|---|")
        for cat in sorted({r["category"] for r in searched}, key=_category_order):
            rows = [r for r in searched if r["category"] == cat]
            did = [r for r in rows if r["search"]["queries"]]
            found = sum(1 for r in did if _recovered(r))
            again_n = sum(1 for r in did if r["search"]["searched_again"])
            lines.append(f"| {cat} | {len(did)}/{len(rows)} | {found} | {again_n} |")
    return "\n".join(lines)


def _needed(rec: Mapping[str, Any]) -> set[str]:
    """The tools the record's case needed (`expected_tools()`, stored at run time)."""
    return set(rec.get("expected") or [])


def _recovered(rec: Mapping[str, Any]) -> bool:
    """A search added a tool the case needed that the first turn's top-k did not offer."""
    first = set(rec.get("first_offered") or [])
    needed = set(rec.get("expected") or [])
    return bool(needed - first) and needed <= set(rec.get("offered") or [])


def recall_table(
    cases: Sequence[ToolCallCase],
    ds: ToolCallSet,
    pool: Sequence[ToolSpec],
    encoder: Any,
    n: int,
    ks: Sequence[int],
    seed: int,
) -> str:
    """recall@k of tool retrieval alone, embedding the tools with and without their parameter
    descriptions, ranking within each case's n-tool padded list."""
    lines = [f"recall@k within each case's {n}-tool list (mean over cases, 95% interval):\n",
             "| embedded text | cases | " + " | ".join(f"recall@{k}" for k in ks) + " |",
             "|---|---|" + "---|" * len(ks)]  # fmt: skip
    for with_params in (False, True):
        index = ToolIndex([*ds.tools, *pool], encoder, with_parameters=with_params)
        for group, chosen in (
            ("needs a tool", [c for c in cases if c.expected_calls]),
            ("missing argument", [c for c in cases if c.category == "missing_argument"]),
        ):
            per_k: dict[int, list[float]] = {k: [] for k in ks}
            for case in chosen:
                padded = pad_tools(case.id, ds.tools_for(case), pool, n, seed)
                ranked = [t.name for t in index.rank(case.question, padded.names)]
                for k in ks:
                    r = recall_at_k(ranked, expected_tools(case), k)
                    if r is not None:
                        per_k[k].append(r)
            text = "name, description" + (", parameters" if with_params else "")
            cells = [_cell(bootstrap_mean(per_k[k])) for k in ks]
            lines.append(f"| {text} ({group}) | {len(chosen)} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


CODE_MODE_PROMPT = """\
You answer by writing one Python program. These functions are already defined; call them \
with keyword arguments and print what the user needs. Reply with the program in a single \
```python block and nothing else. If no function fits, print a plain answer. If a required \
value is missing, print a question for the user.

```python
{stubs}
```"""


def stub_tokens(
    cases: Sequence[ToolCallCase],
    ds: ToolCallSet,
    pool: Sequence[ToolSpec],
    sizes: Sequence[int],
    seed: int,
    chat: Any,
) -> str:
    """Prompt tokens of the same tools as native schemas and as code-mode stubs, per size.
    `chat(body) -> response JSON` posts one /api/chat body (num_predict 1: only the prompt
    is counted)."""
    lines = ["Prompt tokens, same tools as schemas and as stubs (mean over cases):\n",
             "| tools | cases | schemas | stubs | stubs / schemas |", "|---|---|---|---|---|"]  # fmt: skip
    for n in sizes:
        native, stubs = [], []
        for case in cases:
            own = ds.tools_for(case)
            tools = own if n == 0 else pad_tools(case.id, own, pool, n, seed).tools
            user = {"role": "user", "content": case.question}
            a = chat({"messages": [{"role": "system", "content": SYSTEM_PROMPT}, user],
                      "tools": [t.openai_tool() for t in tools]})  # fmt: skip
            b = chat({"messages": [{"role": "system", "content": CODE_MODE_PROMPT.format(
                stubs=render_stubs(tools))}, user]})  # fmt: skip
            if a.get("prompt_eval_count") and b.get("prompt_eval_count"):
                native.append(a["prompt_eval_count"])
                stubs.append(b["prompt_eval_count"])
        label = "the case's own" if n == 0 else str(n)
        ma, mb = _mean(native), _mean(stubs)
        ratio = f"{mb / ma:.2f}" if ma and mb else "-"
        lines.append(f"| {label} | {len(native)} | {_fmt(ma)} | {_fmt(mb)} | {ratio} |")
    return "\n".join(lines)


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
    many = parser.add_argument_group("many tools (part 2)")
    many.add_argument("--pool", default="", help="a kind: toolcall set of distractor tools")
    many.add_argument(
        "--tools", default="", help="pad every case to these tool counts (0: no tools at all)"
    )
    many.add_argument("--retrieve", type=int, default=0, help="offer the top K of the pool")
    many.add_argument(
        "--search-tool", action="store_true", help="with --retrieve: add a search_tools turn"
    )
    many.add_argument(
        "--search-prompt",
        action="store_true",
        help="with --search-tool: a system prompt that says when to search (part 1's says to "
        "answer directly when no offered tool fits)",
    )
    many.add_argument(
        "--search-k",
        type=int,
        default=0,
        help="with --search-tool: matches per search (default: as many as --retrieve); with "
        "--retrieve 0 the first turn offers search_tools alone",
    )
    many.add_argument("--twice", action="store_true", help="send each request again straight after")
    many.add_argument("--at", type=int, default=50, help="tool count for the position table")
    many.add_argument(
        "--recall", default="", help="only print recall@k for these k (needs the embedder)"
    )
    many.add_argument(
        "--stub-tokens",
        action="store_true",
        help="only count prompt tokens of schemas against code-mode stubs at --tools sizes",
    )
    args = parser.parse_args(argv)
    if args.recall or args.stub_tokens:
        print(_measure_only(args))
        return 0
    paths = [run(args)] if not args.report else args.report
    records = [
        json.loads(line)
        for path in paths
        for line in path.read_text(encoding="utf-8").splitlines()
        if line
    ]
    if args.rescore:
        pool = load_dataset(args.pool).tools if args.pool else []
        rescore(records, load_dataset(args.dataset), pool)
    plain = [r for r in records if not r.get("variant")]
    if plain:
        print(report(plain))
    if len(plain) < len(records):
        print(scaling_report(records, at=args.at))
    return 0


def _measure_only(args: argparse.Namespace) -> str:
    ds = load_dataset(args.dataset)
    pool = load_dataset(args.pool) if args.pool else None
    if not isinstance(ds, ToolCallSet) or not isinstance(pool, ToolCallSet):
        raise SystemExit("--recall and --stub-tokens need a toolcall --dataset and --pool")
    cases = ds.cases[: args.limit] if args.limit else ds.cases
    sizes = _sizes(args.tools) or [100]
    settings = get_settings()
    if args.recall:
        ks = [int(k) for k in args.recall.split(",") if k.strip()]
        return recall_table(cases, ds, pool.tools, dense_encoder(settings), max(sizes), ks,
                            args.seed)  # fmt: skip
    client = httpx.Client(base_url=settings.ollama_base_url, timeout=settings.llm_timeout_s)
    tag = settings.ollama_tag(settings.chat.name)

    def chat(body: dict[str, Any]) -> dict[str, Any]:
        body = {"model": tag, "stream": False, "think": False,
                "keep_alive": settings.ollama_keep_alive,
                "options": {"temperature": 0.0, "seed": args.seed, "num_predict": 1}, **body}  # fmt: skip
        res = client.post("/api/chat", json=body)
        return res.json() if res.is_success else {}

    return stub_tokens(cases, ds, pool.tools, sizes, args.seed, chat)


if __name__ == "__main__":
    raise SystemExit(main())
