"""Lab 35, part 2: how much of each multi-turn prompt the model server reuses.

Drives the turns of `evals/datasets/conversations.yaml` through Ollama's `/api/chat` one
conversation after the other, each turn carrying its retrieved excerpts and the earlier turns,
under one prompt layout per run, and writes one JSON line per model call. Then reports the
reused share, the prefill and the server-side time to first token per layout (paired by turn
against a baseline layout), checks the reuse estimate against the server log, prices the
calls as hosted providers bill cached input, and finds the turn at which compaction pays back.

    uv run python scripts/lab35_cache.py --excerpts lab35-excerpts.json --fetch
    uv run python scripts/lab35_cache.py --calibrate --out lab35-calibration.json
    uv run python scripts/lab35_cache.py --layout stable --repeat 2 --out lab35-cache-stable.jsonl
    uv run python scripts/lab35_cache.py --price evals/lab35-prices.yaml lab35-cache-*.jsonl

Every run reads the excerpts file, so all layouts send the same excerpts; `--fetch` retrieves
them once (the embedding model, not the chat model).
"""

from __future__ import annotations

import argparse
import json
import random
import re
import statistics
import time
import uuid
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

from slop_academy.config import Settings, get_settings
from slop_academy.engines.common import format_context, system_prompt
from slop_academy.evals.conversations import load_conversations
from slop_academy.evals.datasets import ToolSpec
from slop_academy.evals.prices import Price, PriceTable, load_prices
from slop_academy.evals.stats import Interval, paired_bootstrap
from slop_academy.guardrails.policy import Guardrails
from slop_academy.ollama_api import Generation, OllamaClient

LAYOUTS = ("stable", "timestamp", "tools-shuffled", "tools-sorted", "trimmed", "summarized")
# Greedy and short: the replies only have to be the same from one run to the next and long
# enough to be part of the next prompt.
OPTIONS = {"temperature": 0, "seed": 7, "num_predict": 160}
SYSTEM_EXTRA = (
    "Each question arrives with its excerpts in the same message; answer from them directly "
    "and call a tool only when the learner asks for one."
)
SUMMARY_REQUEST = (
    "Summarize the conversation so far in at most 120 words, for your own later use: the "
    "questions asked, the answers given, and the excerpt ids they relied on. Reply with the "
    "summary only."
)
KEEP_PAIRS = 1  # (question, answer) pairs a summary keeps verbatim
FIRST_RATIO = 0.3  # tokens per character before the first reply gives the real one


def _tool(name: str, description: str, **params: str) -> ToolSpec:
    return ToolSpec(
        name=name,
        description=description,
        parameters={
            "type": "object",
            "properties": {p: {"type": "string", "description": d} for p, d in params.items()},
            "required": list(params),
        },
    )


# A study agent's tools in registry order, the order `stable` sends them in.
TOOLS = [
    _tool("search_docs", "Search the course documentation for excerpts.", query="What to find."),
    _tool(
        "open_section",
        "Return the full text of one documentation section.",
        source="Document name.",
        heading="Section heading.",
    ),
    _tool("list_sources", "List the documents in the corpus, one line each."),
    _tool("save_note", "Save a study note for later review.", text="The note.", topic="Topic."),
    _tool("quiz_me", "Ask the learner a practice question on a topic.", topic="The topic."),
]


@dataclass(frozen=True)
class TurnInput:
    conversation: str
    turn: int
    question: str
    excerpts: str

    @property
    def key(self) -> str:
        return f"{self.conversation}-t{self.turn}"


@dataclass(frozen=True)
class Arm:
    """One layout with its knobs. `label` names it in the records and the report."""

    layout: str
    timestamp_at: str = "top"  # top | end | user
    trim: str = "each"  # each: drop just enough; half: drop down to half the budget
    budget: int = 3000  # estimated prompt tokens that trigger trimming or summarizing
    session: str = "conversation"  # conversation: each from scratch; all: one long session
    seed: int = 0

    @property
    def label(self) -> str:
        name = self.layout
        if self.layout == "timestamp":
            name += f"-{self.timestamp_at}"
        elif self.layout == "trimmed":
            name += f"-{self.trim}"
        if self.layout in ("trimmed", "summarized"):
            name += f"-{self.budget}"
        return name + ("-session" if self.session == "all" else "")


@dataclass
class State:
    """One session's history after the system prompt, and the running tokens-per-char ratio."""

    history: list[dict[str, Any]] = field(default_factory=list)
    ratio: float = FIRST_RATIO


# --- the layouts ------------------------------------------------------------------------------


def system_text(arm: Arm, base: str, now: str) -> str:
    if arm.layout == "timestamp" and arm.timestamp_at == "top":
        return f"Current time: {now}\n\n{base}"
    if arm.layout == "timestamp" and arm.timestamp_at == "end":
        return f"{base}\nCurrent time: {now}\n"
    return base


def tools_for(arm: Arm, call_index: int) -> list[dict[str, Any]]:
    tools = [t.openai_tool() for t in TOOLS]
    if arm.layout == "tools-shuffled":
        random.Random(arm.seed * 100_003 + call_index).shuffle(tools)
    elif arm.layout == "tools-sorted":
        tools.sort(key=lambda t: t["function"]["name"])
    return tools


def user_message(arm: Arm, turn: TurnInput, now: str) -> dict[str, Any]:
    text = f"{turn.excerpts}\n\nQuestion: {turn.question}"
    if arm.layout == "timestamp" and arm.timestamp_at == "user":
        text = f"Current time: {now}\n\n{text}"
    return {"role": "user", "content": text}


def chars_of(messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> int:
    return sum(len(m.get("content") or "") for m in messages) + len(json.dumps(tools))


def estimate(messages: list[dict[str, Any]], tools: list[dict[str, Any]], ratio: float) -> int:
    return round(chars_of(messages, tools) * ratio)


def _flat(groups: list[list[dict[str, Any]]]) -> list[dict[str, Any]]:
    return [m for g in groups for m in g]


def _pairs(history: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """The history as (question, answer) groups; a leading summary is a group of its own."""
    groups: list[list[dict[str, Any]]] = []
    for m in history:
        if m["role"] == "user" or not groups:
            groups.append([m])
        else:
            groups[-1].append(m)
    return groups


def trim(arm: Arm, state: State, system: dict, user: dict, tools: list[dict[str, Any]]) -> int:
    """Drop the oldest groups until the estimate fits; returns the estimated tokens removed."""
    before = estimate([system, *state.history, user], tools, state.ratio)
    if before <= arm.budget or not state.history:
        return 0
    target = arm.budget if arm.trim == "each" else arm.budget // 2
    groups = _pairs(state.history)
    while groups and estimate([system, *_flat(groups), user], tools, state.ratio) > target:
        groups.pop(0)
    state.history = _flat(groups)
    return before - estimate([system, *state.history, user], tools, state.ratio)


# --- the driver -------------------------------------------------------------------------------

Chat = Callable[[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]], Generation]


@dataclass(frozen=True)
class Calibration:
    """Cold prefill: `prompt_eval_ms = a + b * evaluated tokens`."""

    a: float
    b: float

    def evaluated(self, g: Generation | dict[str, Any]) -> float | None:
        ms = g["prompt_eval_ms"] if isinstance(g, dict) else g.prompt_eval_ms
        tokens = g["prompt_tokens"] if isinstance(g, dict) else g.prompt_tokens
        if ms is None or not tokens:
            return None
        return min(max((ms - self.a) / self.b, 1.0), float(tokens))


def fit(points: list[tuple[int, float]]) -> Calibration:
    """Least squares of prefill milliseconds on prompt tokens."""
    xs, ys = [p[0] for p in points], [p[1] for p in points]
    mx, my = statistics.fmean(xs), statistics.fmean(ys)
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True)) / sum(
        (x - mx) ** 2 for x in xs
    )
    return Calibration(a=my - b * mx, b=b)


def _row(
    arm: Arm,
    kind: str,
    turn: TurnInput,
    position: int,
    repeat: int,
    g: Generation,
    started: float,
    ended: float,
    calibration: Calibration | None,
    **extra: Any,
) -> dict[str, Any]:
    evaluated = calibration.evaluated(g) if calibration else None
    return {
        "label": arm.label,
        "layout": arm.layout,
        "session": arm.session,
        "repeat": repeat,
        "kind": kind,
        "conversation": turn.conversation,
        "turn": turn.turn,
        "key": turn.key,
        "position": position,
        "prompt_tokens": g.prompt_tokens,
        "output_tokens": g.output_tokens,
        "prompt_eval_ms": g.prompt_eval_ms,
        "eval_ms": g.eval_ms,
        "load_ms": g.load_ms,
        "total_ms": g.total_ms,
        "wall_ms": round((ended - started) * 1000, 1),
        "started": started,
        "ended": ended,
        "tool_calls": len(g.tool_calls),
        "est_evaluated": None if evaluated is None else round(evaluated),
        "est_reused": None if evaluated is None else round(g.prompt_tokens - evaluated),
        **extra,
    }


def sessions(arm: Arm, conversations: list[list[TurnInput]]) -> list[list[TurnInput]]:
    if arm.session == "all":
        return [[t for c in conversations for t in c]]
    return conversations


def drive(
    arm: Arm,
    conversations: list[list[TurnInput]],
    chat: Chat,
    base_system: str,
    *,
    repeat: int = 0,
    calibration: Calibration | None = None,
    clock: Callable[[], str] = lambda: datetime.now().isoformat(timespec="seconds"),
    timer: Callable[[], float] = time.time,
) -> Iterator[dict[str, Any]]:
    """Run one layout over every session once; yields one record per model call, the
    summarizer's calls included (kind "summarize")."""
    calls = 0
    for session in sessions(arm, conversations):
        state = State()
        for position, turn in enumerate(session, 1):
            now = clock()
            system = {"role": "system", "content": system_text(arm, base_system, now)}
            tools = tools_for(arm, calls)
            user = user_message(arm, turn, now)
            removed = 0
            if arm.layout == "trimmed":
                removed = trim(arm, state, system, user, tools)
            elif arm.layout == "summarized":
                before = estimate([system, *state.history, user], tools, state.ratio)
                groups = _pairs(state.history)
                if before > arm.budget and len(groups) > KEEP_PAIRS:
                    request = [system, *state.history, {"role": "user", "content": SUMMARY_REQUEST}]
                    started = timer()
                    g = chat(request, tools, OPTIONS)
                    ended = timer()
                    calls += 1
                    yield _row(
                        arm, "summarize", turn, position, repeat, g, started, ended, calibration
                    )
                    summary = {
                        "role": "user",
                        "content": f"Summary of the conversation so far:\n{g.text}",
                    }
                    state.history = [summary, *_flat(groups[-KEEP_PAIRS:])]
                    removed = before - estimate([system, *state.history, user], tools, state.ratio)
            messages = [system, *state.history, user]
            started = timer()
            g = chat(messages, tools, OPTIONS)
            ended = timer()
            calls += 1
            if g.prompt_tokens:
                state.ratio = g.prompt_tokens / chars_of(messages, tools)
            yield _row(
                arm,
                "turn",
                turn,
                position,
                repeat,
                g,
                started,
                ended,
                calibration,
                compacted=removed > 0,
                removed_est=removed,
            )
            reply: dict[str, Any] = {"role": "assistant", "content": g.text}
            if g.tool_calls:
                reply["tool_calls"] = list(g.tool_calls)
            state.history += [user, reply]


def calibrate(
    chat: Chat, base_system: str, pool: list[str], lengths=(0, 1, 2, 3, 4, 5), reps: int = 2
) -> dict[str, Any]:
    """Cold prompts of several lengths: a random first line leaves nothing to reuse."""
    points = []
    for _ in range(reps):
        for k in lengths:
            system = {"role": "system", "content": f"Request {uuid.uuid4().hex}\n\n{base_system}"}
            user = {"role": "user", "content": "\n\n".join(pool[:k]) + "\n\nQuestion: ok?"}
            g = chat(
                [system, user], [t.openai_tool() for t in TOOLS], {**OPTIONS, "num_predict": 1}
            )
            points.append((g.prompt_tokens, g.prompt_eval_ms))
    c = fit(points)
    return {"a": c.a, "b": c.b, "points": points}


# --- the server log ---------------------------------------------------------------------------

_LOG = re.compile(r"^(?P<ts>\d+\.\d+) .*?task (?P<task>\d+) \| (?P<rest>.*)$")
_NEW = re.compile(r"new prompt, .*task\.n_tokens = (\d+)")
_CACHED = re.compile(r"cached n_tokens = (\d+)")
_EVAL = re.compile(r"prompt eval time = +([\d.]+) ms / +(\d+) tokens")


def parse_journal(text: str) -> list[dict[str, Any]]:
    """llama-server's per-request lines (journalctl -o short-unix) as one record per prompt."""
    records: list[dict[str, Any]] = []
    open_by_task: dict[str, dict[str, Any]] = {}
    for line in text.splitlines():
        m = _LOG.match(line)
        if not m:
            continue
        rest, task = m["rest"], m["task"]
        if new := _NEW.search(rest):
            rec = {"ts": float(m["ts"]), "n_tokens": int(new[1]), "cached": None, "evaluated": None}
            records.append(rec)
            open_by_task[task] = rec
        elif (cached := _CACHED.search(rest)) and task in open_by_task:
            # Printed again after every batch of the prefill: the first one is the reuse.
            if open_by_task[task]["cached"] is None:
                open_by_task[task]["cached"] = int(cached[1])
        elif (ev := _EVAL.search(rest)) and task in open_by_task:
            open_by_task[task]["evaluated"] = int(ev[2])
            open_by_task[task]["eval_ms"] = float(ev[1])
    return records


def attach_log(rows: list[dict[str, Any]], records: list[dict[str, Any]]) -> int:
    """Give each row the server's cached count of the request it made (matched by time and
    prompt length); returns how many rows matched."""
    used: set[int] = set()
    matched = 0
    for row in sorted(rows, key=lambda r: r["started"]):
        for i, rec in enumerate(records):
            if i in used or not row["started"] - 1 <= rec["ts"] <= row["ended"] + 1:
                continue
            if rec["n_tokens"] == row["prompt_tokens"] and rec["cached"] is not None:
                used.add(i)
                row["log_cached"], row["log_evaluated"] = rec["cached"], rec["evaluated"]
                matched += 1
                break
    return matched


# --- pricing ----------------------------------------------------------------------------------


@dataclass(frozen=True)
class Billed:
    uncached: int
    write: int
    read: int
    output: int


def reused_of(row: dict[str, Any]) -> int:
    """The server's count when the log matched, else the estimate, else nothing."""
    if row.get("log_cached") is not None:
        return row["log_cached"]
    return row.get("est_reused") or 0


def bill(
    prompt: int, reused: int, output: int, prev_prompt: int, minimum: int, rule: str
) -> Billed:
    """One request as a hosted provider bills it, given what the local server reused.

    The hosted cache holds earlier prompts, not replies, so at most the previous prompt is
    read back. `rule` "whole" (one breakpoint at the end of each prompt, as Anthropic's
    automatic caching places it) reads only when the whole previous prompt is still a prefix;
    "blocks" (OpenAI) reads the shared prefix in 128-token steps. Nothing shorter than
    `minimum` is read or written. Input that is not read is written when the prompt reaches
    the minimum (billed at the write rate, which equals the base rate where writes are free),
    and billed as uncached otherwise."""
    shared = min(reused, prev_prompt)
    if rule == "whole":
        read = prev_prompt if prev_prompt and reused >= prev_prompt else 0
    else:
        read = shared // 128 * 128
    if read < minimum:
        read = 0
    rest = prompt - read
    if prompt >= minimum:
        return Billed(uncached=0, write=rest, read=read, output=output)
    return Billed(uncached=rest, write=0, read=read, output=output)


def cost(b: Billed, price: Price, cached: bool = True) -> float:
    """Money for one billed request; `cached=False` bills every input token at the base rate."""
    if not cached:
        return ((b.uncached + b.write + b.read) * price.input + b.output * price.output) / 1e6
    write = price.cache_write if price.cache_write is not None else price.input
    read = price.cache_read if price.cache_read is not None else price.input
    return (
        b.uncached * price.input + b.write * write + b.read * read + b.output * price.output
    ) / 1e6


def payback_turns(one_off: float, saving_per_turn: float) -> float | None:
    """Turns after the compaction until its one-off cost is earned back; None if never."""
    if saving_per_turn <= 0:
        return None
    return max(one_off, 0.0) / saving_per_turn


def compaction_one_off(written: int, removed: int, summary: float, price: Price) -> float:
    """What compacting costs once on the turn after it, against not compacting: the rewritten
    prompt (`written` tokens at the write rate) plus the summarizer, minus the cache read of
    the longer prompt the turn would have sent otherwise."""
    write = price.cache_write if price.cache_write is not None else price.input
    read = price.cache_read if price.cache_read is not None else price.input
    return summary + (written * write - (written + removed) * read) / 1e6


# --- the report -------------------------------------------------------------------------------


def load_rows(paths: list[Path]) -> list[dict[str, Any]]:
    return [json.loads(line) for p in paths for line in p.read_text().splitlines() if line]


def _by_key(rows: list[dict[str, Any]], value: Callable[[dict], float | None]) -> dict:
    out: dict[str, list[float]] = {}
    for r in rows:
        v = value(r)
        if v is not None:
            out.setdefault(r["key"], []).append(v)
    return {k: statistics.fmean(v) for k, v in out.items()}


def _ttft(r: dict) -> float | None:
    return None if r["total_ms"] is None else r["total_ms"] - (r["eval_ms"] or 0)


def _share(r: dict) -> float | None:
    if r["position"] < 2:
        return None
    return reused_of(r) / r["prompt_tokens"] if r["prompt_tokens"] else None


def _fmt(iv: Interval | None, digits: int = 1) -> str:
    if iv is None:
        return "-"
    return f"{iv.mean:+.{digits}f} [{iv.lo:+.{digits}f}, {iv.hi:+.{digits}f}]"


def layout_table(rows: list[dict[str, Any]], baseline: str) -> list[dict[str, Any]]:
    turns = [r for r in rows if r["kind"] == "turn"]
    labels = list(dict.fromkeys(r["label"] for r in turns))
    base = [r for r in turns if r["label"] == baseline]
    out = []
    for label in labels:
        mine = [r for r in turns if r["label"] == label]
        later = [r for r in mine if r["position"] >= 2]
        entry: dict[str, Any] = {
            "label": label,
            "turns": len(mine),
            "reused_share": statistics.fmean(s for r in later if (s := _share(r)) is not None)
            if later
            else None,
            "prompt_eval_ms": statistics.fmean(r["prompt_eval_ms"] for r in later),
            "ttft_ms": statistics.fmean(_ttft(r) for r in later),
            "prompt_tokens": statistics.fmean(r["prompt_tokens"] for r in later),
            "summaries": sum(r["kind"] == "summarize" and r["label"] == label for r in rows),
            "compactions": sum(bool(r.get("compacted")) for r in mine),
        }
        checked = [
            r for r in mine if r.get("log_cached") is not None and r["est_reused"] is not None
        ]
        if checked:
            errors = [r["est_reused"] - r["log_cached"] for r in checked]
            entry["est_error_tokens"] = {
                "n": len(errors),
                "mean": statistics.fmean(errors),
                "mean_abs": statistics.fmean(abs(e) for e in errors),
            }
        if base and label != baseline and mine[0]["session"] == base[0]["session"]:
            for name, value in (
                ("reused_share", _share),
                ("prompt_eval_ms", lambda r: r["prompt_eval_ms"] if r["position"] >= 2 else None),
                ("ttft_ms", lambda r: _ttft(r) if r["position"] >= 2 else None),
            ):
                entry[f"delta_{name}"] = paired_bootstrap(
                    _by_key(base, value), _by_key(mine, value)
                )
        out.append(entry)
    return out


def price_rows(
    rows: list[dict[str, Any]], table: PriceTable, minimums: dict[str, int]
) -> dict[str, dict[str, Any]]:
    """Per label and hosted model: mean cost per conversation with and without caching, and
    each compaction's payback turn."""
    out: dict[str, dict[str, Any]] = {}
    for model, price in table.models.items():
        if model.endswith(":*"):
            continue
        rule = "whole" if model.startswith("anthropic:") else "blocks"
        minimum = minimums.get(model, 1024)
        for label in dict.fromkeys(r["label"] for r in rows):
            mine = [r for r in rows if r["label"] == label]
            per_session: dict[tuple, list[dict]] = {}
            for r in mine:
                sid = (r["repeat"], r["conversation"] if r["session"] == "conversation" else "all")
                per_session.setdefault(sid, []).append(r)
            with_cache = without = 0.0
            paybacks = []
            for calls in per_session.values():
                prev = 0
                billed = []
                for r in calls:
                    b = bill(
                        r["prompt_tokens"],
                        reused_of(r),
                        r["output_tokens"] or 0,
                        prev,
                        minimum,
                        rule,
                    )
                    billed.append(b)
                    with_cache += cost(b, price)
                    without += cost(b, price, cached=False)
                    prev = r["prompt_tokens"]
                for i, r in enumerate(calls):
                    if r["kind"] != "turn" or not r.get("compacted"):
                        continue
                    summary = (
                        cost(billed[i - 1], price)
                        if i and calls[i - 1]["kind"] == "summarize"
                        else 0.0
                    )
                    b = billed[i]
                    removed = r["removed_est"]
                    one_off = compaction_one_off(b.write + b.uncached, removed, summary, price)
                    read = price.cache_read if price.cache_read is not None else price.input
                    turns = payback_turns(one_off, removed * read / 1e6)
                    left = sum(1 for c in calls[i + 1 :] if c["kind"] == "turn")
                    paybacks.append(
                        {
                            "key": r["key"],
                            "removed": removed,
                            "one_off": one_off,
                            "payback_turns": turns,
                            "turns_left": left,
                        }
                    )
            n_conv = len({(r["repeat"], r["conversation"]) for r in mine})
            out.setdefault(label, {})[model] = {
                "per_conversation_cached": with_cache / n_conv,
                "per_conversation_uncached": without / n_conv,
                "paybacks": paybacks,
            }
    return out


def reestimate(rows: list[dict[str, Any]], calibration: Calibration) -> None:
    """Recompute every row's reuse estimate with another calibration."""
    for r in rows:
        e = calibration.evaluated(r)
        r["est_evaluated"] = None if e is None else round(e)
        r["est_reused"] = None if e is None else round(r["prompt_tokens"] - e)


def report(args: argparse.Namespace) -> None:
    rows = load_rows(args.files)
    if args.fit_max:
        points = json.loads(args.calibration.read_text())["points"]
        refit = fit([p for p in points if p[0] <= args.fit_max])
        print(f"refit up to {args.fit_max} tokens: prefill_ms = {refit.a:.1f} + {refit.b:.4f} x")
        reestimate(rows, refit)
    if args.log:
        matched = attach_log(rows, parse_journal(args.log.read_text()))
        print(f"server log: {matched} of {len(rows)} calls matched")
    for entry in layout_table(rows, args.baseline):
        print(
            json.dumps(
                {
                    k: (
                        _fmt(v, 3 if "share" in k else 1)
                        if isinstance(v, Interval) or (k.startswith("delta") and v is None)
                        else v
                    )
                    for k, v in entry.items()
                },
                default=str,
            )
        )
    if args.price:
        raw = yaml.safe_load(args.price.read_text())
        priced = price_rows(rows, load_prices(args.price), raw.get("cache_minimum", {}))
        for label, models in priced.items():
            for model, p in models.items():
                paid = [x["payback_turns"] for x in p["paybacks"]]
                inside = sum(
                    1
                    for x in p["paybacks"]
                    if x["payback_turns"] is not None and x["payback_turns"] <= x["turns_left"]
                )
                line = {
                    "label": label,
                    "model": model,
                    "cached": round(p["per_conversation_cached"], 6),
                    "uncached": round(p["per_conversation_uncached"], 6),
                }
                if paid:
                    known = [t for t in paid if t is not None]
                    line["payback_turns_median"] = (
                        round(statistics.median(known), 1) if known else None
                    )
                    line["compactions"] = len(paid)
                    line["paid_back_inside_session"] = inside
                print(json.dumps(line))
    if args.summary:
        args.summary.write_text(json.dumps({"rows": len(rows)}) + "\n")


# --- wiring -----------------------------------------------------------------------------------


def turn_inputs(excerpts: dict[str, str]) -> list[list[TurnInput]]:
    convs = load_conversations().conversations()
    return [
        [TurnInput(c.conversation, c.turn, c.question, excerpts[c.id]) for c in turns]
        for turns in convs.values()
    ]


def fetch_excerpts(settings: Settings, path: Path) -> None:
    from slop_academy.runtime import build_runtime

    with build_runtime(settings) as rt:
        out = {
            c.id: format_context(rt.retriever.search(c.standalone))
            for c in load_conversations().cases
        }
    path.write_text(json.dumps(out, indent=1) + "\n")


def ollama_chat(settings: Settings) -> tuple[OllamaClient, str, Chat]:
    client = OllamaClient(settings.ollama_base_url, timeout=300)
    tag = settings.ollama_tag(settings.chat.name)

    def chat(messages, tools, options):
        return client.chat_once(tag, messages, tools=tools, options=options)

    return client, tag, chat


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("files", nargs="*", type=Path, help="records to report on")
    ap.add_argument("--layout", choices=LAYOUTS)
    ap.add_argument("--timestamp-at", choices=("top", "end", "user"), default="top")
    ap.add_argument("--trim", choices=("each", "half"), default="each")
    ap.add_argument("--budget", type=int, default=3000)
    ap.add_argument("--session", choices=("conversation", "all"), default="conversation")
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--excerpts", type=Path, default=Path("lab35-excerpts.json"))
    ap.add_argument("--fetch", action="store_true", help="retrieve the excerpts first")
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--calibration", type=Path, default=Path("lab35-calibration.json"))
    ap.add_argument("--price", type=Path, help="a price table with cache rates")
    ap.add_argument("--log", type=Path, help="journalctl -u ollama -o short-unix output")
    ap.add_argument("--baseline", default="stable")
    ap.add_argument("--fit-max", type=int, help="refit the calibration on prompts up to N tokens")
    ap.add_argument("--summary", type=Path)
    args = ap.parse_args(argv)
    settings = get_settings()
    if args.fetch:
        fetch_excerpts(settings, args.excerpts)
    if args.files:
        report(args)
        return
    if not (args.calibrate or args.layout):
        return
    excerpts = json.loads(args.excerpts.read_text())
    client, tag, chat = ollama_chat(settings)
    base = f"{system_prompt(Guardrails.from_settings(settings), settings)}\n{SYSTEM_EXTRA}\n"
    if args.calibrate:
        result = calibrate(chat, base, list(excerpts.values()))
        (args.out or args.calibration).write_text(json.dumps(result) + "\n")
        print(f"prefill_ms = {result['a']:.1f} + {result['b']:.4f} x tokens")
        return
    cal = json.loads(args.calibration.read_text()) if args.calibration.exists() else None
    calibration = Calibration(cal["a"], cal["b"]) if cal else None
    arm = Arm(args.layout, args.timestamp_at, args.trim, args.budget, args.session)
    out = args.out or Path(f"lab35-cache-{arm.label}.jsonl")
    with out.open("w") as fh:
        for repeat in range(args.repeat):
            client.unload(tag)  # an empty cache, in the slot and in host memory
            for row in drive(
                arm, turn_inputs(excerpts), chat, base, repeat=repeat, calibration=calibration
            ):
                fh.write(json.dumps(row) + "\n")
                fh.flush()


if __name__ == "__main__":
    main()
