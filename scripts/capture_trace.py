"""Capture the OpenTelemetry trace of one engine answer or one screener question, no collector
needed.

Tracing is switched on with an in-memory exporter, the run goes through the same code as
`slop ask` (or a scripted `slop screener` session), and the spans are printed as an indented
tree with durations and the attributes worth reading. `--json` also writes every span with all
of its attributes (full prompts included) for a closer look. The walkthroughs in
docs/field-guide/walkthroughs/ were written from captures like these.

    uv run python scripts/capture_trace.py chain "What is reciprocal rank fusion?"
    uv run python scripts/capture_trace.py screener --answer "First answer" --answer "Follow-up"
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

# The attributes printed in the tree. Everything else (full prompts, schemas) is in --json.
SHOWN = (
    "engine",
    "model",
    "status",
    "step",
    "llm_calls",
    "tool_calls",
    "retries",
    "flagged",
    "steps",
    "k",
    "hits",
    "chunk_ids",
    "verdicts",
    "blocked",
    "openinference.span.kind",
    "llm.model_name",
    "llm.token_count.prompt",
    "llm.token_count.completion",
    "gen_ai.request.model",
    "gen_ai.usage.input_tokens",
    "gen_ai.usage.output_tokens",
    "tool.name",
    "gen_ai.tool.name",
    "langgraph_node",
    "metadata",
)


def span_records(spans: list[Any]) -> list[dict[str, Any]]:
    """Plain dicts, ordered by start time, with times in ms from the first span's start."""
    if not spans:
        return []
    t0 = min(s.start_time for s in spans)
    out = []
    for s in sorted(spans, key=lambda s: s.start_time):
        out.append(
            {
                "id": format(s.context.span_id, "016x"),
                "parent": format(s.parent.span_id, "016x") if s.parent else None,
                "name": s.name,
                "start_ms": round((s.start_time - t0) / 1e6, 1),
                "duration_ms": round((s.end_time - s.start_time) / 1e6, 1),
                "status": s.status.status_code.name,
                "attributes": dict(s.attributes or {}),
            }
        )
    return out


def render_tree(records: list[dict[str, Any]], width: int = 160) -> str:
    """One line per span, children indented under their parent, with the shown attributes."""
    ids = {r["id"] for r in records}
    children: dict[str | None, list[dict[str, Any]]] = {}
    for r in records:
        parent = r["parent"] if r["parent"] in ids else None
        children.setdefault(parent, []).append(r)
    lines: list[str] = []

    def walk(parent: str | None, depth: int) -> None:
        for r in children.get(parent, []):
            attrs = r["attributes"]
            shown = " ".join(
                f"{k.rsplit('.', 1)[-1] if k.startswith(('llm.', 'gen_ai.')) else k}={attrs[k]}"
                for k in SHOWN
                if k in attrs and k != "metadata"
            )
            line = f"{'  ' * depth}{r['name']}  +{r['start_ms']:.0f}ms {r['duration_ms']:.0f}ms"
            if r["status"] == "ERROR":
                line += " ERROR"
            if shown:
                line += f"  {shown}"
            lines.append(line[:width])
            walk(r["id"], depth + 1)

    walk(None, 0)
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("engine", help="an engine name (chain, langgraph, ...) or 'screener'")
    parser.add_argument("question", nargs="?", default="", help="the question (engines only)")
    parser.add_argument("--answer", action="append", default=[], help="screener answers, in order")
    parser.add_argument("--topic", action="append", default=[], help="screener topic filter")
    parser.add_argument("--style", action="append", default=[], help="screener style filter")
    parser.add_argument("--json", type=Path, help="also write every span to this file")
    args = parser.parse_args(argv)

    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    from slop_academy import tracing
    from slop_academy.config import get_settings
    from slop_academy.runtime import build_runtime

    settings = get_settings()
    exporter = InMemorySpanExporter()
    tracing.configure_tracing(settings, exporter=exporter)
    summary: Any
    with build_runtime(settings) as rt:
        rt.store.require()
        if args.engine == "screener":
            from slop_academy.screener.session import run_scripted, session_options

            options = session_options(args.topic, args.style)
            result = run_scripted(rt, args.answer, questions=1, options=options)
            summary = {
                "mean_score": result.mean_score,
                "questions": [str(q) for q in result.questions],
            }
        else:
            from slop_academy.engines.base import build_engine

            if not args.question:
                parser.error("an engine run needs a question")
            res = build_engine(args.engine, rt).answer(args.question)
            summary = {
                "status": res.status,
                "steps": res.trace,
                "usage": res.usage.model_dump(),
                "verdicts": [v.model_dump() for v in res.verdicts],
                "tool_log": [t.model_dump() for t in res.tool_log],
                "answer": res.answer.model_dump() if res.answer else None,
                "error": res.error,
            }
    tracing.flush()
    records = span_records(list(exporter.get_finished_spans()))
    tracing.shutdown_tracing()
    print(render_tree(records))
    print(json.dumps(summary, indent=2, default=str))
    if args.json:
        args.json.write_text(
            json.dumps({"summary": summary, "spans": records}, indent=2, default=str),
            encoding="utf-8",
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
