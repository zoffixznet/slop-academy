"""Citation numbers for stored eval runs, re-read from their rows: how many quotes pass only
because of the normalisation, how many answers lost a citation to the output guard, the share
of answer sentences that cite anything (attributed), and the share whose cited text alone
supports them (span_supported, from a judge that is shown each sentence next to its cited
spans and nothing else).

Span-cited runs store each citation's span id, its text and the sentence that cited it.
Quote-cited runs store quotes only, so each quote is attached to the answer sentence it
shares the most words with (`spans.sentence_citations`) and judged the same way.

    uv run python scripts/span_support.py <run-a> <run-b> [<run-c> ...]
    uv run python scripts/span_support.py <run-a> <run-b> --verdicts verdicts.jsonl
    uv run python scripts/span_support.py <run> --no-judge

With more than one run over the same cases, it also prints each later run's paired difference
from the first (B minus A) with a 95% bootstrap interval. `--verdicts` writes every judged sentence with its cited text and the
verdict, for checking the judge by hand. Opening the index (for the strict quote check) and
the judge both need the vector store and the model: run it under the same lock as an eval.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any

from slop_academy.citations import quote_in_chunk
from slop_academy.config import get_settings
from slop_academy.evals.stats import bootstrap_mean, paired_bootstrap, verdict
from slop_academy.schemas import Answer, Citation, EngineResult
from slop_academy.services import load_eval_run
from slop_academy.spans import sentence_citations


def rows_of(name: str, engine: str | None) -> list[dict[str, Any]]:
    _kind, results = load_eval_run(get_settings(), name)
    for res in results:
        if engine is None or res.get("engine") == engine:
            return res["cases"]
    raise SystemExit(f"{name}: no results for engine {engine!r}")


def answer_of(row: dict[str, Any]) -> Answer:
    citations = [
        Citation(
            chunk_id=q["chunk_id"],
            quote=q.get("quote", ""),
            span=q.get("span"),
            sentence=q.get("sentence"),
        )
        for q in row.get("quotes", [])
    ]
    return Answer(
        answer=row.get("answer") or "",
        citations=citations,
        refused=False,
        sentences=row.get("sentences"),
    )


def removed_or_rejected(row: dict[str, Any]) -> bool:
    """The output guard removed a quote (warn) or rejected the citations (block)."""
    return any(f.startswith("output/citations:") for f in row.get("flagged", []))


def quote_checks(rows: list[dict[str, Any]], chunk_text: dict[str, str]) -> tuple[int, int, int]:
    """(quotes kept by the guard, of them found verbatim, of them found only after
    normalisation)."""
    kept = strict = loose = 0
    for row in rows:
        for q in row.get("quotes", []):
            text = chunk_text.get(q["chunk_id"])
            if not q.get("quote") or text is None:
                continue
            kept += 1
            if q["quote"] in text:
                strict += 1
            elif quote_in_chunk(q["quote"], text):
                loose += 1
    return kept, strict, loose


def attributed(answer: Answer) -> float | None:
    pairs = sentence_citations(answer)
    if not pairs:
        return None
    return sum(1 for _, cites in pairs if any(c.quote for c in cites)) / len(pairs)


async def judge_rows(judge, rows, sink, run: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for row in rows:
        result = EngineResult(
            engine="stored", question=row["question"], status="answered", answer=answer_of(row)
        )
        score, supported = await judge.judge(result)
        if score is None:
            continue
        out[row["id"]] = float(score.value)
        if sink is not None:
            for n, (sentence, cites) in enumerate(sentence_citations(result.answer), start=1):
                texts = list(dict.fromkeys(c.quote for c in cites if c.quote))
                sink.write(
                    json.dumps(
                        {
                            "run": run,
                            "case": row["id"],
                            "n": n,
                            "sentence": sentence,
                            "cited": texts,
                            "supported": n in supported if texts else None,
                        }
                    )
                    + "\n"
                )
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("runs", nargs="+", help="run names from `slop eval list`, control first")
    ap.add_argument("--engine", help="the engine's results, for a compare run")
    ap.add_argument("--no-judge", action="store_true", help="skip the support judge")
    ap.add_argument("--verdicts", type=Path, help="write each judged sentence here (JSONL)")
    args = ap.parse_args(argv)

    from slop_academy.runtime import build_runtime

    settings = get_settings()
    rt = build_runtime(settings)
    judge = None
    if not args.no_judge:
        from slop_academy.evals.judge import SpanSupportJudge
        from slop_academy.llm import pydantic_ai_model

        judge = SpanSupportJudge(model=pydantic_ai_model(settings.judge, settings))
    sink = args.verdicts.open("w") if args.verdicts else None
    # One loop for every run: the judge's model client outlives a single asyncio.run().
    loop = asyncio.new_event_loop()

    per_run: list[dict[str, dict[str, float]]] = []
    for name in args.runs:
        rows = rows_of(name, args.engine)
        answered = [r for r in rows if r["status"] == "answered" and r.get("answer")]
        ids = sorted({q["chunk_id"] for r in answered for q in r.get("quotes", [])})
        chunk_text = {c.id: c.text for c in rt.store.get_chunks(ids)}
        kept, strict, loose = quote_checks(answered, chunk_text)
        metrics: dict[str, dict[str, float]] = {
            "removed_or_rejected": {
                r["id"]: float(removed_or_rejected(r)) for r in rows if r["status"] != "crashed"
            },
            "attributed": {},
        }
        for r in answered:
            a = attributed(answer_of(r))
            if a is not None:
                metrics["attributed"][r["id"]] = a
        if judge is not None:
            metrics["span_supported"] = loop.run_until_complete(
                judge_rows(judge, answered, sink, name)
            )
        print(f"\n{name}: {len(rows)} cases, {len(answered)} answered")
        print(
            f"  quotes kept by the guard: {kept}; verbatim {strict}; "
            f"only after normalisation {loose}"
        )
        for metric, values in metrics.items():
            print(f"  {metric}: {bootstrap_mean(list(values.values()))} (n={len(values)})")
        per_run.append(metrics)

    a = per_run[0]
    for name, b in zip(args.runs[1:], per_run[1:], strict=True):
        print(f"\n{name} minus {args.runs[0]}, paired over shared cases:")
        for metric in a:
            if metric not in b:
                continue
            delta = paired_bootstrap(a[metric], b[metric])
            better = metric != "removed_or_rejected"
            print(f"  {metric}: {delta} (n={delta.n if delta else 0}), {verdict(delta, better)}")
    if sink is not None:
        sink.close()
    loop.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
