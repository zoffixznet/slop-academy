"""Grade the held-out ladder with several graders, several times each (lab 46).

Lab 29's harness with the grader as a parameter: every grader named with `--grader` grades
every (held-out question, rung) `--repeats` times through `grade_answer()`, and each grade
is one JSONL line (score, covered and missed points, model calls, dropped citations,
latency). A grade that never matches the schema after every retry is a line with a null score
and the error: a measured failure of that grader, not something to retry on resume.
`scripts/lab46_stats.py` turns the file into the comparison table.

    uv run python scripts/lab46_measure.py --grader ollama:slop-qwen3-4b-instruct \\
        --grader ollama:slop-qwen3-1.7b-base --grader ollama:slop-grader-1.7b --repeats 3

Graders run one after another, and an Ollama grader is unloaded before the next one loads,
so one model is resident at a time. Lines already on file are skipped, so a stopped run
resumes, and a higher `--repeats` on an existing file grades only the missing repeats.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from slop_academy.config import ModelSpec, get_settings
from slop_academy.llm import langchain_chat_model
from slop_academy.ollama_api import OllamaClient
from slop_academy.screener import distill
from slop_academy.screener.graph import ScreenerGenerationError, grade_answer


def _parse(argv: Sequence[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--grader", action="append", required=True, help="provider:model (repeatable)")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--turns", type=Path, default=None, help="default: DATA_DIR/lab46/turns.jsonl")
    p.add_argument("--heldout", type=Path, default=None, help="default: next to --turns")
    p.add_argument("--out", type=Path, default=None, help="default: next to --turns, measure.jsonl")
    p.add_argument("--limit", type=int, default=0, help="stop after this many new grades (0: all)")
    p.add_argument(
        "--import-grades",
        type=Path,
        default=None,
        help="an export file whose held-out rows become repeat 1 of --import-as",
    )
    p.add_argument("--import-as", default=None, help="the grader that produced --import-grades")
    return p.parse_args(argv)


def _import_rows(path: Path, grader: str, heldout: set[str]) -> list[dict[str, Any]]:
    """The export's held-out rows as measurement rows: the same `grade_answer()` call with
    the same settings, graded once, so they are that grader's first repeat."""
    rows = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            if r["question_id"] not in heldout or r["rung"] not in distill.RUNGS:
                continue
            grade = json.loads(r["completion"][0]["content"])
            rows.append(
                {
                    "grader": grader,
                    "question_id": r["question_id"],
                    "rung": r["rung"],
                    "repeat": 1,
                    "score": grade["score"],
                    "covered": list(grade["covered"]),
                    "missed": list(grade["missed"]),
                    "llm_calls": r["llm_calls"],
                    "dropped_citations": r["dropped_citations"],
                    "latency_s": r.get("latency_s"),
                    "topic": r["topic"],
                    "style": r["style"],
                    "difficulty": r["difficulty"],
                }
            )
    return rows


def main(argv: Sequence[str] | None = None, *, chats: dict[str, Any] | None = None) -> int:
    args = _parse(argv)
    settings = get_settings()
    turns_path = args.turns or settings.data_path / "lab46" / "turns.jsonl"
    heldout_path = args.heldout or turns_path.with_name("heldout.txt")
    out = args.out or turns_path.with_name("measure.jsonl")
    heldout = set(distill.read_ids(heldout_path.read_text(encoding="utf-8")))
    with turns_path.open(encoding="utf-8") as fh:
        turns = [distill.Turn.from_dict(json.loads(line)) for line in fh if line.strip()]
    turns = [t for t in turns if t.question_id in heldout and set(distill.RUNGS) <= set(t.answers)]
    done: set[tuple[str, str, str, int]] = set()
    if out.exists():
        with out.open(encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    r = json.loads(line)
                    done.add((r["grader"], r["question_id"], r["rung"], r["repeat"]))
    print(f"{len(turns)} held-out questions, {len(done)} grades on file")
    budget = args.limit or None
    client = OllamaClient(settings.ollama_base_url)
    with out.open("a", encoding="utf-8") as fh:
        if args.import_grades and args.import_as:
            imported = [
                r
                for r in _import_rows(args.import_grades, args.import_as, heldout)
                if (r["grader"], r["question_id"], r["rung"], r["repeat"]) not in done
            ]
            for r in imported:
                fh.write(json.dumps(r) + "\n")
                done.add((r["grader"], r["question_id"], r["rung"], r["repeat"]))
            print(f"{len(imported)} grades imported from {args.import_grades} as {args.import_as}")
        for grader in args.grader:
            spec = ModelSpec(grader)
            todo = [
                (rep, t, rung)
                for rep in range(1, args.repeats + 1)
                for t in turns
                for rung in distill.RUNGS
                if (grader, t.question_id, rung, rep) not in done
            ]
            if budget is not None:
                todo = todo[:budget]
            print(f"{grader}: {len(todo)} grades to do")
            if not todo:
                continue
            chat = (chats or {}).get(grader) or langchain_chat_model(spec, settings)
            started = time.monotonic()
            for i, (rep, turn, rung) in enumerate(todo, start=1):
                t0 = time.monotonic()
                meta = {"topic": turn.topic, "style": turn.style, "difficulty": turn.difficulty}
                try:
                    outcome = grade_answer(
                        chat,
                        turn.question,
                        turn.retrieved,
                        turn.answers[rung],
                        max_retries=settings.output_retries,
                        **meta,
                    )
                except ScreenerGenerationError as exc:
                    # No schema-valid grade after every retry: the grader's failure, recorded
                    # as a measured outcome (not retried on resume) and left out of agreement.
                    graded: dict[str, Any] = {
                        "score": None,
                        "covered": [],
                        "missed": [],
                        "llm_calls": settings.output_retries + 1,
                        "dropped_citations": 0,
                        "error": str(exc)[:500],
                    }
                else:
                    graded = {
                        "score": outcome.grade.score,
                        "covered": list(outcome.grade.covered),
                        "missed": list(outcome.grade.missed),
                        "llm_calls": outcome.llm_calls,
                        "dropped_citations": outcome.dropped_citations,
                    }
                row = {
                    "grader": grader,
                    "question_id": turn.question_id,
                    "rung": rung,
                    "repeat": rep,
                    **graded,
                    "latency_s": round(time.monotonic() - t0, 2),
                    **meta,
                }
                fh.write(json.dumps(row) + "\n")
                fh.flush()
                if i % 20 == 0 or i == len(todo):
                    rate = (time.monotonic() - started) / i
                    print(
                        f"  {grader}: {i}/{len(todo)}, {rate:.1f} s per grade, "
                        f"about {rate * (len(todo) - i) / 60:.0f} min left",
                        file=sys.stderr,
                    )
            if budget is not None:
                budget -= len(todo)
            if spec.provider == "ollama" and not chats:
                client.unload(settings.ollama_tag(spec.name))
            if budget is not None and budget <= 0:
                break
    print(f"grades -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
