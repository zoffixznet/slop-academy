"""The comparison table for lab 46: every grader in a measurement file against the reference
grader, with intervals over held-out questions.

    uv run python scripts/lab46_stats.py data/lab46/measure.jsonl \\
        --reference ollama:slop-qwen3-4b-instruct \\
        --base ollama:slop-qwen3-1.7b-base --tuned ollama:slop-grader-1.7b \\
        --grades data/lab46/grades.jsonl

The reference's own column is its test-retest agreement, the ceiling for any grader trained
on its grades. `--base` and `--tuned` add the per-question paired difference in absolute score
error (tuned minus base; negative means the tuned grader is closer to the reference) with a
paired bootstrap over questions. `--grades` summarises the training set the rows came from.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from slop_academy.evals.stats import paired_bootstrap, verdict
from slop_academy.screener import distill


def _parse(argv: Sequence[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("measure", type=Path, help="measurement JSONL from scripts/lab46_measure.py")
    p.add_argument("--reference", required=True, help="the grader the others are compared with")
    p.add_argument("--base", default=None, help="the untuned small model's grader spec")
    p.add_argument("--tuned", default=None, help="the fine-tuned grader spec")
    p.add_argument("--turns", type=Path, default=None, help="default: next to the measurement file")
    p.add_argument("--grades", type=Path, default=None, help="the training rows, for their summary")
    p.add_argument("--resamples", type=int, default=2000)
    p.add_argument("--json", type=Path, default=None, help="also write the numbers as JSON")
    return p.parse_args(argv)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _interval(iv) -> dict[str, float] | None:
    return None if iv is None else {"mean": iv.mean, "lo": iv.lo, "hi": iv.hi, "n": iv.n}


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse(argv)
    rows = _read_jsonl(args.measure)
    turns_path = args.turns or args.measure.with_name("turns.jsonl")
    sizes = (
        {t["question_id"]: len(t["question"]["rubric"]) for t in _read_jsonl(turns_path)}
        if turns_path.exists()
        else {}
    )
    graders = [args.reference] + [
        g for g in dict.fromkeys(r["grader"] for r in rows) if g != args.reference
    ]
    reports = [
        distill.grader_report(rows, g, args.reference, sizes, resamples=args.resamples)
        for g in graders
    ]
    out: dict[str, Any] = {"reference": args.reference, "graders": {}}
    if args.grades:
        grades = _read_jsonl(args.grades)
        train = [r for r in grades if not r["heldout"]]
        held = [r for r in grades if r["heldout"]]
        print("## Training set\n")
        print(f"- {len(grades)} graded rows: {len(train)} training, {len(held)} held out")
        print(
            f"- training questions: {len({r['question_id'] for r in train})}, "
            f"held-out questions: {len({r['question_id'] for r in held})}"
        )
        print(f"- scores, training: {distill.score_counts(train)}")
        print(f"- scores, held out: {distill.score_counts(held)}")
        calls = sum(r["llm_calls"] for r in grades) / len(grades)
        lat = [r["latency_s"] for r in grades if r.get("latency_s") is not None]
        print(
            f"- teacher: {calls:.2f} model calls per grade"
            + (f", {sum(lat) / len(lat):.1f} s per grade" if lat else "")
        )
        by_rung: dict[str, list[int]] = {}
        for r in train:
            by_rung.setdefault(r["rung"], []).append(r["score"])
        print(
            "- mean teacher score per rung, training: "
            + ", ".join(f"{k} {sum(v) / len(v):.2f}" for k, v in by_rung.items())
        )
        print()
        out["training"] = {
            "rows": len(grades),
            "train": len(train),
            "heldout": len(held),
            "scores_train": distill.score_counts(train),
            "scores_heldout": distill.score_counts(held),
        }
    print("## Held-out comparison\n")
    print(distill.report_table(reports, args.reference))
    print()
    print("Mean score per rung:\n")
    print(distill.rung_table(reports))
    for r in reports:
        out["graders"][r.grader] = {
            k: (_interval(v) if hasattr(v, "lo") else v)
            for k, v in vars(r).items()
            if k not in ("abs_error_by_question",)
        }
    if args.base and args.tuned:
        base = next((r for r in reports if r.grader == args.base), None)
        tuned = next((r for r in reports if r.grader == args.tuned), None)
        if base and tuned:
            delta = paired_bootstrap(
                base.abs_error_by_question, tuned.abs_error_by_question, resamples=args.resamples
            )
            print(
                f"\nAbsolute score error, tuned minus base, paired over "
                f"{delta.n if delta else 0} questions: {delta}; "
                f"{verdict(delta, higher_is_better=False, label='tuned')}"
            )
            out["abs_error_delta"] = _interval(delta)
    if args.json:
        args.json.write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
