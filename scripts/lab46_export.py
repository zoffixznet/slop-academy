"""Build the training set for a fine-tuned screener grader (lab 46).

Every bank question becomes five answers of known quality (the answer ladder in
`screener/distill.py`); recorded sessions add the answers typed in them. Each answer is graded
by the configured grader (`SLOP_GRADER_MODEL`, the chat model by default) with `grade_answer()`,
and the prompt it was sent plus the tidied grade it returned become one prompt-completion
row. Held-out question ids are drawn first and written to a file, so the training script, the
measurement and the statistics all read the same split.

    uv run python scripts/lab46_export.py --out data/lab46/grades.jsonl --heldout data/lab46/heldout.txt
    uv run python scripts/lab46_export.py --session SESSION_ID --session OTHER_ID
    uv run python scripts/lab46_export.py --limit 200    # another chunk; rows already graded are skipped

Three files next to each other: the held-out ids (written once), the turns (one line per
question: its documents and answers, so later steps need no index) and the grades, one line
per (question, rung), appended as they are produced. A stopped run resumes where it was.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from slop_academy.config import get_settings
from slop_academy.llm import langchain_chat_model
from slop_academy.screener import distill
from slop_academy.screener.bank import load_bank
from slop_academy.screener.graph import grade_answer


def _parse(argv: Sequence[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--out", type=Path, default=None, help="grades JSONL (default: DATA_DIR/lab46/grades.jsonl)"
    )
    p.add_argument("--turns", type=Path, default=None, help="turns JSONL (default: next to --out)")
    p.add_argument(
        "--heldout", type=Path, default=None, help="held-out ids file (default: next to --out)"
    )
    p.add_argument(
        "--session", action="append", default=[], help="a recorded session to add (repeatable)"
    )
    p.add_argument("--no-bank", action="store_true", help="only the sessions, no bank ladder")
    p.add_argument("--heldout-per-topic", type=int, default=2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--limit", type=int, default=0, help="stop after this many new grades (0: all)")
    p.add_argument(
        "--heldout-first", action="store_true", help="grade the held-out questions first"
    )
    p.add_argument(
        "--reorder",
        action="store_true",
        help="rewrite the completions on file in the decoder's key order, then stop",
    )
    return p.parse_args(argv)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def main(argv: Sequence[str] | None = None, *, rt: Any = None, chat: Any = None) -> int:
    args = _parse(argv)
    settings = rt.settings if rt is not None else get_settings()
    out = args.out or settings.data_path / "lab46" / "grades.jsonl"
    turns_path = args.turns or out.with_name("turns.jsonl")
    heldout_path = args.heldout or out.with_name("heldout.txt")
    if args.reorder:
        rows = _read_jsonl(out)
        for r in rows:
            r["completion"][0]["content"] = distill.reorder_completion(
                r["completion"][0]["content"]
            )
        out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), "utf-8")
        print(f"{len(rows)} completions rewritten in the decoder's key order -> {out}")
        return 0
    out.parent.mkdir(parents=True, exist_ok=True)
    bank = load_bank(settings.question_bank)

    if heldout_path.exists():
        heldout = set(distill.read_ids(heldout_path.read_text(encoding="utf-8")))
    else:
        heldout = set(distill.split_heldout(bank, args.heldout_per_topic, args.seed))
        heldout_path.write_text(
            f"# held-out bank question ids, {args.heldout_per_topic} per topic, seed {args.seed}\n"
            + "".join(f"{qid}\n" for qid in sorted(heldout)),
            encoding="utf-8",
        )
        print(f"held out {len(heldout)} of {len(bank.questions)} questions -> {heldout_path}")

    turns = [distill.Turn.from_dict(raw) for raw in _read_jsonl(turns_path)]
    have = {(t.question_id, tuple(sorted(t.answers))) for t in turns}
    new: list[distill.Turn] = []
    if not args.no_bank and not any(set(distill.RUNGS) <= set(t.answers) for t in turns):
        if rt is None:
            from slop_academy.runtime import build_runtime

            rt = build_runtime(settings)
            rt.store.require()
        ids = sorted(q.id for q in bank.questions)
        new += distill.bank_turns(rt, bank, ids, args.seed)
    if args.session:
        for t in distill.session_turns(settings, args.session, bank):
            if (t.question_id, tuple(sorted(t.answers))) not in have:
                new.append(t)
    if new:
        with turns_path.open("a", encoding="utf-8") as fh:
            for t in new:
                fh.write(json.dumps(t.to_dict(), ensure_ascii=False) + "\n")
        turns += new
        print(f"{len(new)} new turns -> {turns_path} ({len(turns)} in all)")

    rows = _read_jsonl(out)
    done = {(r["question_id"], r["rung"]) for r in rows}
    todo = distill.training_order(turns, heldout, done)
    if args.heldout_first:
        todo.sort(key=lambda item: item[0].question_id not in heldout)
    if args.limit:
        todo = todo[: args.limit]
    print(f"{len(done)} grades on file, {len(todo)} to do")
    if todo and chat is None:
        chat = langchain_chat_model(settings.grader, settings)
    started = time.monotonic()
    with out.open("a", encoding="utf-8") as fh:
        for i, (turn, rung) in enumerate(todo, start=1):
            t0 = time.monotonic()
            outcome = grade_answer(
                chat,
                turn.question,
                turn.retrieved,
                turn.answers[rung],
                topic=turn.topic,
                style=turn.style,
                difficulty=turn.difficulty,
                max_retries=settings.output_retries,
            )
            row = distill.training_row(
                turn,
                rung,
                outcome.clean_answer,
                outcome.grade,
                heldout=turn.question_id in heldout,
                llm_calls=outcome.llm_calls,
                dropped_citations=outcome.dropped_citations,
            )
            row["latency_s"] = round(time.monotonic() - t0, 2)
            row["recorded_score"] = turn.recorded_score
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            fh.flush()
            rows.append(row)
            if i % 20 == 0 or i == len(todo):
                rate = (time.monotonic() - started) / i
                print(
                    f"  {i}/{len(todo)} graded, {rate:.1f} s per grade, "
                    f"about {rate * (len(todo) - i) / 60:.0f} min left",
                    file=sys.stderr,
                )
    train = [r for r in rows if not r["heldout"]]
    held = [r for r in rows if r["heldout"]]
    print(f"{len(rows)} rows -> {out}: {len(train)} training, {len(held)} held out")
    print(f"scores, training: {distill.score_counts(train)}")
    print(f"scores, held out: {distill.score_counts(held)}")
    if rows:
        calls = sum(r["llm_calls"] for r in rows) / len(rows)
        latency = [r["latency_s"] for r in rows if r.get("latency_s") is not None]
        print(
            f"{calls:.2f} model calls per grade, {sum(latency) / len(latency):.1f} s per grade"
            if latency
            else ""
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
