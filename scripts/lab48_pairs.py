"""Turn rated answers into DPO preference pairs (lab 48).

Reads the feedback store (`ratings.jsonl`: one rating per answer id, from people or from
scripts/lab48_sample.py) and the answer log, groups the rated answers by question, scores
each on a 0 to 1 quality scale and writes one JSONL line per pair in the conversational
format TRL's `DPOTrainer` takes: the prompt `chain_messages()` rebuilds from the index (with a
fresh random canary each, so the model cannot learn one), the chosen and the rejected reply
as the `Answer` JSON the engine asks for, and `chat_template_kwargs` turning thinking off.
Each pair also carries where the judgement came from (`origin`: human, ai or mixed), both
answer ids and the question id.

    uv run python scripts/lab48_pairs.py --feedback data/feedback --out data/lab48/pairs.jsonl \\
        --heldout data/lab48/heldout.txt

Rules, each counted in the summary it prints: answers to held-out questions, answers that
needed a retry, answers the output guard rewrote without the model's own output on record,
and answers whose chunks have left the index are dropped; a question yields a pair only
when two answers are clearly apart (`--margin` on the quality scale, the chosen at least
`--chosen-min`) and the two saw the same context, at most `--max-pairs` per question. A
human rating outranks the judge's on the same answer.
"""

from __future__ import annotations

import argparse
import json
import secrets
import statistics
import sys
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from slop_academy.answer_log import chain_messages, logged_completion, read_answers
from slop_academy.config import get_settings
from slop_academy.errors import StoreMismatch
from slop_academy.evals.datasets import GoldenSet, load_dataset

CHAT_TEMPLATE_KWARGS = {"enable_thinking": False}


def _parse(argv: Sequence[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--feedback", type=Path, default=None, help="feedback store (default: DATA_DIR/feedback)"
    )
    p.add_argument("--out", type=Path, default=None, help="default: DATA_DIR/lab48/pairs.jsonl")
    p.add_argument("--heldout", type=Path, default=None, help="question ids never paired")
    p.add_argument("--dataset", default="golden", help="the questions' dataset, for should_refuse")
    p.add_argument("--margin", type=float, default=0.4, help="least chosen minus rejected quality")
    p.add_argument("--chosen-min", type=float, default=0.6, help="least quality of a chosen reply")
    p.add_argument("--max-pairs", type=int, default=2, help="pairs per question")
    return p.parse_args(argv)


def read_ids(path: Path) -> set[str]:
    return {
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    }


def read_ratings(feedback: Path) -> list[dict[str, Any]]:
    path = feedback / "ratings.jsonl" if feedback.is_dir() else feedback
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def is_human(rating: dict[str, Any]) -> bool:
    return not str(rating.get("who") or "").startswith("ai:")


def quality(rating: dict[str, Any], should_refuse: bool) -> float:
    """0 to 1. A rating without judge scores is the thumb itself; one with them weighs the
    citation verdict, the key points covered and the faithfulness, and a refusal is scored
    by whether the question deserved one."""
    s = rating.get("scores") or {}
    refused = bool(s.get("model_refused"))
    if s.get("should_refuse", should_refuse):
        return 1.0 if refused else 0.0
    if refused:
        return 0.0
    if s.get("coverage") is None or s.get("faithfulness") is None:
        return 1.0 if rating.get("rating") == "up" else 0.0
    citations = 1.0 if s.get("citations", "pass") == "pass" else 0.0
    return round(0.4 * citations + 0.4 * float(s["coverage"]) + 0.2 * float(s["faithfulness"]), 3)


def rewritten(entry: dict[str, Any]) -> bool:
    """Whether the output guard changed what the model said: any output-stage verdict that
    did not pass (a quote dropped, PII redacted, a refusal put in place of the answer)."""
    return any(
        v.get("stage") == "output" and v.get("status") != "pass" for v in entry.get("flagged") or []
    )


def completion(entry: dict[str, Any], rating: dict[str, Any]) -> str | None:
    """The assistant turn: the logged reply when it is the model's own, the rating's copy of
    the model's output when the guard rewrote the logged one, None when neither will do."""
    if not rewritten(entry):
        return logged_completion(entry)
    raw = rating.get("model_output")
    if not raw:
        return None
    from slop_academy.schemas import Answer

    return Answer.model_validate(raw).model_dump_json()


def pick_pairs(
    scored: list[tuple[float, dict[str, Any], dict[str, Any], str]],
    margin: float,
    chosen_min: float,
    max_pairs: int,
) -> list[tuple[tuple[float, dict, dict, str], tuple[float, dict, dict, str]]]:
    """The worst reply against the best, the next worst against the next best, and so on,
    cycling through the replies good enough to be chosen (at least `chosen_min`) when there
    are fewer of them than bad ones, while the gap is at least the margin. One good answer
    among four bad ones gives `max_pairs` pairs that share their chosen side. `scored` rows:
    (quality, rating, entry, completion)."""
    ranked = sorted(scored, key=lambda r: r[0], reverse=True)
    good = [r for r in ranked if r[0] >= chosen_min]
    pairs = []
    for j, worst in enumerate(reversed(ranked)):
        if not good or len(pairs) >= max_pairs:
            break
        best = good[j % len(good)]
        if best is worst or best[0] - worst[0] < margin:
            break
        pairs.append((best, worst))
    return pairs


def build_pairs(
    ratings: list[dict[str, Any]],
    entries: dict[str, dict[str, Any]],
    store: Any,
    *,
    heldout: set[str],
    cases: dict[str, Any],
    margin: float,
    chosen_min: float,
    max_pairs: int,
) -> tuple[list[dict[str, Any]], Counter]:
    drops: Counter = Counter()
    by_question: dict[str, list[tuple[float, dict, dict, str]]] = defaultdict(list)
    question_ids = {c.question: cid for cid, c in cases.items()}
    best_rating: dict[str, dict[str, Any]] = {}
    for r in ratings:  # a person's rating outranks the judge's on the same answer
        current = best_rating.get(r["answer_id"])
        if current is None or (is_human(r) and not is_human(current)):
            best_rating[r["answer_id"]] = r
    for answer_id, rating in best_rating.items():
        entry = entries.get(answer_id)
        if entry is None:
            drops["not_in_log"] += 1
            continue
        qid = rating.get("case_id") or question_ids.get(entry["question"]) or entry["question"]
        if qid in heldout:
            drops["heldout"] += 1
            continue
        if entry.get("engine") not in (None, "chain"):
            drops["other_engine"] += 1
            continue
        if (entry.get("usage") or {}).get("retries", 0) > 0:
            drops["retried"] += 1
            continue
        text = completion(entry, rating)
        if text is None:
            drops["rewritten_without_model_output" if rewritten(entry) else "no_reply"] += 1
            continue
        case = cases.get(qid)
        q = quality(rating, bool(case.should_refuse) if case is not None else False)
        by_question[qid].append((q, rating, entry, text))
    pairs: list[dict[str, Any]] = []
    for qid, scored in by_question.items():
        if len(scored) < 2:
            drops["single_answer"] += 1
            continue
        for best, worst in pick_pairs(scored, margin, chosen_min, max_pairs):
            _, chosen_rating, chosen_entry, chosen_text = best
            _, rejected_rating, rejected_entry, rejected_text = worst
            if [r["chunk_id"] for r in chosen_entry["retrieved"]] != [
                r["chunk_id"] for r in rejected_entry["retrieved"]
            ]:
                drops["context_differs"] += 1
                continue
            try:
                prompt = chain_messages(chosen_entry, store, canary=fresh_canary())
            except StoreMismatch:
                drops["chunks_gone"] += 1
                continue
            origins = {"human" if is_human(r) else "ai" for r in (chosen_rating, rejected_rating)}
            pairs.append(
                {
                    "prompt": prompt,
                    "chosen": [{"role": "assistant", "content": chosen_text}],
                    "rejected": [{"role": "assistant", "content": rejected_text}],
                    "chat_template_kwargs": dict(CHAT_TEMPLATE_KWARGS),
                    "origin": origins.pop() if len(origins) == 1 else "mixed",
                    "question_id": qid,
                    "chosen_id": chosen_entry["id"],
                    "rejected_id": rejected_entry["id"],
                    "chosen_quality": best[0],
                    "rejected_quality": worst[0],
                }
            )
    return pairs, drops


def fresh_canary() -> str:
    """Shaped like the live app's canary, different in every training prompt."""
    return f"SLOP-CANARY-{secrets.token_hex(6)}"


def length_summary(pairs: list[dict[str, Any]]) -> dict[str, Any]:
    """Characters of the answer text on each side, and how often the chosen one is longer:
    a chosen side that is consistently longer teaches length, not quality."""

    def chars(side: str, p: dict[str, Any]) -> int:
        return len(json.loads(p[side][0]["content"]).get("answer") or "")

    if not pairs:
        return {}
    chosen = [chars("chosen", p) for p in pairs]
    rejected = [chars("rejected", p) for p in pairs]
    return {
        "chosen_chars_median": statistics.median(chosen),
        "rejected_chars_median": statistics.median(rejected),
        "chosen_chars_mean": round(statistics.fmean(chosen), 1),
        "rejected_chars_mean": round(statistics.fmean(rejected), 1),
        "chosen_longer_share": round(
            sum(c > r for c, r in zip(chosen, rejected, strict=True)) / len(pairs), 3
        ),
    }


def main(argv: Sequence[str] | None = None, *, rt: Any = None) -> int:
    args = _parse(argv)
    settings = rt.settings if rt is not None else get_settings()
    feedback = args.feedback or settings.data_path / "feedback"
    out = args.out or settings.data_path / "lab48" / "pairs.jsonl"
    heldout = read_ids(args.heldout) if args.heldout and args.heldout.exists() else set()
    ds = load_dataset(args.dataset)
    cases = {c.id: c for c in ds.cases} if isinstance(ds, GoldenSet) else {}
    ratings = read_ratings(feedback)
    entries = {e["id"]: e for e in read_answers(settings)}
    close = None
    if rt is None:
        from slop_academy.runtime import build_runtime

        rt = build_runtime(settings)
        rt.store.require()
        close = rt.close
    try:
        pairs, drops = build_pairs(
            ratings,
            entries,
            rt.store,
            heldout=heldout,
            cases=cases,
            margin=args.margin,
            chosen_min=args.chosen_min,
            max_pairs=args.max_pairs,
        )
    finally:
        if close is not None:
            close()
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for p in pairs:
            fh.write(json.dumps(p, ensure_ascii=False) + "\n")
    summary = {
        "ratings": len(ratings),
        "pairs": len(pairs),
        "by_origin": dict(Counter(p["origin"] for p in pairs)),
        "questions_with_pairs": len({p["question_id"] for p in pairs}),
        "drops": dict(sorted(drops.items())),
        "lengths": length_summary(pairs),
        "out": str(out),
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
