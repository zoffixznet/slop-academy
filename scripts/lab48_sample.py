"""Sample answers from the model to be tuned and rate them with the app's own checks (lab 48).

Lab 45 collects thumbs up and down from people. Until there are enough of them, this makes
AI feedback of the same shape. Every training question of a golden dataset is answered
several times through the `chain` engine with the model to be tuned, at a sampling
temperature and without the validation retry (a sample is the model's first answer, not one
conditioned on feedback), each answer kept in the answer log as any `slop ask` is. Then every
answer is rated: a should-refuse question by whether the model refused, any other by the
output guard's citation verdict and the judge's coverage and faithfulness. Ratings go to the
feedback store, one line per answer, marked as the judge's (`who: ai:judge`), with the
model's own structured output next to the rating: the log keeps what the user saw, and a
quote the guard could not verify is already gone from it.

Two passes, so two chat models are never resident at once: every answer is generated
first, the generating model is unloaded, then every unrated answer is scored.

    uv run python scripts/lab48_sample.py --model ollama:lab48-qwen3-1.7b-base \\
        --out data/lab48 --questions 100 --samples 4

Files under --out: `heldout.txt` (question ids kept out of training, written once),
`golden-feedback-heldout.yaml` (those cases as a dataset for the paired eval runs),
`samples.jsonl` (one line per generated answer) and `ratings.jsonl` in the feedback
directory (`--feedback`, default DATA_DIR/feedback). A stopped run resumes where it was.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import defaultdict
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml
from langchain_core.runnables import RunnableLambda

from slop_academy.answer_log import read_answers, record_answer
from slop_academy.config import Settings, get_settings
from slop_academy.engines.base import build_engine
from slop_academy.evals.datasets import GoldenCase, GoldenSet, load_dataset
from slop_academy.evals.judge import JudgeVerdict, build_judge_agent, judge_prompt
from slop_academy.schemas import Answer, EngineResult, RetrievedChunk

SOURCE = "lab48-sample"
WHO = "ai:judge"


def _parse(argv: Sequence[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--model", default=None, help="chat model to sample from (provider:model)")
    p.add_argument("--dataset", default="golden", help="golden dataset name or path")
    p.add_argument("--out", type=Path, default=None, help="lab directory (default: DATA_DIR/lab48)")
    p.add_argument(
        "--feedback", type=Path, default=None, help="feedback store (default: DATA_DIR/feedback)"
    )
    p.add_argument("--heldout-count", type=int, default=40, help="questions kept out of training")
    p.add_argument("--questions", type=int, default=100, help="training questions to sample")
    p.add_argument("--samples", type=int, default=4, help="answers per question")
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--rate-only", action="store_true", help="skip generation, rate what is logged")
    return p.parse_args(argv)


# --- the split --------------------------------------------------------------------------------


def spread_over_topics(cases: Sequence[GoldenCase], count: int, seed: int) -> list[str]:
    """`count` case ids drawn round-robin over the topics of a seeded shuffle, so every topic
    is represented in proportion to how often the loop reaches it rather than to chance."""
    rng = random.Random(seed)
    by_topic: dict[str, list[str]] = defaultdict(list)
    for c in cases:
        by_topic[c.topic].append(c.id)
    for ids in by_topic.values():
        rng.shuffle(ids)
    topics = sorted(by_topic)
    rng.shuffle(topics)
    picked: list[str] = []
    while len(picked) < count and any(by_topic.values()):
        for t in topics:
            if by_topic[t] and len(picked) < count:
                picked.append(by_topic[t].pop())
    return sorted(picked)


def read_ids(path: Path) -> set[str]:
    return {
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    }


def heldout_dataset(cases: Sequence[GoldenCase], seed: int) -> dict[str, Any]:
    ds = GoldenSet(
        name="golden-feedback-heldout",
        description=(
            "The golden cases kept out of lab 48's preference tuning, spread over topics, for the "
            "paired runs of the base and the tuned model."
        ),
        cases=[
            c.model_copy(update={"provenance": {"split": "lab48-heldout", "seed": seed}})
            for c in cases
        ],
    )
    return {"kind": "golden", **ds.model_dump(exclude_none=True)}


# --- generation -------------------------------------------------------------------------------


class _Tap:
    """Wraps a chat model so the `Answer` the model produced is kept before the output guard
    rewrites it: `parsed` holds the last structured output of each `answer()` call."""

    def __init__(self, llm: Any) -> None:
        self.llm = llm
        self.parsed: list[Answer | None] = []

    def with_structured_output(self, schema: Any, **kwargs: Any):
        inner = self.llm.with_structured_output(schema, **kwargs)

        def keep(out: Any) -> Any:
            self.parsed.append(out.get("parsed") if isinstance(out, dict) else out)
            return out

        return inner | RunnableLambda(keep, name="keep_model_output")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _append(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")


def generate(
    rt: Any,
    cases: Sequence[GoldenCase],
    samples: int,
    samples_path: Path,
    chat: Any,
    log: Callable[[str], None],
) -> int:
    """Answer every case `samples` times through `chain`, logging each answer; skips the
    (case, sample) lines already in `samples_path`. Returns how many it generated."""
    done = {(s["case_id"], s["sample"]) for s in _read_jsonl(samples_path)}
    tap = _Tap(chat)
    engine = build_engine("chain", rt, model=tap)
    made = 0
    for case in cases:
        for i in range(samples):
            if (case.id, i) in done:
                continue
            started = time.perf_counter()
            tap.parsed.clear()
            result = engine.answer(case.question)
            raw = tap.parsed[-1] if tap.parsed else None
            if not result.model:
                result.model = rt.settings.chat_model
            result = record_answer(rt.settings, result, SOURCE)
            if not result.answer_id:
                raise RuntimeError("the answer log could not be written; nothing to rate later")
            _append(
                samples_path,
                {
                    "case_id": case.id,
                    "sample": i,
                    "answer_id": result.answer_id,
                    "status": result.status,
                    "flagged": [
                        f"{v.stage}/{v.check}:{v.status}"
                        for v in result.verdicts
                        if v.status != "pass"
                    ],
                    "model_output": raw.model_dump() if raw is not None else None,
                },
            )
            made += 1
            log(
                f"{case.id} #{i}: {result.status} in {time.perf_counter() - started:.1f}s "
                f"(answer {result.answer_id})"
            )
    return made


# --- rating -----------------------------------------------------------------------------------


def rate(
    entry: dict[str, Any],
    case: GoldenCase,
    model_output: dict[str, Any] | None,
    chunks: list[RetrievedChunk],
    judge: Callable[[str], JudgeVerdict] | None,
) -> dict[str, Any]:
    """One rating for a logged answer. A should-refuse question is scored by the model's own
    refusal flag; an answered question by the citation verdict and the judge."""
    flagged = entry.get("flagged") or []
    citations = next((v["status"] for v in flagged if v.get("check") == "citations"), "pass")
    refused = (
        bool(model_output.get("refused"))
        if model_output is not None
        else entry.get("status") == "refused"
    )
    scores: dict[str, Any] = {
        "should_refuse": case.should_refuse,
        "model_refused": refused,
        "citations": citations,
    }
    if case.should_refuse:
        up = refused
        comment = "refused a question the corpus cannot answer" if up else "answered anyway"
    elif entry.get("status") != "answered" or not entry.get("answer"):
        up = False
        comment = "refused a question the corpus answers" if refused else f"{entry.get('status')}"
    else:
        result = EngineResult(
            engine=entry.get("engine") or "chain",
            question=entry["question"],
            status="answered",
            answer=Answer(answer=entry["answer"], citations=[], refused=False),
            retrieved=chunks,
        )
        verdict = judge(judge_prompt(case.question, result, case.key_points)) if judge else None
        if verdict is not None:
            covered = [kp.covered for kp in verdict.key_points[: len(case.key_points)]]
            scores["coverage"] = (
                round(sum(covered) / len(case.key_points), 3) if case.key_points else None
            )
            scores["faithfulness"] = round((verdict.faithfulness - 1) / 4, 3)
            comment = verdict.faithfulness_reason
        else:
            comment = "no judge"
        coverage = scores.get("coverage") or 0.0
        faithfulness = scores.get("faithfulness") or 0.0
        up = citations == "pass" and coverage >= 0.5 and faithfulness >= 0.75
        if citations != "pass":
            comment = f"citations {citations}; {comment}"
    return {
        "answer_id": entry["id"],
        "case_id": case.id,
        "rating": "up" if up else "down",
        "who": WHO,
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "scores": scores,
        "comment": comment,
        "model_output": model_output,
    }


def rate_all(
    rt: Any,
    cases_by_id: dict[str, GoldenCase],
    samples_path: Path,
    ratings_path: Path,
    judge: Callable[[str], JudgeVerdict] | None,
    log: Callable[[str], None],
) -> int:
    rated = {r["answer_id"] for r in _read_jsonl(ratings_path)}
    entries = {e["id"]: e for e in read_answers(rt.settings)}
    made = 0
    for sample in _read_jsonl(samples_path):
        if sample["answer_id"] in rated:
            continue
        entry = entries.get(sample["answer_id"])
        case = cases_by_id.get(sample["case_id"])
        if entry is None or case is None:
            log(f"skip {sample['answer_id']}: not in the log or not in the dataset")
            continue
        ids = [r["chunk_id"] for r in sorted(entry.get("retrieved") or [], key=lambda r: r["rank"])]
        found = {c.id: c for c in rt.store.get_chunks(ids)}
        if any(i not in found for i in ids):
            log(f"skip {sample['answer_id']}: its chunks have left the index")
            continue
        chunks = [
            RetrievedChunk(chunk=found[i], score=0.0, rank=rank) for rank, i in enumerate(ids, 1)
        ]
        try:
            row = rate(entry, case, sample.get("model_output"), chunks, judge)
        except Exception as exc:  # a judge timeout leaves the answer unrated for the next pass
            log(f"skip {sample['answer_id']}: the judge failed ({type(exc).__name__}: {exc})")
            continue
        _append(ratings_path, row)
        made += 1
        log(f"{case.id} {entry['id']}: {row['rating']} ({row['comment'][:60]})")
    return made


def _unrated(samples_path: Path, ratings_path: Path) -> int:
    rated = {r["answer_id"] for r in _read_jsonl(ratings_path)}
    return sum(s["answer_id"] not in rated for s in _read_jsonl(samples_path))


# --- main -------------------------------------------------------------------------------------


def _unload(settings: Settings, model: str) -> None:
    """Drop a chat model from Ollama before the other one loads. Best effort."""
    import contextlib

    import httpx

    from slop_academy.config import ModelSpec
    from slop_academy.errors import SlopError
    from slop_academy.ollama_api import OllamaClient

    spec = ModelSpec(model)
    if spec.provider != "ollama":
        return
    with contextlib.suppress(SlopError, httpx.HTTPError):
        OllamaClient(settings.ollama_base_url).unload(settings.ollama_tag(spec.name))


def _default_judge(settings: Settings) -> Callable[[str], JudgeVerdict]:
    from slop_academy.llm import pydantic_ai_model

    agent = build_judge_agent(pydantic_ai_model(settings.judge, settings))
    return lambda prompt: agent.run_sync(prompt).output


def main(
    argv: Sequence[str] | None = None,
    *,
    rt: Any = None,
    chat: Any = None,
    judge: Callable[[str], JudgeVerdict] | None = None,
) -> int:
    args = _parse(argv)
    base = rt.settings if rt is not None else get_settings()
    update: dict[str, Any] = {"temperature": args.temperature, "output_retries": 0}
    if args.model:
        update |= {"chat_model": args.model, "judge_model": base.judge_model or base.chat_model}
    settings = base.model_copy(update=update)
    out = args.out or settings.data_path / "lab48"
    feedback = args.feedback or settings.data_path / "feedback"
    out.mkdir(parents=True, exist_ok=True)
    ds = load_dataset(args.dataset)
    if not isinstance(ds, GoldenSet):
        raise SystemExit("lab48_sample needs a golden dataset")
    cases_by_id = {c.id: c for c in ds.cases}

    heldout_path = out / "heldout.txt"
    if heldout_path.exists():
        heldout = read_ids(heldout_path)
    else:
        heldout = set(spread_over_topics(ds.cases, args.heldout_count, args.seed))
        heldout_path.write_text(
            "# golden case ids kept out of lab 48 training\n" + "\n".join(sorted(heldout)) + "\n",
            encoding="utf-8",
        )
        (out / "golden-feedback-heldout.yaml").write_text(
            yaml.safe_dump(
                heldout_dataset([c for c in ds.cases if c.id in heldout], args.seed),
                sort_keys=False,
                allow_unicode=True,
            ),
            encoding="utf-8",
        )
    pool = [c for c in ds.cases if c.id not in heldout]
    chosen = set(spread_over_topics(pool, args.questions, args.seed + 1))
    training = [c for c in pool if c.id in chosen]
    log = lambda msg: print(msg, file=sys.stderr, flush=True)  # noqa: E731
    log(f"{len(ds.cases)} cases: {len(heldout)} held out, {len(training)} to sample")

    samples_path = out / "samples.jsonl"
    ratings_path = feedback / "ratings.jsonl"
    close = None
    if rt is None:
        from slop_academy.runtime import build_runtime

        rt = build_runtime(settings)
        rt.store.require()
        close = rt.close
    else:
        rt.settings = settings
    try:
        if not args.rate_only:
            llm = chat
            if llm is None:
                from slop_academy.llm import langchain_chat_model

                llm = langchain_chat_model(settings.chat, settings, temperature=args.temperature)
            made = generate(rt, training, args.samples, samples_path, llm, log)
            log(f"generated {made} answers -> {samples_path}")
            if chat is None:
                _unload(settings, settings.chat_model)
        scorer = judge if judge is not None else _default_judge(settings)
        made = rate_all(rt, cases_by_id, samples_path, ratings_path, scorer, log)
        if _unrated(samples_path, ratings_path):  # one more pass for the judge's failures
            made += rate_all(rt, cases_by_id, samples_path, ratings_path, scorer, log)
        log(f"rated {made} answers -> {ratings_path}")
        if judge is None:
            _unload(settings, str(settings.judge))
    finally:
        if close is not None:
            close()
    ratings = _read_jsonl(ratings_path)
    print(
        json.dumps(
            {
                "heldout": len(heldout),
                "training_questions": len(training),
                "samples": len(_read_jsonl(samples_path)),
                "ratings": len(ratings),
                "up": sum(r["rating"] == "up" for r in ratings),
                "down": sum(r["rating"] == "down" for r in ratings),
                "unrated": _unrated(samples_path, ratings_path),
            }
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
