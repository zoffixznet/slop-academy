"""Run a judged eval with another chat model inside the VRAM budget (lab 48).

`slop eval run --model TAG` keeps the judge on the default chat model, which is what a fair
comparison needs, but the judge is called through Ollama's OpenAI-compatible endpoint, which
takes no keep-alive: once the judge has scored a case it stays resident while the next case
loads the model under test, and two chat models next to the embedder are over the budget.
This runs the same eval with a case hook that unloads the judge before each case and the
model under test after it, so one chat model is resident at a time, and samples what Ollama
holds after each load (`vram.jsonl` next to the report) so the budget can be checked.

    uv run python scripts/lab48_eval.py -d golden -n 120 --model ollama:lab48-qwen3-1.7b-dpo \\
        -x lab48-dpo-golden --note "DPO beta 0.1"

Everything else is `slop eval run`: the dataset, the limit, the experiment record and the
reports in the runs directory, so `slop eval diff` and `slop eval history` read it.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from slop_academy.cli import _eval_settings, _judge_for, _short, report_judge_failures
from slop_academy.config import Settings
from slop_academy.evals.experiments import experiment_record
from slop_academy.evals.report import summary_table
from slop_academy.evals.runner import run_eval, write_run
from slop_academy.schemas import EngineResult


def _parse(argv: Sequence[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--engine", "-e", default="chain")
    p.add_argument("--dataset", "-d", default="golden")
    p.add_argument("--limit", "-n", type=int, default=None)
    p.add_argument("--model", default=None, help="the chat model under test (provider:model)")
    p.add_argument("--experiment", "-x", default=None)
    p.add_argument("--note", default=None)
    p.add_argument("--vram-log", type=Path, default=None, help="default: vram.jsonl in the run")
    return p.parse_args(argv)


class SwapHook:
    """Keeps one chat model resident: the judge is unloaded before a case runs, the model
    under test after it has answered. Each unload is preceded by a sample of `/api/ps`, so
    `samples` holds the resident set at its fullest on both sides of the swap.

    Ollama answers a `keep_alive: 0` request before the memory is free, so each unload waits
    until `/api/ps` no longer lists the model (asking again every two seconds, giving up after
    `wait_s`): without the wait the next model can load while the last one is still there."""

    def __init__(
        self,
        client: Any,
        chat_tag: str,
        judge_tag: str,
        budget_mb: int,
        *,
        wait_s: float = 30.0,
        poll_s: float = 0.25,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.client, self.chat_tag, self.judge_tag, self.budget_mb = (
            client,
            chat_tag,
            judge_tag,
            budget_mb,
        )
        self.wait_s, self.poll_s, self.sleep = wait_s, poll_s, sleep
        self.samples: list[dict[str, Any]] = []
        self.unloads: list[str] = []
        self.waits: list[float] = []
        self.stuck: list[str] = []

    def _sample(self, case_id: str, when: str) -> None:
        with contextlib.suppress(Exception):
            models = [
                {"name": m.get("name"), "size_vram_mb": round((m.get("size_vram") or 0) / 2**20)}
                for m in self.client.loaded()
            ]
            total = sum(m["size_vram_mb"] for m in models)
            self.samples.append(
                {
                    "case_id": case_id,
                    "when": when,
                    "models": models,
                    "total_mb": total,
                    "over_budget": total > self.budget_mb,
                }
            )

    def _resident(self, tag: str) -> bool:
        try:
            names = [str(m.get("name") or "") for m in self.client.loaded()]
        except Exception:
            return False
        return any(n == tag or (":" not in tag and n.split(":")[0] == tag) for n in names)

    def _unload(self, tag: str) -> None:
        self.unloads.append(tag)
        waited, asked = 0.0, 0.0
        while True:
            if waited >= asked:
                with contextlib.suppress(Exception):
                    self.client.unload(tag)
                asked = waited + 2.0
            if not self._resident(tag):
                self.waits.append(waited)
                return
            if waited >= self.wait_s:
                self.stuck.append(tag)
                return
            self.sleep(self.poll_s)
            waited += self.poll_s

    def before_case(self, case_id: str, question: str) -> None:
        self._sample(case_id, "before_case")
        if self.judge_tag != self.chat_tag:
            self._unload(self.judge_tag)

    def after_case(self, case_id: str, result: EngineResult) -> None:
        self._sample(case_id, "after_answer")
        if self.judge_tag != self.chat_tag:
            self._unload(self.chat_tag)


def swap_hook(settings: Settings, client: Any = None) -> SwapHook:
    from slop_academy.ollama_api import OllamaClient

    return SwapHook(
        client or OllamaClient(settings.ollama_base_url),
        settings.ollama_tag(settings.chat.name),
        settings.ollama_tag(settings.judge.name),
        settings.vram_budget_mb,
    )


def main(
    argv: Sequence[str] | None = None,
    *,
    rt: Any = None,
    engine_model: Any = None,
    judge_model: Any = None,
    client: Any = None,
) -> int:
    args = _parse(argv)
    s = rt.settings if rt is not None else _eval_settings(args.model)
    if rt is not None and args.model:
        s = s.model_copy(
            update={"chat_model": args.model, "judge_model": s.judge_model or s.chat_model}
        )
    label = f"{args.engine}@{_short(args.model)}" if args.model else args.engine
    hook = swap_hook(s, client)
    close = None
    if rt is None:
        from slop_academy.runtime import build_runtime

        rt = build_runtime(s)
        rt.store.require()
        close = rt.close
    else:
        rt.settings = s
    try:
        result = run_eval(
            rt,
            args.engine,
            args.dataset,
            limit=args.limit,
            judge_model=judge_model if judge_model is not None else _judge_for(s, True),
            engine_model=engine_model,
            label=label,
            case_hook=hook,
        )
    finally:
        if close is not None:
            close()
    record = experiment_record(s, [args.dataset], name=args.experiment, note=args.note)
    out = write_run(result, s.runs_dir, experiment=record)
    vram_log = args.vram_log or out / "vram.jsonl"
    vram_log.write_text(
        "".join(json.dumps(sample) + "\n" for sample in hook.samples), encoding="utf-8"
    )
    over = [x for x in hook.samples if x["over_budget"]]
    peak = max((x["total_mb"] for x in hook.samples), default=0)
    print(summary_table([result]))
    print(f"report: {out / 'report.md'}")
    print(f"run: {out.name}" + (f"  experiment: {args.experiment}" if args.experiment else ""))
    print(
        f"resident VRAM: peak {peak} MB over {len(hook.samples)} samples, {len(over)} over budget"
    )
    print(
        f"unloads: {len(hook.unloads)}, longest wait {max(hook.waits, default=0.0):.2f}s, "
        f"{len(hook.stuck)} still resident after {hook.wait_s:.0f}s"
    )
    report_judge_failures([result])
    return 0


if __name__ == "__main__":
    sys.exit(main())
