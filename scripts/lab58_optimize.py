"""Compile the answer prompt with DSPy and export it for `SLOP_ANSWER_PROMPT` (lab 58).

Four steps, each its own command so the model-heavy ones can be rerun alone:

    uv run python scripts/lab58_optimize.py examples --work WORK
    uv run python scripts/lab58_optimize.py evaluate --work WORK [--adapter json]
    uv run python scripts/lab58_optimize.py bfs --work WORK --out evals/prompts/lab58-bfs.txt --demos 2
    uv run python scripts/lab58_optimize.py mipro --work WORK --out evals/prompts/lab58-mipro-zs.txt

`examples` retrieves for the training slice of `golden` (`lc-*` and `ref-*`) exactly as the
`chain` engine does and stores the cases under WORK. `evaluate` runs the uncompiled program
over them and reports the metric and the adapter's parse failures. `bfs` and `mipro` compile
and write the prompt file, with the program's state under WORK and a `<out>.compile.json`
next to the prompt holding the instruction, the demonstration ids, the call count, the token
usage and the wall time. Needs the `dspy` extra (`uv sync --extra dspy`) and the same Ollama
server and tag the engines use; nothing else is loaded. DSPy's caches are off so every call
counted was made.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from slop_academy.cli import settings, vram_preflight
from slop_academy.evals import optimize as opt
from slop_academy.evals.datasets import load_dataset
from slop_academy.runtime import build_runtime

EXAMPLES = "examples.json"


def cmd_examples(args: argparse.Namespace) -> None:
    s = settings()
    ds = load_dataset(args.dataset)
    train, _held = opt.split_cases(ds.cases, tuple(args.prefix))
    started = time.perf_counter()
    with build_runtime(s) as rt:
        rt.store.require()
        cases = opt.build_training_cases(rt, train)
    path = args.work / EXAMPLES
    opt.save_training_cases(cases, path)
    refusals = sum(c.should_refuse for c in cases)
    chunks = sum(len(c.chunks) for c in cases)
    print(
        f"{len(cases)} training cases ({refusals} refusals, {chunks} chunks) in "
        f"{time.perf_counter() - started:.1f}s -> {path}"
    )


def configure_dspy(args: argparse.Namespace):
    import dspy

    s = settings()
    dspy.configure_cache(enable_disk_cache=False, enable_memory_cache=False)
    lm = opt.build_lm(s, cache=False)
    adapter = dspy.JSONAdapter() if args.adapter == "json" else dspy.ChatAdapter()
    dspy.configure(lm=lm, adapter=adapter)
    return s, lm


def load_cases(args: argparse.Namespace) -> list[opt.TrainingCase]:
    path = args.work / EXAMPLES
    if not path.exists():
        sys.exit(f"no {path}: run the examples command first")
    return opt.load_training_cases(path)


def cmd_evaluate(args: argparse.Namespace) -> None:
    import dspy

    _s, lm = configure_dspy(args)
    cases = load_cases(args)
    program = opt.build_program()
    if args.program:
        program.load(args.program)
    started = time.perf_counter()
    result = opt.evaluate_program(program, cases)
    report = opt.compile_report(lm.history, started, "evaluate", {"adapter": args.adapter})
    out = {**result, "calls": report.to_dict()}
    (args.work / f"evaluate-{args.adapter}.json").write_text(json.dumps(out, indent=1))
    print(
        f"mean {result['mean']} over {result['cases']} cases, "
        f"{result['parse_failures']} parse failures, {report.calls} calls, "
        f"{report.seconds:.0f}s, adapter {args.adapter}"
    )
    if args.show:
        dspy.inspect_history(n=1)


def write_outputs(
    args: argparse.Namespace,
    compiled,
    report: opt.CompileReport,
    cases: list[opt.TrainingCase],
    s,
) -> None:
    instruction, raw_demos = opt.compiled_state(compiled)
    demos = opt.demos_from_state(raw_demos, cases, trim=not args.untrimmed)
    text = opt.export_prompt(instruction, demos)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text, encoding="utf-8")
    state = args.work / f"{args.out.stem}.program.json"
    compiled.save(state)
    summary = {
        **report.to_dict(),
        "chat_model": str(s.chat),
        "adapter": args.adapter,
        "score": getattr(compiled, "score", None),
        "instruction": instruction,
        "demos": [
            {"id": d.id, "chunks": [c.chunk.id for c in d.chunks], "refused": d.answer.refused}
            for d in demos
        ],
        "prompt_words": len(text.split()),
        "prompt_chars": len(text),
    }
    side = args.out.with_suffix(".compile.json")
    side.write_text(json.dumps(summary, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"{report.optimizer}: {report.calls} calls, {report.prompt_tokens} prompt and "
        f"{report.completion_tokens} completion tokens, {report.seconds / 60:.1f} min; "
        f"{len(demos)} demonstrations, {summary['prompt_words']} words -> {args.out}"
    )
    print(f"state: {state}; report: {side}")


def cmd_bfs(args: argparse.Namespace) -> None:
    s, _lm = configure_dspy(args)
    cases = load_cases(args)
    compiled, report = opt.compile_bootstrap(
        opt.build_program(), cases, max_demos=args.demos, threshold=args.threshold
    )
    write_outputs(args, compiled, report, cases, s)


def cmd_mipro(args: argparse.Namespace) -> None:
    s, _lm = configure_dspy(args)
    cases = load_cases(args)
    train, val = opt.split_validation(cases, every=args.val_every)
    print(f"train {len(train)}, validation {len(val)}")
    compiled, report = opt.compile_mipro(
        opt.build_program(), train, val, demos=args.demos, auto=args.auto, seed=args.seed
    )
    write_outputs(args, compiled, report, cases, s)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p: argparse.ArgumentParser, out: bool = False) -> None:
        p.add_argument("--work", type=Path, required=True, help="scratch directory")
        p.add_argument("--adapter", choices=("chat", "json"), default="chat")
        if out:
            p.add_argument("--out", type=Path, required=True, help="the prompt file to write")
            p.add_argument(
                "--untrimmed",
                action="store_true",
                help="keep every chunk of a demonstration's context, not only the cited ones",
            )

    p = sub.add_parser("examples", help="retrieve the training cases' contexts")
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--dataset", default="golden")
    p.add_argument("--prefix", action="append", default=None, help="id prefixes to train on")
    p.set_defaults(func=cmd_examples)

    p = sub.add_parser("evaluate", help="run the (compiled) program over the training cases")
    common(p)
    p.add_argument("--program", type=Path, default=None, help="a saved program state to load")
    p.add_argument("--show", action="store_true", help="print the last prompt and reply")
    p.set_defaults(func=cmd_evaluate)

    p = sub.add_parser("bfs", help="BootstrapFewShot")
    common(p, out=True)
    p.add_argument("--demos", type=int, default=2)
    p.add_argument("--threshold", type=float, default=0.75)
    p.set_defaults(func=cmd_bfs)

    p = sub.add_parser("mipro", help="MIPROv2")
    common(p, out=True)
    p.add_argument("--demos", type=int, default=0, help="0 optimizes the instruction alone")
    p.add_argument("--auto", choices=("light", "medium", "heavy"), default="light")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--val-every", type=int, default=3)
    p.set_defaults(func=cmd_mipro)

    args = parser.parse_args(argv)
    if args.command == "examples" and args.prefix is None:
        args.prefix = list(opt.TRAIN_PREFIXES)
    args.work.mkdir(parents=True, exist_ok=True)
    vram_preflight(settings())  # every step loads a model: the embedder or the chat model
    args.func(args)


if __name__ == "__main__":
    main()
