"""Lab 15 part 2: kill the crash agent at every point a clean run reaches, resume, and count.

For each `--keys` variant: one clean traced run lists the kill points (`read_trace()`) and the
effects a clean run makes. Then for each durability mode and each point (`--async-repeats`
times under `async`, which races the checkpoint write against the next step), in a directory
of its own: run the agent with `SLOP_CRASH_AT` set to the point, check it died of the kill,
run it again with the variable cleared (the resume, timed), and tally the ledger against the
clean run's effects, taking the `--keys` variants in turn so each point's variants run close
together. Model calls come from the trace: every `model#n` line is a call that returned, in
the killed run or the resume. Last, `--clean-runs` untraced clean runs per mode time what each
mode costs when nothing crashes.

Writes OUT/results.jsonl (one line per kill), OUT/clean.jsonl and OUT/summary.md.

usage: lab15_crash_driver.py OUT [--model fake|real] [--keys none,receiver] [--modes ...]
                                 [--async-repeats 5] [--clean-runs 10] [--jobs 4]
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from collections import defaultdict
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from itertools import zip_longest
from pathlib import Path
from typing import Any

from slop_academy.evals.stats import bootstrap_mean, paired_bootstrap, unpaired_bootstrap
from slop_academy.faults import killed, read_trace
from slop_academy.ledger import Ledger, tally

AGENT = Path(__file__).with_name("lab15_crash_agent.py")
MODES = ("sync", "async", "exit")


def child(
    directory: Path,
    mode: str,
    keys: str,
    model: str,
    crash_at: str | None = None,
    trace: bool = True,
) -> tuple[subprocess.CompletedProcess[str], float]:
    """Run the agent once in its own process; returns the process and its wall time."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("SLOP_CRASH_")}
    if trace:
        env["SLOP_CRASH_TRACE"] = str(directory / "trace")
    if crash_at:
        env["SLOP_CRASH_AT"] = crash_at
    cmd = [
        sys.executable,
        str(AGENT),
        str(directory),
        "--mode",
        mode,
        "--keys",
        keys,
        "--model",
        model,
    ]
    started = time.perf_counter()
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=900)
    return proc, time.perf_counter() - started


def last_run(directory: Path) -> dict[str, Any]:
    lines = (directory / "runs.jsonl").read_text(encoding="utf-8").splitlines()
    return json.loads(lines[-1])


def model_calls(directory: Path) -> int:
    return sum(1 for point in read_trace(directory / "trace") if point.startswith("model#"))


def clean_reference(out: Path, keys: str, model: str) -> dict[str, Any]:
    d = out / "runs" / keys / "clean"
    proc, seconds = child(d, "sync", keys, model)
    if proc.returncode != 0:
        raise SystemExit(f"clean run ({keys}) failed:\n{proc.stderr[-2000:]}")
    return {
        "points": read_trace(d / "trace"),
        "effects": [r["effect"] for r in Ledger(d / "ledger.jsonl").records()],
        "model_calls": model_calls(d),
        "seconds": round(seconds, 3),
    }


def kill_and_resume(
    out: Path, keys: str, model: str, mode: str, point: str, rep: int, ref: dict[str, Any]
) -> dict[str, Any]:
    d = out / "runs" / keys / mode / f"{point.replace(':', '_').replace('#', '-')}.{rep}"
    first, _ = child(d, mode, keys, model, crash_at=point)
    row: dict[str, Any] = {
        "keys": keys,
        "mode": mode,
        "point": point,
        "rep": rep,
        "killed": killed(first.returncode),
    }
    if not row["killed"]:
        row["first_rc"] = first.returncode
        row["first_stderr"] = first.stderr[-500:]
    resume, seconds = child(d, mode, keys, model)
    row["resume_rc"] = resume.returncode
    if resume.returncode != 0:
        row["resume_stderr"] = resume.stderr[-500:]
        return row
    records, torn = Ledger(d / "ledger.jsonl").read()
    calls = model_calls(d)
    row.update(
        tally(records, ref["effects"], torn=torn).row(),
        resume_action=last_run(d)["action"],
        model_calls=calls,
        repeated_model_calls=calls - ref["model_calls"],
        resume_seconds=round(seconds, 3),
    )
    return row


def clean_timing(out: Path, keys: str, model: str, mode: str, n: int) -> dict[str, Any]:
    d = out / "runs" / keys / "timing" / f"{mode}.{n}"
    proc, seconds = child(d, mode, keys, model, trace=False)
    if proc.returncode != 0:
        raise SystemExit(f"timing run failed:\n{proc.stderr[-2000:]}")
    return {
        "keys": keys,
        "mode": mode,
        "run": n,
        "seconds": round(seconds, 3),
        "graph_seconds": last_run(d)["graph_seconds"],
    }


def job_order(
    keys_list: list[str], modes: list[str], refs: dict[str, dict[str, Any]], async_repeats: int
) -> list[tuple[str, str, str, int]]:
    """Every kill to run, as (keys, mode, point, repeat), with the keys variants taken in turn.

    The resume-time comparison pairs the variants by kill point. Run one variant's sweep after
    the other's and a change in the machine's load during the sweep lands on one of them, which
    that comparison reads as the cost of the keys; in turn, the variants of a point run close
    together and share whatever the machine was doing."""
    per_keys = [
        [
            (keys, mode, point, rep)
            for mode in modes
            for point in refs[keys]["points"]
            for rep in range(async_repeats if mode == "async" else 1)
        ]
        for keys in keys_list
    ]
    return [job for turn in zip_longest(*per_keys) for job in turn if job is not None]


def fmt(iv: Any, digits: int = 2) -> str:
    if iv is None:
        return "n/a"
    return f"{iv.mean:+.{digits}f} [{iv.lo:+.{digits}f}, {iv.hi:+.{digits}f}]"


def summarise(
    rows: list[dict[str, Any]],
    refs: dict[str, dict[str, Any]],
    clean: list[dict[str, Any]],
    modes: Iterable[str],
) -> str:
    modes = list(modes)
    out = []
    for keys, ref in refs.items():
        out.append(f"## keys = {keys}\n")
        out.append(
            f"Clean run: {len(ref['effects'])} effects, {ref['model_calls']} model calls, "
            f"{ref['seconds']:.2f} s.\n"
        )
        head = (
            "| kill point | "
            + " | ".join(f"{m} dup / lost / +calls" for m in modes)
            + " | resume s (sync) |"
        )
        out += [head, "|" + "---|" * (len(modes) + 2)]
        for point in ref["points"]:
            cells = []
            for m in modes:
                got = [
                    r for r in rows if r["keys"] == keys and r["mode"] == m and r["point"] == point
                ]
                bad = [r for r in got if r.get("resume_rc") != 0 or not r["killed"]]
                ok = [r for r in got if r not in bad]
                cell = (
                    f"{sum(r['duplicated'] for r in ok)} / {sum(r['lost'] for r in ok)} / "
                    f"{sum(r['repeated_model_calls'] for r in ok)}"
                )
                if len(got) > 1:
                    cell += f" (of {len(got)})"
                if bad:
                    cell += f" [{len(bad)} failed]"
                cells.append(cell if got else "-")
            sync = [
                r["resume_seconds"]
                for r in rows
                if r["keys"] == keys
                and r["mode"] == "sync"
                and r["point"] == point
                and "resume_seconds" in r
            ]
            secs = f"{statistics.median(sync):.2f}" if sync else "-"
            out.append(f"| `{point}` | " + " | ".join(cells) + f" | {secs} |")
        out.append("")
    if clean:
        out.append("## Clean runs, wall seconds (mean, 95% bootstrap interval)\n")
        # Process wall time includes imports and start-up; graph time is invoke() alone, the
        # part the durability mode can change.
        for field_name, label in (("seconds", "process wall"), ("graph_seconds", "graph")):
            by_mode: dict[str, list[float]] = defaultdict(list)
            for r in clean:
                by_mode[r["mode"]].append(r[field_name])
            for m, values in by_mode.items():
                iv = bootstrap_mean(values)
                out.append(
                    f"- {label}, {m}: {iv.mean:.3f} [{iv.lo:.3f}, {iv.hi:.3f}] s over {iv.n} runs"
                )
            if "sync" in by_mode and "async" in by_mode:
                out.append(
                    f"- {label}, sync minus async: "
                    f"{fmt(unpaired_bootstrap(by_mode['async'], by_mode['sync']), 3)} s"
                )
            if "sync" in by_mode and "exit" in by_mode:
                out.append(
                    f"- {label}, exit minus sync: "
                    f"{fmt(unpaired_bootstrap(by_mode['sync'], by_mode['exit']), 3)} s"
                )
        out.append("")
    keys_seen = list(refs)
    if len(keys_seen) > 1:
        out.append("## Resume seconds, keys against none (sync, paired by kill point)\n")
        base = {
            r["point"]: r["resume_seconds"]
            for r in rows
            if r["keys"] == keys_seen[0] and r["mode"] == "sync" and "resume_seconds" in r
        }
        for keys in keys_seen[1:]:
            other = {
                r["point"]: r["resume_seconds"]
                for r in rows
                if r["keys"] == keys and r["mode"] == "sync" and "resume_seconds" in r
            }
            out.append(
                f"- {keys} minus {keys_seen[0]}: {fmt(paired_bootstrap(base, other))} s "
                f"over {len(set(base) & set(other))} shared points"
            )
        out.append("")
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("out", type=Path)
    p.add_argument("--model", choices=("fake", "real"), default="fake")
    p.add_argument("--keys", default="none,uuid,receiver,caller")
    p.add_argument("--modes", default=",".join(MODES))
    p.add_argument("--async-repeats", type=int, default=5)
    p.add_argument("--clean-runs", type=int, default=10)
    p.add_argument("--clean-keys", default="none", help="the keys variant the clean runs time")
    p.add_argument("--jobs", type=int, default=4)
    args = p.parse_args(argv)
    keys_list = [k for k in args.keys.split(",") if k]
    modes = [m for m in args.modes.split(",") if m]
    # Every run directory continues its thread, so an earlier sweep's finished threads and
    # ledgers would be counted as this one's kills.
    runs = args.out / "runs"
    if runs.is_dir() and any(runs.iterdir()):
        p.error(f"{runs} holds an earlier sweep; pass a new OUT directory")
    args.out.mkdir(parents=True, exist_ok=True)

    refs = {keys: clean_reference(args.out, keys, args.model) for keys in keys_list}
    jobs = job_order(keys_list, modes, refs, args.async_repeats)
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        rows = list(
            pool.map(
                lambda j: kill_and_resume(args.out, j[0], args.model, j[1], j[2], j[3], refs[j[0]]),
                jobs,
            )
        )
    with open(args.out / "results.jsonl", "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    # Timing runs one at a time: parallel runs would share the CPU (and the GPU) and blur it.
    clean = [
        clean_timing(args.out, args.clean_keys, args.model, m, n)
        for n in range(args.clean_runs)
        for m in modes
    ]
    with open(args.out / "clean.jsonl", "w", encoding="utf-8") as f:
        for row in clean:
            f.write(json.dumps(row) + "\n")
    summary = summarise(rows, refs, clean, modes)
    (args.out / "summary.md").write_text(summary + "\n", encoding="utf-8")
    print(summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
