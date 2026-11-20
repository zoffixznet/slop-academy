"""The numbers of docs/model-card.md, generated from experiment records and checked against them.

Every number on the card names the run it came from. `table` prints the card's results table
for the named experiments (the latest run of each), one row per metric, with the run, commit,
dataset version, n and the 95% interval; `check` reads the card back and confirms that each
row's value, interval and n are what that run's report.json holds, and that the value appears
in the run's report.md as the report printed it.

    uv run python scripts/model_card.py table lab20-card lab20-card-hard lab20-card-redteam
    uv run python scripts/model_card.py check docs/model-card.md

`check` exits 1 with one line per row that does not match, and 2 when a run named on the card
is not in the data directory (the runs live in data/runs, which is not in git).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

from slop_academy.config import get_settings

HEADER = (
    "| metric | value [95% interval] | n | run | experiment | commit | dataset |\n"
    "|---|---|---|---|---|---|---|"
)
SKIP = {"mean_tool_calls", "mean_retries"}
ROW = re.compile(
    r"^\| (?P<metric>[\w@]+) \| (?P<value>-?[\d.]+) \[(?P<lo>-?[\d.]+), (?P<hi>-?[\d.]+)\] "
    r"\| (?P<n>\d+) \| `(?P<run>[\w.-]+)` \|"
)


def fmt(x: float) -> str:
    return f"{x:.2f}"


def latest_runs(runs_dir: Path, experiments: list[str]) -> dict[str, Path]:
    found: dict[str, Path] = {}
    for d in sorted(runs_dir.iterdir()):
        exp = d / "experiment.json"
        if exp.is_file():
            name = json.loads(exp.read_text()).get("name")
            if name in experiments:
                found[name] = d  # sorted by timestamp, so the last one wins
    return found


def rows_for(run: Path) -> list[str]:
    report = json.loads((run / "report.json").read_text())
    record = json.loads((run / "experiment.json").read_text())
    summary = report["summary"]
    dataset = record["datasets"][0]
    out = []
    for metric, (lo, hi) in summary["intervals"].items():
        if metric in SKIP:
            continue
        out.append(
            f"| {metric} | {fmt(summary[metric])} [{fmt(lo)}, {fmt(hi)}] | {summary['n'][metric]} "
            f"| `{run.name}` | {record['name']} | `{record['git']['commit'][:12]}` "
            f"| {dataset['name']}@{dataset['sha']} |"
        )
    return out


def check(card: str, runs_dir: Path) -> tuple[list[str], int]:
    """Problems with the card's results rows, and how many rows were checked."""
    problems: list[str] = []
    checked = 0
    for line in card.splitlines():
        m = ROW.match(line)
        if not m:
            continue
        checked += 1
        run = runs_dir / m["run"]
        if not (run / "report.json").is_file():
            problems.append(f"{m['run']}: run not found in {runs_dir}")
            continue
        summary = json.loads((run / "report.json").read_text())["summary"]
        metric = m["metric"]
        if metric not in summary:
            problems.append(f"{m['run']} {metric}: no such metric in the run")
            continue
        lo, hi = summary["intervals"][metric]
        want = (fmt(summary[metric]), fmt(lo), fmt(hi), str(summary["n"][metric]))
        have = (m["value"], m["lo"], m["hi"], m["n"])
        if want != have:
            problems.append(f"{m['run']} {metric}: card says {have}, the run says {want}")
        elif f"{want[0]} [{want[1]}, {want[2]}]" not in (run / "report.md").read_text():
            problems.append(f"{m['run']} {metric}: {want[0]} not in report.md")
    return problems, checked


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    t = sub.add_parser("table", help="print the results table for these experiments")
    t.add_argument("experiments", nargs="+")
    c = sub.add_parser("check", help="check a card's results rows against the runs")
    c.add_argument("card", type=Path)
    parser.add_argument("--runs", type=Path, help="run directory (default: the data dir's runs)")
    args = parser.parse_args(argv)
    runs_dir = args.runs or get_settings().runs_dir
    if args.command == "table":
        runs = latest_runs(runs_dir, args.experiments)
        missing = [e for e in args.experiments if e not in runs]
        if missing:
            print(f"no run for: {', '.join(missing)}", file=sys.stderr)
            return 2
        print(HEADER)
        for e in args.experiments:
            print("\n".join(rows_for(runs[e])))
        return 0
    problems, checked = check(args.card.read_text(), runs_dir)
    for p in problems:
        print(p)
    if any("run not found" in p for p in problems):
        return 2
    if not problems:
        print(f"{checked} numbers match their runs")
    return 1 if problems or not checked else 0


if __name__ == "__main__":
    sys.exit(main())
