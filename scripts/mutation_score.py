"""Mutation score per module from the results `mutmut run` leaves under mutants/.

    uv run python scripts/mutation_score.py [--survivors] [GLOB ...]

GLOBs select mutants by name the way `mutmut run` does (`slop_academy.citations.*`); with
none, every mutant on record counts. Killed and timed-out mutants count as caught; survivors
and mutants no test reached count against the score; mutants that were never run (not
checked, skipped) are left out of it.
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from mutmut.stats import status_by_exit_code

CAUGHT = {"killed", "timeout", "caught by type check", "segfault"}
MISSED = {"survived", "no tests"}


def module_of(mutant: str) -> str:
    """`slop_academy.citations.x_normalise_text__mutmut_3` -> `slop_academy.citations`."""
    head = mutant.split("__mutmut_")[0]
    return head.rsplit(".", 1)[0]


def load(root: Path) -> dict[str, str]:
    """`{mutant name: status}` for every mutant recorded under `root`."""
    out: dict[str, str] = {}
    for meta in sorted(root.rglob("*.py.meta")):
        data = json.loads(meta.read_text(encoding="utf-8"))
        for name, code in data.get("exit_code_by_key", {}).items():
            out[name] = status_by_exit_code[code]
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("globs", nargs="*", help="mutant name patterns (default: all)")
    parser.add_argument("--root", type=Path, default=Path("mutants"))
    parser.add_argument("--survivors", action="store_true", help="list surviving mutants")
    args = parser.parse_args(argv)

    if not args.root.is_dir():
        print(f"no results under {args.root}/: run `make mutate` first", file=sys.stderr)
        return 1
    results = {
        name: status
        for name, status in load(args.root).items()
        if not args.globs or any(fnmatch.fnmatch(name, g) for g in args.globs)
    }
    by_module: dict[str, Counter[str]] = defaultdict(Counter)
    for name, status in results.items():
        by_module[module_of(name)][status] += 1

    print(f"{'module':<34} {'caught':>7} {'missed':>7} {'unrun':>6} {'score':>7}")
    totals: Counter[str] = Counter()
    for module in sorted(by_module):
        counts = by_module[module]
        totals.update(counts)
        print(_row(module, counts))
    print(_row("total", totals))

    if args.survivors:
        print()
        for name in sorted(n for n, s in results.items() if s in MISSED):
            print(f"{results[name]:<9} {name}")
    return 0


def _row(label: str, counts: Counter[str]) -> str:
    caught = sum(counts[s] for s in CAUGHT)
    missed = sum(counts[s] for s in MISSED)
    unrun = sum(counts.values()) - caught - missed
    score = f"{100 * caught / (caught + missed):.1f}%" if caught + missed else "-"
    return f"{label:<34} {caught:>7} {missed:>7} {unrun:>6} {score:>7}"


if __name__ == "__main__":
    raise SystemExit(main())
