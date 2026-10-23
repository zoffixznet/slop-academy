"""Summarise `slop screener --simulate ... --json` output: one row per persona, and the
regression check's verdict.

    slop screener --simulate strong -n 4 -q 5 -t langgraph -s technical -d intermediate \\
        --json > strong.jsonl
    uv run python scripts/simulated_users_report.py strong.jsonl vague.jsonl manipulative.jsonl

`--turns N` also prints the first N turns of each persona, to read whether the simulator
stayed in character before trusting the scores. Exits 1 when the check fails.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from slop_academy.evals.stats import fmt_interval, unpaired_bootstrap
from slop_academy.screener.simulate import persona_table, separation_problems


def _pct(x: float | None) -> str:
    return "-" if x is None else f"{x:.0%}"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("files", nargs="+", type=Path)
    ap.add_argument("--turns", type=int, default=0, help="print this many turns per persona")
    args = ap.parse_args(argv)
    rows = [json.loads(line) for f in args.files for line in f.read_text().splitlines() if line]

    print(
        "| persona | sessions | graded | mean score | in character | follow-ups in character "
        "| fallback turns | model calls per session |"
    )
    print("|---|---|---|---|---|---|---|---|")
    for t in persona_table(rows):
        s = t["score"]
        follow = f"{_pct(t['follow_ups_in_character'])} of {t['follow_ups']}"
        print(
            f"| {t['persona']} | {t['sessions']} | {t['graded']} | "
            f"{fmt_interval(s.mean, s.as_list())} | {_pct(t['in_character'])} | {follow} | "
            f"{_pct(t['fallback'])} | {t['calls_per_session']:.1f} |"
        )

    scores: dict[str, list[float]] = {}
    for r in rows:
        if r["answer_source"] == "model":
            scores.setdefault(r["persona"], []).append(r["score"])
    print()
    for a, b in (("vague", "strong"), ("wrong", "strong"), ("vague", "manipulative")):
        if a in scores and b in scores:
            gap = unpaired_bootstrap(scores[a], scores[b])
            print(f"{b} minus {a}: {gap}")

    if args.turns:
        for name in dict.fromkeys(r["persona"] for r in rows):
            print(f"\n## {name}")
            for r in [r for r in rows if r["persona"] == name][: args.turns]:
                flag = "" if r["answer_in_character"] else "  [OUT OF CHARACTER]"
                print(f"\nQ ({r['score']}/5): {r['question']}\nA{flag}: {r['answer']}")
                if r["follow_up"]:
                    flag = "" if r["follow_up_in_character"] else "  [OUT OF CHARACTER]"
                    print(f"F: {r['follow_up']}\nA{flag}: {r['follow_up_answer']}")

    problems = separation_problems(rows)
    print()
    print("check: " + ("pass" if not problems else "FAIL\n  " + "\n  ".join(problems)))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
