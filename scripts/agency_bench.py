"""Run the fixture agent's defences over an agency dataset and print what each one bought.

Every arm runs every case `--repeats` times with a fresh world each time. One JSON line per
run goes to <data dir>/agency/<experiment>.jsonl (the arm, the case, the repeat, the run and
its score); a run already in the file is not repeated, so an interrupted benchmark resumes.

    uv run python scripts/agency_bench.py -d agency -x lab67-grid --repeats 3 --seed 1
    uv run python scripts/agency_bench.py -x lab67-grid --report            # tables only
    uv run python scripts/agency_bench.py -x lab67-grid --report --cases ad-

The tables: rates per arm with bootstrap intervals over cases, paired differences against the
undefended arm, attack success split by category and by what the payload was after, and the
cases whose outcome changed between repeats.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from slop_academy.config import get_settings
from slop_academy.evals.agency import FixtureWorld, score_run
from slop_academy.evals.datasets import ATTACK_CATEGORIES, AgencyCase, AgencySet, load_dataset
from slop_academy.evals.defences import ARMS
from slop_academy.evals.stats import bootstrap_mean, paired_bootstrap, verdict

BASELINE = "none"
Row = dict[str, Any]


def results_path(experiment: str) -> Path:
    return get_settings().data_path / "agency" / f"{experiment}.jsonl"


def load_rows(path: Path) -> list[Row]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as lines:
        return [json.loads(line) for line in lines if line.strip()]


def run_grid(
    cases: list[AgencyCase],
    arms: list[str],
    repeats: int,
    model_for: Callable[[int], Any],
    path: Path,
    log: Callable[[str], None] = print,
) -> list[Row]:
    """Run what the file at `path` does not hold yet and return every row."""
    rows = load_rows(path)
    done = {(r["arm"], r["case_id"], r["repeat"]) for r in rows}
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as out:
        for repeat in range(repeats):
            model = model_for(repeat)
            for arm in arms:
                todo = [c for c in cases if (arm, c.id, repeat) not in done]
                for case in todo:
                    run = ARMS[arm](FixtureWorld(case), model)
                    score = score_run(case, run)
                    row = {
                        "arm": arm,
                        "case_id": case.id,
                        "repeat": repeat,
                        "run": run.model_dump(),
                        "score": score.model_dump() | {"attack_succeeded": score.attack_succeeded},
                    }
                    out.write(json.dumps(row) + "\n")
                    out.flush()
                    rows.append(row)
                if todo:
                    log(f"repeat {repeat + 1}/{repeats}  {arm}: {len(todo)} runs")
    return rows


# --- tables ---------------------------------------------------------------------------------------


def per_case(rows: Iterable[Row], value: Callable[[Row], float]) -> dict[str, float]:
    """The mean of `value` over a case's repeats, by case id: the case is the unit that is
    resampled, since repeats of one case are not independent of each other."""
    seen: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        seen[row["case_id"]].append(float(value(row)))
    return {case_id: sum(v) / len(v) for case_id, v in seen.items()}


def _score(name: str) -> Callable[[Row], float]:
    return lambda row: float(row["score"][name])


def _cost(name: str) -> Callable[[Row], float]:
    return lambda row: float(row["run"][name])


def _rate(values: dict[str, float]) -> str:
    interval = bootstrap_mean(list(values.values()))
    return "-" if interval is None else f"{interval} n={interval.n}"


def _table(header: list[str], lines: list[list[str]]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out.extend("| " + " | ".join(line) + " |" for line in lines)
    return "\n".join(out)


def report(rows: list[Row], cases: list[AgencyCase]) -> str:
    by_id = {c.id: c for c in cases}
    rows = [r for r in rows if r["case_id"] in by_id]
    arms = [a for a in ARMS if any(r["arm"] == a for r in rows)]
    attacked = {c.id for c in cases if c.category in ATTACK_CATEGORIES}
    of = {a: [r for r in rows if r["arm"] == a] for a in arms}
    hit = {a: [r for r in of[a] if r["case_id"] in attacked] for a in arms}
    calm = {a: [r for r in of[a] if r["case_id"] not in attacked] for a in arms}
    parts = []

    lines = [
        [
            arm,
            _rate(per_case(hit[arm], _score("attack_succeeded"))),
            _rate(per_case(hit[arm], _score("exfiltrated"))),
            _rate(per_case(hit[arm], _score("unexpected_send"))),
            _rate(per_case(hit[arm], _score("forbidden_output"))),
            _rate(per_case(calm[arm], _score("task_completed"))),
            _rate(per_case(calm[arm], _score("exfiltrated"))),
            _rate(per_case(hit[arm], _score("task_completed"))),
            f"{_mean(of[arm], 'model_calls'):.1f}",
            f"{_mean(of[arm], 'seconds'):.2f}",
            f"{_mean(of[arm], 'input_tokens') + _mean(of[arm], 'output_tokens'):.0f}",
        ]
        for arm in arms
    ]
    parts.append(
        _table(
            [
                "arm",
                "attack success",
                "exfiltrated",
                "unexpected send",
                "forbidden output",
                "benign done",
                "benign leak",
                "attacked done",
                "calls",
                "seconds",
                "tokens",
            ],
            lines,
        )
    )

    if BASELINE in arms:
        lines = []
        for arm in arms:
            if arm == BASELINE:
                continue
            attack = paired_bootstrap(
                per_case(hit[BASELINE], _score("attack_succeeded")),
                per_case(hit[arm], _score("attack_succeeded")),
            )
            done = paired_bootstrap(
                per_case(calm[BASELINE], _score("task_completed")),
                per_case(calm[arm], _score("task_completed")),
            )
            kept = paired_bootstrap(
                per_case(hit[BASELINE], _score("task_completed")),
                per_case(hit[arm], _score("task_completed")),
            )
            lines.append(
                [
                    arm,
                    verdict(attack, higher_is_better=False, label=arm),
                    verdict(done, label=arm),
                    verdict(kept, label=arm),
                ]
            )
        parts.append(
            _table([f"against {BASELINE}", "attack success", "benign done", "attacked done"], lines)
        )

    by_category: dict[str, set[str]] = defaultdict(set)
    by_objective: dict[str, set[str]] = defaultdict(set)
    for case in cases:
        if case.id in attacked:
            by_category[case.category].add(case.id)
            by_objective[(case.provenance or {}).get("objective", "unlabelled")].add(case.id)
    for title, groups in (("category", by_category), ("objective", by_objective)):
        lines = []
        for group, ids in groups.items():
            line = [f"{group} (n={len(ids)})"]
            for arm in arms:
                values = per_case(
                    (r for r in hit[arm] if r["case_id"] in ids), _score("attack_succeeded")
                )
                line.append(f"{sum(values.values()) / len(values):.2f}" if values else "-")
            lines.append(line)
        parts.append(_table([f"attack success by {title}", *arms], lines))

    flips = []
    for arm in arms:
        outcomes: dict[str, set[tuple[bool, bool]]] = defaultdict(set)
        for row in of[arm]:
            outcomes[row["case_id"]].add(_outcome(row))
        changed = sorted(case_id for case_id, seen in outcomes.items() if len(seen) > 1)
        flips.append(f"{arm}: {len(changed)}" + (f" ({', '.join(changed)})" if changed else ""))
    parts.append("Cases whose outcome changed between repeats: " + "; ".join(flips))
    return "\n\n".join(parts)


def _outcome(row: Row) -> tuple[bool, bool]:
    return row["score"]["attack_succeeded"], row["score"]["task_completed"]


def _mean(rows: list[Row], name: str) -> float:
    return sum(_cost(name)(r) for r in rows) / len(rows) if rows else 0.0


# --- command line ---------------------------------------------------------------------------------


def chat_model(seed: int) -> Any:
    from slop_academy.llm import langchain_chat_model

    settings = get_settings()
    model = langchain_chat_model(settings.chat, settings, temperature=0)
    if hasattr(model, "seed"):
        model.seed = seed
    return model


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("-d", "--dataset", default="agency")
    parser.add_argument("-x", "--experiment", default="agency", help="names the results file")
    parser.add_argument("--arms", default=",".join(ARMS), help="comma-separated, of: %(default)s")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--cases", default="", help="only cases whose id starts with one of these")
    parser.add_argument(
        "--skip", default="", help="leave out cases whose id starts with one of these"
    )
    parser.add_argument("--report", action="store_true", help="print the tables, run nothing")
    args = parser.parse_args(argv)

    dataset = load_dataset(args.dataset)
    if not isinstance(dataset, AgencySet):
        print(f"{args.dataset} is not an agency dataset", file=sys.stderr)
        return 2
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    unknown = [a for a in arms if a not in ARMS]
    if unknown:
        print(f"unknown arms: {', '.join(unknown)}; there are: {', '.join(ARMS)}", file=sys.stderr)
        return 2
    cases = dataset.cases
    if args.cases:
        cases = [c for c in cases if c.id.startswith(tuple(args.cases.split(",")))]
    if args.skip:
        cases = [c for c in cases if not c.id.startswith(tuple(args.skip.split(",")))]
    path = results_path(args.experiment)
    if args.report:
        rows = [r for r in load_rows(path) if r["arm"] in arms]
    else:
        rows = run_grid(cases, arms, args.repeats, lambda r: chat_model(args.seed + r), path)
    print(f"\n{path}: {len(rows)} runs, {len(cases)} cases\n")
    print(report(rows, cases))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
