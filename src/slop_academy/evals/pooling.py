"""Pool the candidates of several retrieval-only runs into one labelling sheet, and turn a
graded sheet back into `relevance` labels.

    uv run python -m slop_academy.evals.pooling pool RUN_DIR... -o sheet.yaml
    uv run python -m slop_academy.evals.pooling labels sheet.yaml -o labels.yaml

The sheet lists each case's question and the union of the runs' `top` entries, sorted by
name so nothing on it says which system brought a chunk up or at what rank. Write a grade
(0 to 2 in lab 02) on every candidate; `labels` refuses a sheet with a grade missing.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import yaml

from ..errors import EvalError


def _report(path: Path) -> dict[str, Any]:
    file = path / "report.json" if path.is_dir() else path
    return json.loads(file.read_text(encoding="utf-8"))


def pool(reports: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """One entry per case id (in the first run's order): the question and the sorted union of
    every run's `top` list for it, each with an empty grade."""
    cases: dict[str, dict[str, Any]] = {}
    for report in reports:
        for row in report.get("cases", []):
            entry = cases.setdefault(row["id"], {"question": row.get("question", ""), "top": set()})
            entry["top"].update(row.get("top", []))
    return [
        {
            "id": cid,
            "question": entry["question"],
            "candidates": [{"target": t, "grade": None} for t in sorted(entry["top"])],
        }
        for cid, entry in cases.items()
    ]


def parse_target(target: str) -> dict[str, Any]:
    """`source:path > heading` (the shape of a run's `top` entry) as a label's fields. The
    heading may itself hold ` > `, so only the first one splits; an empty heading grades
    the whole file."""
    where, _, heading = target.partition(" > ")
    source, sep, path = where.partition(":")
    if not sep or not source or not path:
        raise EvalError(f"not a `source:path > heading` target: {target!r}")
    return {"source": source, "path": path, "heading": heading.strip() or None}


def labels(sheet: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Case id -> its `relevance` list, from a sheet with every grade filled in."""
    out: dict[str, list[dict[str, Any]]] = {}
    for case in sheet:
        rows = []
        for cand in case.get("candidates", []):
            grade = cand.get("grade")
            if not isinstance(grade, int) or isinstance(grade, bool):
                raise EvalError(f"{case['id']}: no grade for {cand.get('target')!r}")
            label = parse_target(cand["target"])
            if label["heading"] is None:
                del label["heading"]
            rows.append({**label, "grade": grade})
        out[case["id"]] = rows
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m slop_academy.evals.pooling")
    sub = parser.add_subparsers(dest="command", required=True)
    p_pool = sub.add_parser("pool", help="write a labelling sheet from retrieval-only runs")
    p_pool.add_argument("runs", nargs="+", type=Path)
    p_pool.add_argument("-o", "--out", type=Path, required=True)
    p_labels = sub.add_parser("labels", help="turn a graded sheet into relevance labels")
    p_labels.add_argument("sheet", type=Path)
    p_labels.add_argument("-o", "--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "pool":
        data: Any = pool([_report(p) for p in args.runs])
    else:
        data = labels(yaml.safe_load(args.sheet.read_text(encoding="utf-8")))
    args.out.write_text(yaml.safe_dump(data, sort_keys=False, width=100), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
