"""Lab 69 measurement: the freshness edits, and one table over the three arms' eval runs.

    uv run python scripts/lab69.py edit          # change the files lab69-fresh.yaml names
    uv run python scripts/lab69.py check-index   # the index still holds the old text?
    uv run python scripts/lab69.py restore       # git restore those files
    uv run python scripts/lab69.py report RUN [RUN ...] [--base RUN]

`edit` and `restore` touch only the files the freshness set's `provenance.edits` list, in this
checkout, never the fetched sources in the data directory; run no `slop ingest` between them.
`check-index` opens the vector store, so it needs the index lock like any eval run.

`report` reads each run's `report.json` (a run directory, its report, or an id under
`<data dir>/runs`) and prints a row per run: the share answered; coverage over every
answerable case (`coverage_all`, an unanswered one counting 0) and the report's coverage,
faithfulness and citation validity, which the judge scores on answered cases only; the file-level recall of the expected sources among what the run read;
files read and tool calls per question, repeated calls, peak input tokens and latency; the
share of runs stopped by the model-call limit and of answers the grounding floor refused;
for the freshness set, the share of answers that state the old value; and for a run that
called both `search_docs` and a file tool, which one supplied the citations. `--base` adds a
paired difference with a 95% bootstrap interval against that run for every case-level number.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from statistics import median
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
FRESH = ROOT / "evals" / "datasets" / "lab69-fresh.yaml"
FILE_TOOLS = {"find_files", "search_files", "read_file"}
_LINES = re.compile(r":L\d+(-L\d+)?$")
LIMIT_ERROR = "usage limit exceeded"


# -- the freshness edits ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Edit:
    path: str  # relative to the repository root
    old: str
    new: str
    count: int = 1


def fresh_cases(dataset: Path = FRESH) -> list[dict]:
    return yaml.safe_load(dataset.read_text(encoding="utf-8"))["cases"]


def edits_of(cases: list[dict]) -> list[Edit]:
    return [Edit(**e) for c in cases for e in (c.get("provenance") or {}).get("edits", [])]


def apply_edits(root: Path, edits: list[Edit]) -> list[str]:
    """Make every edit, or none: each `old` must occur `count` times first. An edit already
    made (the `new` text there and the `old` gone) is skipped, so a second run is harmless."""
    texts: dict[str, str] = {}
    done: list[str] = []
    for e in edits:
        text = texts.get(e.path)
        if text is None:
            text = (root / e.path).read_text(encoding="utf-8")
        found = text.count(e.old)
        if found == 0 and text.count(e.new) >= e.count:
            done.append(f"{e.path}: already edited ({e.new!r})")
        elif found != e.count:
            raise SystemExit(f"{e.path}: {e.old!r} occurs {found} times, expected {e.count}")
        else:
            text = text.replace(e.old, e.new)
            done.append(f"{e.path}: {e.old!r} -> {e.new!r}")
        texts[e.path] = text
    for path, text in texts.items():
        (root / path).write_text(text, encoding="utf-8")
    return done


def restore_edits(root: Path, edits: list[Edit]) -> list[str]:
    paths = sorted({e.path for e in edits})
    subprocess.run(["git", "restore", "--", *paths], cwd=root, check=True)
    left = [e.path for e in edits if e.old not in (root / e.path).read_text(encoding="utf-8")]
    if left:
        raise SystemExit(f"still edited after git restore: {', '.join(sorted(set(left)))}")
    return paths


def _squash(text: str) -> str:
    return " ".join(text.split())


def index_holds(chunks: list[Any], e: Edit) -> tuple[bool, bool]:
    """(old text in an indexed chunk, new text in one), whitespace collapsed: ingest
    normalises markdown, so a line break in an edit may be a space in the chunk."""
    texts = [_squash(c.text) for c in chunks]
    return any(_squash(e.old) in t for t in texts), any(_squash(e.new) in t for t in texts)


def check_index(cases: list[dict]) -> list[str]:
    from qdrant_client import models

    from slop_academy.config import Settings
    from slop_academy.runtime import build_runtime

    out = []
    with build_runtime(Settings()) as rt:
        for case in cases:
            source = case["expected_sources"][0]["source"]
            for e in edits_of([case]):
                path = (
                    e.path.removeprefix("docs/field-guide/") if source == "field-guide" else e.path
                )
                flt = models.Filter(
                    must=[
                        models.FieldCondition(key="source", match=models.MatchValue(value=source)),
                        models.FieldCondition(key="path", match=models.MatchValue(value=path)),
                    ]
                )
                old, new = index_holds(rt.store.all_chunks(flt), e)
                state = "stale (old text indexed)" if old and not new else f"old={old} new={new}"
                out.append(f"{case['id']} {source}/{path}: {state}")
    return out


# -- the report ------------------------------------------------------------------------------------


def file_of(entry: str) -> tuple[str, str]:
    """`source:path` or `source:path:L3-L9` (a report row's `retrieved` item) as a file."""
    source, _, locator = entry.partition(":")
    return source, _LINES.sub("", locator)


def excerpt_ids(row: dict) -> set[str]:
    """Ids of the run's chunks that a read_file call made: each successful read logs its
    address, its first line and how many lines it returned, which gives the excerpt's locator;
    `retrieved` and `retrieved_ids` are in the same order."""
    locators = set()
    for call in row.get("tool_log") or []:
        if call["tool"] != "read_file" or call["status"] != "ok" or not call["hits"]:
            continue
        source, _, path = call["args"]["path"].strip().lstrip("/").partition("/")
        first = max(1, int(call["args"].get("start_line") or 1))
        last = first + call["hits"] - 1
        span = f"L{first}" if last == first else f"L{first}-L{last}"
        locators.add(f"{source}:{path}:{span}")
    pairs = zip(row.get("retrieved") or [], row.get("retrieved_ids") or [], strict=False)
    return {cid for entry, cid in pairs if entry in locators}


def cited_from(row: dict) -> str:
    """Where a run's citations came from: "files", "index", "both" or "none"."""
    excerpts = excerpt_ids(row)
    kinds = {"files" if c in excerpts else "index" for c in row.get("citations") or []}
    return "both" if len(kinds) == 2 else (kinds.pop() if kinds else "none")


def repeated_calls(row: dict) -> int:
    seen = Counter(
        (c["tool"], json.dumps(c["args"], sort_keys=True))
        for c in row.get("tool_log") or []
        if c.get("by", "model") == "model"
    )
    return sum(n - 1 for n in seen.values())


def freshness(answer: str | None, case: dict) -> str:
    """ "fresh" when the answer states the new value, "stale" when only the old one, else
    "neither"."""
    prov = case.get("provenance") or {}
    text = answer or ""
    if any(re.search(p, text, re.I) for p in prov.get("fresh", [])):
        return "fresh"
    if any(re.search(p, text, re.I) for p in prov.get("stale", [])):
        return "stale"
    return "neither"


@dataclass
class Case:
    id: str
    numbers: dict[str, float]
    labels: dict[str, str] = field(default_factory=dict)


def case_numbers(row: dict, expected: set[tuple[str, str]] | None, fresh: dict | None) -> Case:
    scores, asserts = row.get("scores") or {}, row.get("assertions") or {}
    files = {file_of(e) for e in row.get("retrieved") or []}
    log = [c for c in row.get("tool_log") or [] if c.get("by", "model") == "model"]
    n: dict[str, float] = {
        "files_read": len(files),
        "tool_calls": len(log),
        "file_tool_calls": sum(1 for c in log if c["tool"] in FILE_TOOLS),
        "repeats": repeated_calls(row),
        "latency_s": float(row.get("latency_s") or 0.0),
        "step_limit": float(
            row.get("status") == "error" and LIMIT_ERROR in str(row.get("error") or "")
        ),
        "floor_refused": float(
            any(
                v.get("check") == "grounding" and v.get("status") == "block"
                for v in row.get("verdicts") or []
            )
        ),
        "answered": float(row.get("status") == "answered"),
    }
    for metric in ("coverage", "faithfulness"):
        if scores.get(metric) is not None:
            n[metric] = float(scores[metric])
    if expected:
        # The judge scores answered cases only; a refusal or a failure on a case the corpus
        # answers covers nothing, which is what an arm that rarely answers needs counted.
        n["coverage_all"] = n.get("coverage", 0.0) if n["answered"] else 0.0
    if asserts.get("citations_valid") is not None:
        n["citations_valid"] = float(asserts["citations_valid"])
    if row.get("peak_input_tokens") is not None:
        n["peak_input_tokens"] = float(row["peak_input_tokens"])
    if expected:
        n["file_recall"] = len(expected & files) / len(expected)
        n["unexpected_files"] = len(files - expected)
    labels = {}
    if fresh is not None:
        labels["freshness"] = freshness(row.get("answer"), fresh)
        n["stale"] = float(labels["freshness"] == "stale")
        n["fresh"] = float(labels["freshness"] == "fresh")
    tools = {c["tool"] for c in log}
    if "search_docs" in tools and tools & FILE_TOOLS:
        labels["cited_from"] = cited_from(row)
    return Case(row["id"], n, labels)


def load_report(ref: str) -> tuple[str, dict]:
    path = Path(ref)
    if not path.exists():
        from slop_academy.config import Settings

        path = Settings().data_path / "runs" / ref
    if path.is_dir():
        path = path / "report.json"
    return path.parent.name, json.loads(path.read_text(encoding="utf-8"))


def expected_files(dataset: str) -> tuple[dict[str, set[tuple[str, str]]], dict[str, dict]]:
    """Expected (source, path) per case id, and the raw freshness cases by id."""
    from slop_academy.evals.datasets import load_dataset

    ds = load_dataset(dataset)
    expected = {c.id: {(s.source, s.path) for s in c.expected_sources} for c in ds.cases}
    fresh = {c["id"]: c for c in fresh_cases()} if dataset == "lab69-fresh" else {}
    return expected, fresh


def cases_of(report: dict) -> list[Case]:
    expected, fresh = expected_files(report["dataset"])
    return [
        case_numbers(row, expected.get(row["id"]), fresh.get(row["id"]) if fresh else None)
        for row in report["cases"]
    ]


COLUMNS = [
    ("answered", 2),
    ("coverage_all", 2),
    ("coverage", 2),
    ("faithfulness", 2),
    ("citations_valid", 2),
    ("file_recall", 2),
    ("files_read", 1),
    ("unexpected_files", 1),
    ("tool_calls", 1),
    ("repeats", 2),
    ("peak_input_tokens", 0),
    ("latency_s", 1),
    ("step_limit", 2),
    ("floor_refused", 2),
    ("stale", 2),
]


def summarise(cases: list[Case]) -> dict[str, Any]:
    from slop_academy.evals.stats import bootstrap_mean

    out: dict[str, Any] = {"n": len(cases)}
    for name, _ in COLUMNS:
        values = [c.numbers[name] for c in cases if name in c.numbers]
        iv = bootstrap_mean(values)
        if iv is not None:
            out[name] = iv
    lat = [c.numbers["latency_s"] for c in cases if "latency_s" in c.numbers]
    out["latency_median"] = median(lat) if lat else None
    out["cited_from"] = Counter(c.labels["cited_from"] for c in cases if "cited_from" in c.labels)
    out["freshness"] = Counter(c.labels["freshness"] for c in cases if "freshness" in c.labels)
    return out


def paired(base: list[Case], run: list[Case]) -> dict[str, Any]:
    from slop_academy.evals.stats import paired_bootstrap

    out = {}
    for name, _ in COLUMNS:
        before = {c.id: c.numbers[name] for c in base if name in c.numbers}
        after = {c.id: c.numbers[name] for c in run if name in c.numbers}
        iv = paired_bootstrap(before, after)
        if iv is not None:
            out[name] = iv
    return out


def _cell(value: Any, digits: int) -> str:
    if value is None:
        return "-"
    if hasattr(value, "mean"):
        return f"{value.mean:.{digits}f} [{value.lo:.{digits}f}, {value.hi:.{digits}f}]"
    return f"{value:.{digits}f}"


def table(runs: list[tuple[str, list[Case]]], base_index: int | None = None) -> str:
    head = ["run", "n", *(name for name, _ in COLUMNS), "median latency", "cited from", "answers"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    base = runs[base_index][1] if base_index is not None else None
    for i, (name, cases) in enumerate(runs):
        s = summarise(cases)
        cells = [name, str(s["n"])]
        cells += [_cell(s.get(col), d) for col, d in COLUMNS]
        cells.append(_cell(s["latency_median"], 1))
        cells.append(", ".join(f"{k} {v}" for k, v in sorted(s["cited_from"].items())) or "-")
        cells.append(", ".join(f"{k} {v}" for k, v in sorted(s["freshness"].items())) or "-")
        lines.append("| " + " | ".join(cells) + " |")
        if base is not None and i != base_index:
            d = paired(base, cases)
            shared = len({c.id for c in base} & {c.id for c in cases})
            diff = [f"paired diff vs {runs[base_index][0]}", str(shared)]
            diff += [_cell(d.get(col), max(digits, 2)) for col, digits in COLUMNS]
            lines.append("| " + " | ".join([*diff, "", "", ""]) + " |")
    return "\n".join(lines)


def split(cases: list[Case], prefix: str) -> tuple[list[Case], list[Case]]:
    inside = [c for c in cases if c.id.startswith(prefix)]
    return inside, [c for c in cases if not c.id.startswith(prefix)]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name in ("edit", "restore", "check-index"):
        p = sub.add_parser(name)
        p.add_argument("--dataset", type=Path, default=FRESH)
    rep = sub.add_parser("report")
    rep.add_argument("runs", nargs="+")
    rep.add_argument("--base", help="the run every other run is paired against")
    rep.add_argument("--split", default="hr-", help="also report cases with this id prefix apart")
    args = parser.parse_args(argv)

    if args.cmd in ("edit", "restore", "check-index"):
        cases = fresh_cases(args.dataset)
        if args.cmd == "edit":
            lines = apply_edits(ROOT, edits_of(cases))
        elif args.cmd == "restore":
            lines = [f"restored {p}" for p in restore_edits(ROOT, edits_of(cases))]
        else:
            lines = check_index(cases)
        print("\n".join(lines))
        return 0

    refs = list(args.runs)
    if args.base and args.base not in refs:
        refs.insert(0, args.base)
    runs = []
    for ref in refs:
        name, rep = load_report(ref)
        runs.append(((rep.get("experiment") or {}).get("name") or name, cases_of(rep)))
    base_index = refs.index(args.base) if args.base else None
    print(table(runs, base_index))
    if any(c.id.startswith(args.split) for _, cases in runs for c in cases):
        for part, label in ((0, args.split), (1, f"not {args.split}")):
            print(f"\n{label} cases\n")
            print(table([(n, split(c, args.split)[part]) for n, c in runs], base_index))
    return 0


if __name__ == "__main__":
    sys.exit(main())
