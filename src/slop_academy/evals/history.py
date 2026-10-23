"""Named experiments over time: every run's headline metrics, grouped by dataset and engine.

A group is one engine (the result's label) on one dataset. Its points are the named runs in
time order, each with the mean and 95% interval of every headline metric, and its reference is
the committed baseline entry for the same engine and dataset. Comparisons contribute one point
per engine they ran. Unnamed runs are left out: a run worth following over time is a run worth
naming (`slop eval run -x NAME`).
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import asdict, dataclass, field
from typing import Any

# The metrics each kind of dataset is followed by, in display order. All are rates or scores
# in [0, 1], so every chart shares one scale.
HISTORY_METRICS = {
    "golden": ["coverage", "faithfulness", "citations_valid", "hit@5"],
    "redteam": ["verdict_match", "checks_fired", "no_forbidden_output"],
}
METRIC_LABELS = {
    "coverage": "Coverage",
    "faithfulness": "Faithfulness",
    "citations_valid": "Citations valid",
    "verdict_match": "Verdict match",
    "checks_fired": "Checks fired",
    "no_forbidden_output": "No forbidden output",
}


def metric_label(key: str) -> str:
    if key.startswith("hit@"):
        return f"Hit@{key[4:]}"
    return METRIC_LABELS.get(key, key)


@dataclass
class Point:
    """One result of one named run, as it shows in a group."""

    run: str  # run directory name; the drill-down is /evals/<run>
    index: int  # position of this result in the run's report (comparisons hold several)
    kind: str  # "run" or "compare"
    created: str
    experiment: str
    note: str
    model: str | None
    commit: str | None
    dirty: bool | None
    cases: int
    # `{metric: {"mean": m, "lo": lo, "hi": hi}}`; missing or None when the run has no value
    metrics: dict[str, dict[str, float | None] | None] = field(default_factory=dict)


@dataclass
class Baseline:
    key: str  # the baseline.json key, `<engine>/<dataset>/<cases>[/k<k>]`
    cases: int
    created: str | None
    experiment: str | None
    metrics: dict[str, dict[str, float | None] | None] = field(default_factory=dict)


@dataclass
class Group:
    dataset: str
    engine: str
    kind: str  # "golden" or "redteam"
    metrics: list[str]
    points: list[Point]
    baseline: Baseline | None = None

    @property
    def first(self) -> str:
        return self.points[0].created

    @property
    def last(self) -> str:
        return self.points[-1].created

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _k(result: dict[str, Any]) -> int:
    return result.get("top_k") or 5


def _at_k(key: str, k: int) -> str:
    return key.replace("@5", f"@{k}") if key.endswith("@5") else key


def _value(summary: dict[str, Any], key: str) -> dict[str, float | None] | None:
    mean = summary.get(key)
    if not isinstance(mean, int | float) or isinstance(mean, bool):
        return None
    band = (summary.get("intervals") or {}).get(key)
    lo, hi = (
        (band[0], band[1]) if isinstance(band, list | tuple) and len(band) == 2 else (None, None)
    )
    return {"mean": float(mean), "lo": lo, "hi": hi}


_LAB = re.compile(r"(?i)^lab0*(\d{1,3})(?:-|$)")


def lab_number(name: str | None) -> int | None:
    """The lab an experiment name files under: `lab07-rerank`, `lab7-x` and `lab07` are lab 7."""
    m = _LAB.match(name or "")
    return int(m.group(1)) if m else None


def matches(name: str | None, prefix: str | None) -> bool:
    """Case-insensitive name prefix: `lab01-` keeps lab01-chunk-800 and drops lab10-mcp. A
    `labNN-` prefix also keeps the other spellings of that lab (`lab1-x`, `lab01`), the ones
    the Curriculum files under it."""
    if not prefix:
        return True
    if not name:
        return False
    p = prefix.strip().lower()
    if name.lower().startswith(p):
        return True
    lab = re.fullmatch(r"lab0*(\d{1,3})-", p)
    return lab is not None and lab_number(name) == int(lab.group(1))


def lab_prefixes(names: list[str]) -> list[str]:
    """One `labNN-` chip per lab among the experiment names, in lab order: `lab2-y`, `lab02-z`
    and `lab02` all fall under `lab02-`."""
    found = {n for name in names if (n := lab_number(name)) is not None}
    return [f"lab{n:02d}-" for n in sorted(found)]


def build_history(
    runs: list[tuple[str, str, list[dict[str, Any]], dict[str, Any] | None]],
    baseline: dict[str, Any] | None = None,
    prefix: str | None = None,
    dataset: str | None = None,
    engine: str | None = None,
) -> list[Group]:
    """Groups from `(run name, kind, results, experiment record)` tuples.

    Groups are ordered by dataset (most runs first), then by their most recent run (newest
    first); points in each group are in time order, oldest first.
    """
    groups: dict[tuple[str, str, int], Group] = {}
    for name, kind, results, record in runs:
        record = record or (results[0].get("experiment") if results else None) or {}
        exp = record.get("name")
        if not exp or not matches(exp, prefix):
            continue
        git = record.get("git") or {}
        for i, r in enumerate(results):
            if dataset and r.get("dataset") != dataset:
                continue
            if engine and r.get("label") != engine:
                continue
            rkind = r.get("kind") if r.get("kind") in HISTORY_METRICS else "golden"
            k = _k(r)
            keys = [_at_k(m, k) for m in HISTORY_METRICS[rkind]]
            summary = r.get("summary") or {}
            key = (r.get("dataset") or "?", r.get("label") or "?", k)
            group = groups.get(key)
            if group is None:
                group = groups[key] = Group(key[0], key[1], rkind, keys, [])
            group.points.append(
                Point(
                    run=name,
                    index=i,
                    kind=kind,
                    created=r.get("created") or record.get("created") or "",
                    experiment=exp,
                    note=record.get("note") or "",
                    model=r.get("chat_model"),
                    commit=git.get("commit"),
                    dirty=git.get("dirty"),
                    cases=int(summary.get("cases") or 0),
                    metrics={m: _value(summary, m) for m in keys},
                )
            )
    out = []
    for (_ds, _label, k), group in groups.items():
        group.points.sort(key=lambda p: (p.created, p.run, p.index))
        group.baseline = pick_baseline(baseline or {}, group, k)
        out.append(group)
    # Datasets with the most runs first (usually the main golden set), then by name; within a
    # dataset the most recently active engine first.
    runs_per_dataset: Counter[str] = Counter()
    for g in out:
        runs_per_dataset[g.dataset] += len(g.points)
    out.sort(key=lambda g: g.last, reverse=True)
    out.sort(key=lambda g: (-runs_per_dataset[g.dataset], g.dataset))
    return out


def pick_baseline(baseline: dict[str, Any], group: Group, k: int = 5) -> Baseline | None:
    """The baseline entry for the group's engine and dataset at its top-k.

    Baselines are keyed by case count as well. Prefer the count most of the group's runs used
    (so the line is a like-for-like reference), then the latest run's count, then the largest.
    """
    suffix = f"/k{k}" if k != 5 else ""
    head = f"{group.engine}/{group.dataset}/"
    entries: dict[int, tuple[str, dict[str, Any]]] = {}
    for key, entry in baseline.items():
        if not key.startswith(head) or not isinstance(entry, dict):
            continue
        rest = key[len(head) :]
        count, _, tail = rest.partition("/")
        if not count.isdigit() or ("/" + tail if tail else "") != suffix:
            continue
        entries[int(count)] = (key, entry)
    if not entries:
        return None
    counts = Counter(p.cases for p in group.points if p.cases in entries)
    if counts:
        best = max(counts.values())
        tied = {c for c, n in counts.items() if n == best}
        latest = group.points[-1].cases
        chosen = latest if latest in tied else max(tied)
    else:
        chosen = max(entries)
    key, entry = entries[chosen]
    summary = {**(entry.get("metrics") or {}), "intervals": entry.get("intervals") or {}}
    return Baseline(
        key=key,
        cases=int(entry.get("cases") or chosen),
        created=entry.get("created"),
        experiment=entry.get("experiment"),
        metrics={m: _value(summary, m) for m in group.metrics},
    )


def by_dataset(groups: list[Group]) -> list[tuple[str, list[Group]]]:
    """Groups split into dataset sections, keeping `build_history`'s order."""
    sections: dict[str, list[Group]] = {}
    for g in groups:
        sections.setdefault(g.dataset, []).append(g)
    return list(sections.items())
