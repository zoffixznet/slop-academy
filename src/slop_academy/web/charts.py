"""Geometry for the Experiments screen's inline-SVG charts.

One small chart per headline metric: runs evenly spaced in time order along x, a fixed 0 to 1
scale on y (every headline metric is a rate or a score, so charts read against each other), the
mean as a line with dots, its 95% interval as a band, and the committed baseline as a
reference line. The template draws what this module computes, so the arithmetic is tested
without a browser.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from ..evals.history import Group, Point

W, H = 260, 156
LEFT, RIGHT, TOP, BOTTOM = 30, 10, 12, 24
MAX_POINTS = 60  # the newest runs drawn per chart; the table lists every run


@dataclass
class Dot:
    i: int  # position in the group's point list (shared by every chart and the table row)
    x: float
    y: float
    href: str
    label: str  # accessible name: what the point is and its value
    value: str = ""  # the mean, formatted
    ci: str = ""  # the interval, formatted, or empty
    name: str = ""  # experiment name
    date: str = ""
    cases: int = 0


@dataclass
class Chart:
    metric: str
    w: int = W
    h: int = H
    left: int = LEFT
    right: float = W - RIGHT
    top: int = TOP
    bottom: float = H - BOTTOM
    grid: list[tuple[float, str]] = field(default_factory=list)
    lines: list[str] = field(default_factory=list)  # polyline point lists, one per unbroken run
    bands: list[str] = field(default_factory=list)  # polygon point lists for the intervals
    whiskers: list[tuple[float, float, float]] = field(default_factory=list)  # x, y_hi, y_lo
    dots: list[Dot] = field(default_factory=list)
    columns: list[tuple[int, float, float]] = field(default_factory=list)  # i, x0, width
    baseline_y: float | None = None
    baseline: float | None = None
    x_first: str = ""
    x_last: str = ""
    shown: int = 0
    total: int = 0
    empty: bool = False


def y_of(value: float) -> float:
    value = min(1.0, max(0.0, value))
    return round(H - BOTTOM - value * (H - BOTTOM - TOP), 2)


def short_date(created: str, fmt: str = "%d %b") -> str:
    try:
        return datetime.fromisoformat(created).strftime(fmt)
    except ValueError:
        return created[:10]


def short_time(created: str) -> str:
    """`22 Oct 01:40`: a table cell's worth of timestamp."""
    return short_date(created, "%d %b %H:%M")


def fmt(v: float | None) -> str:
    return "-" if v is None else f"{v:.2f}"


def run_href(point: Point) -> str:
    """The run's drill-down; a comparison opens at this engine's section."""
    href = f"/evals/{point.run}"
    return href + f"#result-{point.index}" if point.kind == "compare" else href


def point_label(point: Point, metric: str, value: dict[str, float | None] | None) -> str:
    from ..evals.history import metric_label

    if value is None:
        reading = "no value"
    else:
        ci = f" [{fmt(value['lo'])}, {fmt(value['hi'])}]" if value.get("lo") is not None else ""
        reading = f"{fmt(value['mean'])}{ci}"
    return (
        f"{metric_label(metric)} {reading}: {point.experiment}, "
        f"{point.created[:10]}, {point.cases} cases"
    )


def metric_chart(group: Group, metric: str) -> Chart:
    points = group.points[-MAX_POINTS:]
    offset = len(group.points) - len(points)
    chart = Chart(metric=metric, shown=len(points), total=len(group.points))
    chart.grid = [(y_of(v), label) for v, label in ((0.0, "0"), (0.5, "0.5"), (1.0, "1"))]
    span = chart.right - chart.left
    n = len(points)
    step = span / n if n else span
    xs = [round(chart.left + step * (j + 0.5), 2) for j in range(n)]
    for j in range(n):
        chart.columns.append((offset + j, round(chart.left + step * j, 2), round(step, 2)))
    segment: list[tuple[float, float, float, float]] = []  # x, y, y_hi, y_lo

    def close() -> None:
        if len(segment) >= 2:
            chart.lines.append(" ".join(f"{x},{y}" for x, y, _, _ in segment))
            upper = [f"{x},{hi}" for x, _, hi, _ in segment]
            lower = [f"{x},{lo}" for x, _, _, lo in reversed(segment)]
            chart.bands.append(" ".join(upper + lower))
        elif segment:
            x, _, hi, lo = segment[0]
            chart.whiskers.append((x, hi, lo))
        segment.clear()

    for j, point in enumerate(points):
        value = point.metrics.get(metric)
        if value is None or value.get("mean") is None:
            close()
            continue
        mean = value["mean"]
        lo = value["lo"] if value.get("lo") is not None else mean
        hi = value["hi"] if value.get("hi") is not None else mean
        y = y_of(mean)
        segment.append((xs[j], y, y_of(hi), y_of(lo)))
        ci = f"[{fmt(value['lo'])}, {fmt(value['hi'])}]" if value.get("lo") is not None else ""
        chart.dots.append(
            Dot(
                offset + j,
                xs[j],
                y,
                run_href(point),
                point_label(point, metric, value),
                value=fmt(mean),
                ci=ci,
                name=point.experiment,
                date=point.created[:16].replace("T", " "),
                cases=point.cases,
            )
        )
    close()
    chart.empty = not chart.dots
    base = (group.baseline.metrics.get(metric) if group.baseline else None) or {}
    if base.get("mean") is not None:
        chart.baseline_y = y_of(base["mean"])
        chart.baseline = base["mean"]
    if points:
        first, last = points[0].created, points[-1].created
        # Runs all on one day are told apart by the time; the card header has the date.
        axis = "%H:%M" if short_date(first) == short_date(last) else "%d %b"
        chart.x_first = short_date(first, axis)
        chart.x_last = short_date(last, axis)
    return chart


def latest_value(group: Group, metric: str) -> dict[str, Any] | None:
    """The newest run's reading of a metric, for the chart's caption."""
    for point in reversed(group.points):
        value = point.metrics.get(metric)
        if value is not None and value.get("mean") is not None:
            return value
    return None
