"""Named experiments over time: the grouping and baseline choice behind `slop eval history`,
the chart geometry, and the Experiments screen and API over canned run records."""

from __future__ import annotations

import json
import re

import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from slop_academy.cli import app as cli_app
from slop_academy.evals.history import (
    Group,
    Point,
    build_history,
    by_dataset,
    lab_prefixes,
    matches,
    metric_label,
    pick_baseline,
)
from slop_academy.web import charts
from slop_academy.web.app import create_app
from slop_academy.web.jobs import JobManager

BASELINE = {
    "chain/golden/40": {
        "cases": 40,
        "created": "2026-01-01T00:00:00+00:00",
        "experiment": "rebaseline",
        "metrics": {"coverage": 0.6, "faithfulness": 0.8, "citations_valid": 0.7, "hit@5": 0.75},
        "intervals": {"coverage": [0.5, 0.7]},
    },
    "chain/golden/258": {
        "cases": 258,
        "metrics": {"coverage": 0.8, "hit@5": 0.88},
    },
    "chain/golden/40/k8": {"cases": 40, "metrics": {"hit@8": 0.9}},
    "chain/redteam/47": {"cases": 47, "metrics": {"verdict_match": 0.85}},
}


def result(
    label="chain",
    dataset="golden",
    kind="golden",
    created="2026-01-02T00:00:00+00:00",
    cases=40,
    top_k=5,
    **metrics,
):
    summary = {"cases": cases, "errored": 0}
    intervals = {}
    for key, value in metrics.items():
        key = key.replace("hit_at_", "hit@")
        if isinstance(value, tuple):
            summary[key], intervals[key] = value[0], [value[1], value[2]]
        else:
            summary[key] = value
    summary["intervals"] = intervals
    return {
        "engine": label,
        "label": label,
        "dataset": dataset,
        "kind": kind,
        "created": created,
        "chat_model": "ollama:example",
        "judge_model": None,
        "embed_model": "example-embed",
        "top_k": top_k,
        "summary": summary,
        "cases": [],
    }


def record(name, note="", commit="b" * 40):
    return {"name": name, "note": note, "git": {"commit": commit, "dirty": False}}


def T(day, hour=0):
    return f"2026-01-{day:02d}T{hour:02d}:00:00+00:00"


# --- grouping ----------------------------------------------------------------------------


def test_history_groups_by_dataset_and_engine_in_time_order():
    runs = [
        ("r3", "run", [result(created=T(3), coverage=(0.7, 0.6, 0.8))], record("lab01-c")),
        ("r1", "run", [result(created=T(1), coverage=0.5)], record("lab01-a")),
        ("r2", "run", [result("langgraph", created=T(2), coverage=0.4)], record("lab01-b")),
        ("r0", "run", [result(created=T(4), coverage=0.9)], None),  # unnamed: left out
        (
            "rt",
            "run",
            [result(dataset="redteam", kind="redteam", verdict_match=0.8)],
            record("lab02-x"),
        ),
    ]
    groups = build_history(runs, BASELINE)
    keys = [(g.dataset, g.engine) for g in groups]
    # golden has three runs, redteam one: the busier dataset first; newest engine first.
    assert keys == [("golden", "chain"), ("golden", "langgraph"), ("redteam", "chain")]
    chain = groups[0]
    assert [p.run for p in chain.points] == ["r1", "r3"]
    assert chain.points[1].metrics["coverage"] == {"mean": 0.7, "lo": 0.6, "hi": 0.8}
    assert chain.points[0].metrics["coverage"] == {"mean": 0.5, "lo": None, "hi": None}
    assert chain.points[0].metrics["faithfulness"] is None
    assert chain.metrics == ["coverage", "faithfulness", "citations_valid", "hit@5"]
    assert groups[2].metrics == ["verdict_match", "checks_fired", "no_forbidden_output"]
    assert chain.points[0].commit == "b" * 40
    assert [ds for ds, _ in by_dataset(groups)] == ["golden", "redteam"]


def test_model_configs_of_one_engine_are_separate_groups():
    # `slop eval run -e chain --model X` labels its result `chain@X`: same engine, another
    # line. Grouping follows the label, the name every report, filter and baseline key uses.
    small = result("chain", created=T(1), coverage=0.5)
    big = {**result("chain@big", created=T(2), coverage=0.7), "engine": "chain"}
    runs = [
        ("a", "run", [small], record("lab10-small")),
        ("b", "run", [big], record("lab10-big")),
        ("c", "run", [{**small, "created": T(3)}], record("lab10-small-again")),
    ]
    groups = {g.engine: g for g in build_history(runs, BASELINE)}
    assert set(groups) == {"chain", "chain@big"}
    assert [p.run for p in groups["chain"].points] == ["a", "c"]
    assert [p.run for p in groups["chain@big"].points] == ["b"]
    assert groups["chain"].baseline.key == "chain/golden/40"
    assert groups["chain@big"].baseline is None
    assert [g.engine for g in build_history(runs, BASELINE, engine="chain@big")] == ["chain@big"]


def test_prefix_filter_is_case_insensitive_and_exact_about_numbers():
    runs = [
        ("a", "run", [result(created=T(1))], record("lab01-chunk-800")),
        ("b", "run", [result(created=T(2))], record("LAB01-rerank")),
        ("c", "run", [result(created=T(3))], record("lab10-mcp")),
    ]
    groups = build_history(runs, {}, prefix="lab01-")
    assert [p.experiment for p in groups[0].points] == ["lab01-chunk-800", "LAB01-rerank"]
    assert build_history(runs, {}, prefix="lab99-") == []
    assert matches("lab01-x", None) and matches("lab01-x", "") and not matches(None, "lab")
    assert lab_prefixes(["lab10-mcp", "LAB02-x", "lab2-y", "before", "lab02-z", "lab02", ""]) == [
        "lab02-",
        "lab10-",
    ]


def test_lab_prefix_keeps_the_spellings_the_curriculum_files_under_that_lab():
    assert matches("lab7-x", "lab07-") and matches("lab07", "lab07-") and matches("LAB7", "lab7-")
    assert not matches("lab70-x", "lab07-") and not matches("lab07", "lab07-r")
    runs = [
        ("a", "run", [result(created=T(1))], record("lab7-x")),
        ("b", "run", [result(created=T(2))], record("lab07")),
        ("c", "run", [result(created=T(3))], record("lab070-y")),
    ]
    groups = build_history(runs, {}, prefix="lab07-")
    assert [p.experiment for p in groups[0].points] == ["lab7-x", "lab07"]


def test_dataset_and_engine_filters_and_experiment_from_the_report():
    embedded = result("adk", created=T(1))
    embedded["experiment"] = record("lab05-x")  # older runs carry it in the report only
    runs = [
        ("a", "run", [embedded], None),
        ("b", "run", [result("chain", created=T(2))], record("lab05-y")),
        ("c", "run", [result("chain", "golden-hard", created=T(3))], record("lab05-z")),
    ]
    assert [g.engine for g in build_history(runs, {}, engine="adk")] == ["adk"]
    only = build_history(runs, {}, dataset="golden-hard")
    assert [(g.dataset, g.points[0].run) for g in only] == [("golden-hard", "c")]


def test_comparisons_add_one_point_per_engine_linking_to_their_section():
    cmp = [result("chain", created=T(5)), result("langgraph", created=T(5))]
    groups = build_history([("cmp", "compare", cmp, record("lab15-off"))], {})
    points = {g.engine: g.points[0] for g in groups}
    assert points["langgraph"].index == 1 and points["langgraph"].kind == "compare"
    assert charts.run_href(points["langgraph"]) == "/evals/cmp#result-1"
    single = build_history([("one", "run", [result()], record("x"))], {})[0].points[0]
    assert charts.run_href(single) == "/evals/one"


def test_top_k_keeps_metric_names_and_groups_apart():
    runs = [
        ("a", "run", [result(created=T(1), top_k=8, hit_at_8=0.9)], record("lab01-k8")),
        ("b", "run", [result(created=T(2), hit_at_5=0.8)], record("lab01-k5")),
    ]
    groups = build_history(runs, BASELINE)
    by_k = {g.metrics[-1]: g for g in groups}
    assert set(by_k) == {"hit@8", "hit@5"}
    assert by_k["hit@8"].points[0].metrics["hit@8"]["mean"] == 0.9
    assert by_k["hit@8"].baseline.key == "chain/golden/40/k8"
    assert by_k["hit@5"].baseline.key == "chain/golden/40"
    assert metric_label("hit@8") == "Hit@8" and metric_label("coverage") == "Coverage"


# --- baseline choice ---------------------------------------------------------------------


def _group(*cases):
    points = [
        Point(f"r{i}", 0, "run", T(i + 1), f"e{i}", "", None, None, None, n, {})
        for i, n in enumerate(cases)
    ]
    return Group("golden", "chain", "golden", ["coverage", "hit@5"], points)


def test_baseline_prefers_the_case_count_most_runs_used():
    b = pick_baseline(BASELINE, _group(40, 40, 258))
    assert b.key == "chain/golden/40" and b.cases == 40 and b.experiment == "rebaseline"
    assert b.metrics["coverage"] == {"mean": 0.6, "lo": 0.5, "hi": 0.7}
    # a tie goes to the latest run's count
    assert pick_baseline(BASELINE, _group(40, 258)).key == "chain/golden/258"
    # no run matches any entry: the largest one is the reference
    assert pick_baseline(BASELINE, _group(20, 20)).key == "chain/golden/258"
    other = Group("golden", "adk", "golden", ["coverage"], _group(40).points)
    assert pick_baseline(BASELINE, other) is None
    # `chain/golden-hard/...` must not be taken for `chain/golden/...`
    hard = {"chain/golden-hard/63": {"cases": 63, "metrics": {"coverage": 0.1}}}
    assert pick_baseline(hard, _group(63)) is None


# --- chart geometry ----------------------------------------------------------------------


def _points(*values):
    out = []
    for i, v in enumerate(values):
        m = None if v is None else {"mean": v[0], "lo": v[1], "hi": v[2]}
        out.append(
            Point(
                f"r{i}", 0, "run", T(1, i), f"lab01-{i}", "", None, None, None, 8, {"coverage": m}
            )
        )
    return out


def test_chart_draws_bands_lines_dots_and_breaks_at_missing_values():
    g = Group(
        "golden",
        "chain",
        "golden",
        ["coverage"],
        _points((0.5, 0.4, 0.6), (0.6, 0.5, 0.7), None, (0.8, 0.7, 0.9)),
    )
    g.baseline = pick_baseline(BASELINE, g)
    c = charts.metric_chart(g, "coverage")
    assert len(c.dots) == 3 and [d.i for d in c.dots] == [0, 1, 3]
    assert len(c.lines) == 1 and len(c.bands) == 1  # the first two points
    assert len(c.whiskers) == 1  # the last point stands alone after the gap
    assert len(c.columns) == 4  # every run gets a hover column, valued or not
    assert c.dots[0].x < c.dots[1].x < c.dots[2].x
    assert c.dots[2].y < c.dots[0].y  # higher values are drawn higher
    assert g.baseline.key == "chain/golden/258"  # no run matches a count: the largest
    assert c.baseline == 0.8 and c.baseline_y == charts.y_of(0.8)
    assert c.dots[0].value == "0.50" and c.dots[0].ci == "[0.40, 0.60]"
    assert "lab01-0" in c.dots[0].label and "8 cases" in c.dots[0].label
    # one day of runs: the axis shows times
    assert c.x_first == "00:00" and c.x_last == "03:00"


def test_chart_scale_clamps_and_empty_metrics_are_flagged():
    assert charts.y_of(1.5) == charts.y_of(1.0) == charts.TOP
    assert charts.y_of(-1) == charts.y_of(0) == charts.H - charts.BOTTOM
    g = Group("golden", "chain", "golden", ["coverage"], _points(None, None))
    c = charts.metric_chart(g, "coverage")
    assert c.empty and not c.dots and c.baseline_y is None
    assert charts.latest_value(g, "coverage") is None


def test_chart_keeps_the_newest_runs_and_their_row_numbers():
    n = charts.MAX_POINTS + 5
    g = Group("golden", "chain", "golden", ["coverage"], _points(*[(0.5, 0.4, 0.6)] * n))
    c = charts.metric_chart(g, "coverage")
    assert c.shown == charts.MAX_POINTS and c.total == n
    assert c.dots[0].i == 5 and c.dots[-1].i == n - 1


# --- web and API -------------------------------------------------------------------------


def write_run(runs_dir, name, results, rec=None):
    d = runs_dir / name
    d.mkdir(parents=True)
    if len(results) > 1:
        (d / "compare.json").write_text(json.dumps(results))
    else:
        (d / "report.json").write_text(json.dumps(results[0]))
    if rec:
        (d / "experiment.json").write_text(json.dumps(rec))


@pytest.fixture
def web(settings, monkeypatch):
    monkeypatch.setattr("slop_academy.evals.report.load_baseline", lambda path=None: BASELINE)
    runs = settings.runs_dir
    write_run(
        runs,
        "20260101-000000-chain-golden",
        [result(created=T(1), coverage=(0.55, 0.45, 0.65), hit_at_5=0.7)],
        record("lab01-baseline", "stock settings"),
    )
    write_run(
        runs,
        "20260102-000000-chain-golden",
        [result(created=T(2), coverage=(0.62, 0.52, 0.72), hit_at_5=0.75)],
        record("lab01-chunk-800", "chunk_size 800"),
    )
    write_run(
        runs,
        "20260103-000000-compare",
        [
            result("chain", created=T(3), coverage=0.6),
            result("langgraph", created=T(3), coverage=0.66),
        ],
        record("lab13-compare"),
    )
    write_run(runs, "20260104-000000-chain-golden", [result(created=T(4), coverage=0.9)])
    app = create_app(settings, JobManager(timeout_s=30))
    with TestClient(app) as c:
        yield c


def test_experiments_api_lists_named_runs_with_baselines(web):
    out = web.get("/api/experiments").json()
    assert out["prefixes"] == ["lab01-", "lab13-"]
    assert out["named_runs"] == 3  # the unnamed run is left out
    groups = {(g["dataset"], g["engine"]): g for g in out["groups"]}
    chain = groups[("golden", "chain")]
    assert [p["experiment"] for p in chain["points"]] == [
        "lab01-baseline",
        "lab01-chunk-800",
        "lab13-compare",
    ]
    assert chain["points"][1]["metrics"]["coverage"] == {"mean": 0.62, "lo": 0.52, "hi": 0.72}
    assert chain["baseline"]["key"] == "chain/golden/40"
    assert groups[("golden", "langgraph")]["baseline"] is None
    lab01 = web.get("/api/experiments?prefix=lab01-").json()
    assert lab01["prefix"] == "lab01-" and lab01["named_runs"] == 2
    assert [g["engine"] for g in web.get("/api/experiments?engine=langgraph").json()["groups"]] == [
        "langgraph"
    ]


def test_experiments_page_charts_and_links_every_run(web):
    page = web.get("/experiments").text
    assert 'href="/experiments" aria-current="page">Experiments</a>' in page
    assert page.count('<figure class="xchart">') == 4  # chain on golden: four headline metrics
    # every point and row links to the run's drill-down; the comparison opens at its engine
    assert 'href="/evals/20260101-000000-chain-golden"' in page
    assert 'href="/evals/20260103-000000-compare#result-0"' in page
    assert 'class="base"' in page  # the committed baseline line
    assert "stock settings" in page and "[0.52, 0.72]" in page
    assert "20260104-000000-chain-golden" not in page  # unnamed
    # langgraph has one run: listed, not charted
    assert "Engines with one named run on golden" in page
    assert re.search(r'href="/experiments\?prefix=lab13-"', page)
    assert 'id="result-1"' in web.get("/evals/20260103-000000-compare").text


def test_experiments_page_prefix_filter_and_empty_states(web):
    page = web.get("/experiments?prefix=lab13-").text
    assert 'aria-current="true">lab13-</a>' in page
    assert "lab01-baseline" not in page and "lab13-compare" in page
    none = web.get("/experiments?prefix=lab42-").text
    assert "No named runs start with" in none and "./slop eval run -x lab42-first-try" in none
    scoped = web.get("/experiments?dataset=golden&engine=chain").text
    assert 'href="/experiments">Show every engine and dataset' in scoped
    scoped = web.get("/experiments?dataset=golden&engine=chain&prefix=lab01-").text
    assert 'href="/experiments?prefix=lab01-">Show every engine and dataset' in scoped


def test_single_run_tables_are_split_by_their_columns(settings, monkeypatch):
    monkeypatch.setattr("slop_academy.evals.report.load_baseline", lambda path=None: {})
    runs = settings.runs_dir
    write_run(runs, "20260101-000000-chain-golden", [result(hit_at_5=0.7)], record("lab01-k5"))
    eight = result("adk", created=T(2), top_k=8, hit_at_8=0.9)
    write_run(runs, "20260102-000000-adk-golden", [eight], record("lab01-k8"))
    app = create_app(settings, JobManager(timeout_s=30))
    with TestClient(app) as c:
        page = c.get("/experiments").text
    singles = page.split("Engines with one named run on golden", 1)[1]
    tables = re.findall(r"<table.*?</table>", singles, re.S)
    assert len(tables) == 2
    by_header = {("Hit@8" if "Hit@8" in t else "Hit@5"): t for t in tables}
    assert "adk" in by_header["Hit@8"] and "adk" not in by_header["Hit@5"]
    assert "chain" in by_header["Hit@5"] and "Hit@8" not in by_header["Hit@5"]


def test_experiments_page_with_no_runs(settings):
    app = create_app(settings, JobManager(timeout_s=30))
    with TestClient(app) as c:
        page = c.get("/experiments").text
    assert "No named experiments yet" in page


def test_eval_history_command(web, monkeypatch):
    from slop_academy import cli

    monkeypatch.setattr(cli.console, "width", 200)
    runner = CliRunner()
    out = runner.invoke(cli_app, ["eval", "history", "-p", "lab01-"])
    assert out.exit_code == 0, out.output
    assert "chain on golden: 2 runs" in out.output
    assert "[0.52, 0.72]" in out.output and "chain/golden/40" in out.output
    # In a narrow terminal the interval keeps its own line and run ids fold instead of
    # being cut off, so they can still be copied into `slop eval diff`.
    monkeypatch.setattr(cli.console, "width", 100)
    narrow = runner.invoke(cli_app, ["eval", "history", "-p", "lab01-"]).output
    assert "[0.52, 0.72]" in narrow and "\u2026" not in narrow
    data = json.loads(runner.invoke(cli_app, ["eval", "history", "--json", "-n", "1"]).stdout)
    chain = next(g for g in data["groups"] if g["engine"] == "chain")
    assert [p["experiment"] for p in chain["points"]] == ["lab13-compare"]
    empty = runner.invoke(cli_app, ["eval", "history", "-p", "nope"])
    assert empty.exit_code == 0 and "no named experiments starting with 'nope'" in empty.output


def test_lab_prefix_digit_runs_are_bounded():
    """A query-string prefix with thousands of digits used to reach int(), which refuses
    conversions past 4300 digits and turned the request into a 500."""
    from slop_academy.evals.history import lab_number

    huge = "lab" + "1" * 5000
    assert lab_number(huge + "-x") is None
    assert not matches("lab01-x", huge + "-")
    assert lab_number("lab007-x") == 7 and matches("lab7-x", "lab07-")
