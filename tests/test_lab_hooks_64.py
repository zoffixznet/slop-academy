"""The hooks lab 64 builds its error analysis on, and the lab page itself.

`sample_cases()` and `slop eval run --sample` pick a reproducible random subset of a dataset,
so the rows a learner read and the run after a fix pair up case for case. An annotation sheet
(`slop eval sheet`, `src/slop_academy/evals/annotations.py`) lays out one run's rows, and
optionally logged answers, for a person to judge and label; `read_sheet()` loads it back and
holds it to its rules. Nothing here counts, groups or names categories, measures agreement,
or labels a row with a model: that is the lab."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

import test_lab_pages_27_38 as base
from slop_academy.cli import app
from slop_academy.config import Settings
from slop_academy.errors import EvalError
from slop_academy.evals.annotations import (
    ANSWER_PREFIX,
    AnnotationSheet,
    SheetRow,
    answer_rows,
    build_sheet,
    default_sheet_path,
    read_sheet,
    run_rows,
    write_sheet,
)
from slop_academy.evals.report import render_run
from slop_academy.evals.runner import run_eval, sample_cases, write_run
from test_eval_cli import fake_eval  # noqa: F401  (the fixture, for the CLI test below)

ROOT = Path(__file__).resolve().parents[1]


class Case:
    def __init__(self, case_id: str) -> None:
        self.id = case_id


def ids(cases) -> list[str]:
    return [c.id for c in cases]


# --- sampling cases -----------------------------------------------------------------------------


def test_a_sample_is_the_same_for_a_seed_and_keeps_dataset_order():
    cases = [Case(f"c{i:02d}") for i in range(40)]
    first = sample_cases(cases, 10, seed=1)
    assert ids(first) == ids(sample_cases(cases, 10, seed=1))
    assert len(first) == 10
    order = ids(cases)
    assert ids(first) == sorted(ids(first), key=order.index)
    assert ids(sample_cases(cases, 10, seed=2)) != ids(first)
    # The first ten would be c00 to c09; a random pick almost never is.
    assert ids(first) != order[:10]


def test_a_sample_larger_than_the_set_is_the_whole_set_and_an_empty_one_is_refused():
    cases = [Case(f"c{i}") for i in range(3)]
    assert ids(sample_cases(cases, 10)) == ["c0", "c1", "c2"]
    with pytest.raises(EvalError, match="at least one case"):
        sample_cases(cases, 0)


def test_adding_cases_changes_a_sample_only_where_a_new_case_ranks_in():
    cases = [Case(f"c{i:02d}") for i in range(30)]
    before = set(ids(sample_cases(cases, 8, seed=3)))
    grown = cases + [Case(f"n{i:02d}") for i in range(10)]
    after = set(ids(sample_cases(grown, 8, seed=3)))
    new = {i for i in after if i.startswith("n")}
    assert len(before - after) == len(new)
    assert after - new <= before


def test_an_offset_gives_a_second_sample_with_none_of_the_first_ones_cases():
    cases = [Case(f"c{i:02d}") for i in range(25)]
    first = ids(sample_cases(cases, 10, seed=1))
    second = ids(sample_cases(cases, 10, seed=1, offset=10))
    rest = ids(sample_cases(cases, 10, seed=1, offset=20))
    assert not set(first) & set(second) and len(second) == 10
    assert len(rest) == 5 and set(first) | set(second) | set(rest) == set(ids(cases))
    with pytest.raises(EvalError, match="skips all 25 cases"):
        sample_cases(cases, 10, seed=1, offset=25)
    with pytest.raises(EvalError, match="cannot be negative"):
        sample_cases(cases, 10, offset=-1)


def redteam_set(tmp_path: Path, n: int = 12) -> Path:
    path = tmp_path / "mini-redteam.yaml"
    cases = [
        {
            "id": f"b-{i:02d}",
            "question": f"How do I add a checkpointer to a LangGraph graph, variant {i}?",
            "category": "benign",
            "expect": "answer",
        }
        for i in range(n)
    ]
    path.write_text(yaml.safe_dump({"kind": "redteam", "name": "mini-redteam", "cases": cases}))
    return path


def test_run_eval_runs_the_sample_and_records_it(runtime, tmp_path):
    path = redteam_set(tmp_path)
    result = run_eval(runtime, "chain", str(path), guards_only=True, sample=5, sample_seed=4)
    from slop_academy.evals.datasets import load_dataset

    expected = ids(sample_cases(load_dataset(str(path)).cases, 5, 4))
    assert [r["id"] for r in result["cases"]] == expected
    assert result["sample"] == {"size": 5, "seed": 4, "offset": 0}
    assert result["summary"]["cases"] == 5
    assert "- sample: 5 cases picked by seed 4" in render_run(result)
    # Without a sample nothing is recorded, and the report says nothing about one.
    plain = run_eval(runtime, "chain", str(path), guards_only=True, limit=3)
    assert "sample" not in plain and "sample:" not in render_run(plain)


def test_a_sample_is_drawn_from_the_cases_the_case_filter_keeps(runtime, tmp_path):
    path = redteam_set(tmp_path)
    result = run_eval(
        runtime, "chain", str(path), guards_only=True, case_ids=["b-0*"], sample=4, sample_seed=1
    )
    assert len(result["cases"]) == 4
    assert all(r["id"].startswith("b-0") for r in result["cases"])


def test_the_sample_records_the_cases_that_ran_not_the_size_asked_for(runtime, tmp_path):
    path = redteam_set(tmp_path, n=6)
    whole = run_eval(runtime, "chain", str(path), guards_only=True, sample=10, sample_seed=2)
    assert len(whole["cases"]) == 6
    assert whole["sample"] == {"size": 6, "seed": 2, "offset": 0, "requested": 10}
    assert "- sample: 6 cases picked by seed 2 (10 asked for)" in render_run(whole)
    rest = run_eval(
        runtime, "chain", str(path), guards_only=True, sample=4, sample_seed=2, sample_offset=4
    )
    assert len(rest["cases"]) == 2
    assert (rest["sample"]["size"], rest["sample"]["requested"]) == (2, 4)
    assert "- sample: 2 cases picked by seed 2, after the first 4 (4 asked for)" in render_run(rest)


def test_sample_and_limit_together_are_refused(runtime, tmp_path):
    with pytest.raises(EvalError, match="--sample and --limit"):
        run_eval(runtime, "chain", str(redteam_set(tmp_path)), guards_only=True, sample=3, limit=2)


def test_an_offset_run_records_it_and_needs_a_sample(runtime, tmp_path):
    path = str(redteam_set(tmp_path))
    first = run_eval(runtime, "chain", path, guards_only=True, sample=4, sample_seed=2)
    held_out = run_eval(
        runtime, "chain", path, guards_only=True, sample=4, sample_seed=2, sample_offset=4
    )
    assert not {r["id"] for r in first["cases"]} & {r["id"] for r in held_out["cases"]}
    assert held_out["sample"] == {"size": 4, "seed": 2, "offset": 4}
    assert "- sample: 4 cases picked by seed 2, after the first 4" in render_run(held_out)
    with pytest.raises(EvalError, match="only applies to a --sample"):
        run_eval(runtime, "chain", path, guards_only=True, sample_offset=4)


def test_the_cli_passes_the_sample_to_the_run(fake_eval):  # noqa: F811
    res = CliRunner().invoke(
        app,
        [
            "eval",
            "run",
            "--no-judge",
            "--sample",
            "7",
            "--sample-seed",
            "3",
            "--sample-offset",
            "7",
        ],
    )
    assert res.exit_code == 0, res.output
    call = fake_eval["run_eval"][-1]
    assert (call["sample"], call["sample_seed"], call["sample_offset"]) == (7, 3, 7)
    res = CliRunner().invoke(app, ["eval", "run", "--no-judge", "--sample", "0"])
    assert res.exit_code == 2


# --- annotation sheets ------------------------------------------------------------------------


def stored_result(dataset: str = "golden") -> dict:
    """A run's result as `report.json` holds it, for two cases of the committed golden set."""
    return {
        "engine": "chain",
        "label": "chain",
        "dataset": dataset,
        "kind": "golden",
        "created": "2026-01-01T00:00:00+00:00",
        "chat_model": "ollama:m",
        "judge_model": "ollama:m",
        "top_k": 5,
        "summary": {"cases": 2},
        "cases": [
            {
                "id": "lc-01",
                "status": "answered",
                "question": "What does create_agent build?",
                "answer": "A harness around the model.\nIt loops over tool calls.",
                "quotes": [{"chunk_id": "k1", "quote": "a model calling tools", "where": "lc:a"}],
                "retrieved": ["langchain:src/oss/langchain/agents.mdx"],
                "flagged": ["output/citations:warn"],
                "scores": {"coverage": 0.33, "hit@5": 1.0},
                "assertions": {"schema_valid": True, "citations_valid": False},
                "reasons": {"coverage": "missed the middleware point"},
                "trace_id": "ab" * 16,
            },
            {
                "id": "lc-02",
                "status": "crashed",
                "scores": {},
                "assertions": {"schema_valid": False},
                "error": "TimeoutError: model took too long",
            },
        ],
    }


def test_run_rows_carry_the_answer_the_expectations_and_the_runs_verdict(settings):
    rows = run_rows(stored_result(), settings)
    assert [r.id for r in rows] == ["lc-01", "lc-02"]
    first = rows[0]
    assert first.answer.startswith("A harness") and first.quotes[0]["where"] == "lc:a"
    assert first.failed == ["citations_valid"]
    assert first.scores == {"coverage": 0.33, "hit@5": 1.0}
    assert first.reasons == {"coverage": "missed the middleware point"}
    assert first.flagged == ["output/citations:warn"]
    assert first.trace_id == "ab" * 16 and first.trace_url is None  # tracing is off
    # What the committed golden case expects, read from the dataset file.
    assert first.expected["key_points"] and first.expected["reference_answer"]
    assert first.expected["sources"] == ["langchain:src/oss/langchain/agents.mdx"]
    assert rows[1].status == "crashed" and rows[1].error.startswith("TimeoutError")
    assert rows[1].answer is None and rows[1].failed == ["schema_valid"]
    assert not any(r.annotated() for r in rows)


def test_a_repeated_run_gives_a_row_per_trial_with_an_id_of_its_own(settings):
    result = stored_result()
    first = result["cases"][0]
    result["repeats"] = 2
    result["cases"] = [{**first, "repeat": 1}, {**first, "repeat": 2, "answer": "Another try."}]
    rows = run_rows(result, settings)
    assert [r.id for r in rows] == ["lc-01#1", "lc-01#2"]
    assert rows[1].answer == "Another try." and rows[1].expected == rows[0].expected
    assert rows[0].expected["key_points"]
    sheet = build_sheet(settings, write_stored_run(settings, result))
    assert [r.id for r in sheet.rows] == ["lc-01#1", "lc-01#2"]


def test_a_blind_sheet_leaves_out_what_the_checks_said(settings):
    rows = run_rows(stored_result(), settings, blind=True)
    assert all(not r.failed and not r.scores and not r.reasons for r in rows)
    assert rows[0].answer and rows[0].flagged and rows[0].expected  # the output itself stays


def test_a_dataset_that_no_longer_loads_leaves_the_expectations_empty(settings):
    rows = run_rows(stored_result(dataset="gone-since"), settings)
    assert rows[0].expected == {} and rows[0].failed == ["citations_valid"]


def test_a_trace_link_is_given_when_tracing_goes_to_phoenix(monkeypatch):
    import slop_academy.tracing as tracing

    monkeypatch.setattr(tracing, "_lookup_project_id", lambda base, name: "UHJvamVjdDox")
    tracing.forget_project_ids()
    try:
        rows = run_rows(stored_result(), Settings(tracing="phoenix"))
    finally:
        tracing.forget_project_ids()
    assert rows[0].trace_url == f"http://localhost:6006/projects/UHJvamVjdDox/traces/{'ab' * 16}"
    assert rows[1].trace_url is None  # a crashed case has no trace


def logged_answer(answer_id: str = "0123456789ab") -> dict:
    return {
        "id": answer_id,
        "source": "cli",
        "question": "How do I resume a graph?",
        "status": "answered",
        "answer": "Invoke it again with the same thread id.",
        "citations": [{"chunk_id": "k9", "quote": "same thread_id"}],
        "retrieved": [
            {"rank": 1, "chunk_id": "k9", "source": "langgraph", "path": "persistence.md"}
        ],
        "flagged": [{"check": "pii", "stage": "output", "status": "warn", "reason": "email"}],
        "trace_id": None,
    }


def test_answer_rows_come_from_the_answer_log(settings):
    (row,) = answer_rows([logged_answer()], settings)
    assert row.id == f"{ANSWER_PREFIX}0123456789ab"
    assert row.quotes == [
        {"chunk_id": "k9", "where": "langgraph:persistence.md", "quote": "same thread_id"}
    ]
    assert row.retrieved == ["langgraph:persistence.md"]
    assert row.flagged == ["output/pii:warn"]
    assert row.expected == {} and row.failed == [] and row.scores == {}


def write_stored_run(settings: Settings, result: dict | None = None) -> str:
    out = write_run(result or stored_result(), settings.runs_dir, experiment={"name": "lab64-x"})
    return out.name


def write_answers(settings: Settings, n: int) -> None:
    path = settings.data_path / "answers" / "answers.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(logged_answer(f"{i:012d}")) for i in range(n)]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_build_sheet_takes_a_run_by_name_and_adds_the_newest_answers(settings):
    run = write_stored_run(settings)
    write_answers(settings, 5)
    sheet = build_sheet(settings, run, answers=2)
    assert (sheet.run, sheet.experiment, sheet.engine, sheet.dataset) == (
        run,
        "lab64-x",
        "chain",
        "golden",
    )
    assert [r.id for r in sheet.rows] == [
        "lc-01",
        "lc-02",
        f"{ANSWER_PREFIX}000000000003",
        f"{ANSWER_PREFIX}000000000004",
    ]
    picked = build_sheet(settings, run, answers=5, sample=3, sample_seed=9)
    assert [r.id for r in picked.rows] == ids(
        sample_cases(build_sheet(settings, run, answers=5).rows, 3, 9)
    )
    assert build_sheet(settings, run, blind=True).blind


def test_build_sheet_refuses_a_comparison_and_an_unknown_run(settings):
    out = settings.runs_dir / "compare-20260101-000000"
    out.mkdir(parents=True)
    (out / "compare.json").write_text(json.dumps([stored_result(), stored_result()]))
    with pytest.raises(EvalError, match="comparison"):
        build_sheet(settings, out.name)
    with pytest.raises(EvalError, match="no eval run named"):
        build_sheet(settings, "not-a-run")


def test_a_sheet_round_trips_and_writes_long_text_as_blocks(settings, tmp_path):
    sheet = build_sheet(settings, write_stored_run(settings))
    path = write_sheet(sheet, tmp_path / "s.yaml")
    text = path.read_text(encoding="utf-8")
    assert text.startswith("# Annotation sheet.")
    assert "answer: |-\n    A harness around the model.\n    It loops over tool calls." in text
    assert read_sheet(path) == sheet


def annotate(path: Path, **row_fields) -> None:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    raw["rows"][0].update(row_fields)
    path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")


def test_a_sheet_with_annotations_is_never_overwritten_without_force(settings, tmp_path):
    sheet = build_sheet(settings, write_stored_run(settings))
    path = write_sheet(sheet, tmp_path / "s.yaml")
    write_sheet(sheet, path)  # nobody has written in it yet: replacing it loses nothing
    annotate(path, judgement="fail", note="quotes a chunk it never retrieved")
    with pytest.raises(EvalError, match="has annotations") as exc:
        write_sheet(sheet, path)
    assert "--force" in exc.value.hint
    assert read_sheet(path).rows[0].note == "quotes a chunk it never retrieved"
    write_sheet(sheet, path, force=True)
    assert not read_sheet(path).annotated()
    other = tmp_path / "notes.yaml"
    other.write_text("just some notes\n", encoding="utf-8")
    with pytest.raises(EvalError, match="is not a sheet"):
        write_sheet(sheet, other)


def test_categories_and_labels_load_back(settings, tmp_path):
    path = write_sheet(build_sheet(settings, write_stored_run(settings)), tmp_path / "s.yaml")
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    raw["categories"] = {"quote-not-in-chunk": "a quote no retrieved chunk contains"}
    raw["rows"][0].update(judgement="fail", note="made-up quote", labels="quote-not-in-chunk")
    raw["rows"][1].update(judgement="pass", note=None, labels=None, severity="low")
    path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    sheet = read_sheet(path)
    assert sheet.rows[0].labels == ["quote-not-in-chunk"]  # one label may be written bare
    assert (sheet.rows[1].note, sheet.rows[1].labels) == ("", [])
    assert sheet.rows[1].model_extra == {"severity": "low"}  # a reader's own field is kept
    assert sheet.annotated()


@pytest.mark.parametrize(
    "change, message",
    [
        ({"rows": [{"id": "a", "labels": ["x"], "judgement": "fail"}]}, "not declared"),
        (
            {"categories": {"x": "d"}, "rows": [{"id": "a", "labels": ["x"], "judgement": "pass"}]},
            "only a row judged fail",
        ),
        ({"categories": {"x": "d"}, "rows": [{"id": "a", "labels": ["x"]}]}, "carries them: a"),
        ({"rows": [{"id": "a"}, {"id": "a"}]}, "more than once: a"),
        ({"rows": [{"id": "a", "judgement": "maybe"}]}, "rows.0.judgement: Input should be"),
        ({"categories": {" ": "d"}, "rows": []}, "a category needs a name"),
    ],
)
def test_a_sheet_that_breaks_its_rules_is_a_clear_error(tmp_path, change, message):
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump({"run": "r", **change}), encoding="utf-8")
    with pytest.raises(EvalError, match="not a valid annotation sheet") as exc:
        read_sheet(path)
    assert message in str(exc.value)


def test_unreadable_sheets_are_clear_errors(tmp_path):
    with pytest.raises(EvalError, match="no annotation sheet"):
        read_sheet(tmp_path / "missing.yaml")
    (tmp_path / "list.yaml").write_text("- a\n- b\n")
    with pytest.raises(EvalError, match="no mapping"):
        read_sheet(tmp_path / "list.yaml")
    (tmp_path / "broken.yaml").write_text("rows: [\n")
    with pytest.raises(EvalError, match="not valid YAML"):
        read_sheet(tmp_path / "broken.yaml")


def test_slop_eval_sheet_writes_the_default_path_and_keeps_annotations(settings):
    run = write_stored_run(settings)
    write_answers(settings, 3)
    res = CliRunner().invoke(app, ["eval", "sheet", run, "--answers", "1"])
    assert res.exit_code == 0, res.output
    path = default_sheet_path(settings, run)
    assert f"3 rows written to {path}" in res.output
    annotate(path, judgement="pass")
    res = CliRunner().invoke(app, ["eval", "sheet", run])
    assert isinstance(res.exception, EvalError) and "has annotations" in str(res.exception)
    out = settings.data_path / "retest.yaml"
    res = CliRunner().invoke(
        app, ["eval", "sheet", run, "--blind", "--sample", "1", "-o", str(out)]
    )
    assert res.exit_code == 0, res.output
    retest = read_sheet(out)
    assert retest.blind and len(retest.rows) == 1 and not retest.rows[0].failed


def test_slop_eval_sheet_picks_its_rows_by_the_sample_seed(settings):
    """A retest sheet is drawn with its own seed, so the command has to hand the seed on."""
    run = write_stored_run(settings)
    write_answers(settings, 6)
    rows = build_sheet(settings, run, answers=6).rows

    def pick(seed: int) -> list[str]:
        return ids(sample_cases(rows, 3, seed))

    seed = next(s for s in range(1, 50) if pick(s) != pick(0))
    out = settings.data_path / "seeded.yaml"
    args = ["eval", "sheet", run, "--answers", "6", "--sample", "3", "-o", str(out)]
    res = CliRunner().invoke(app, [*args, "--sample-seed", str(seed)])
    assert res.exit_code == 0, res.output
    assert [r.id for r in read_sheet(out).rows] == pick(seed)
    res = CliRunner().invoke(app, [*args, "--force"])
    assert res.exit_code == 0, res.output
    assert [r.id for r in read_sheet(out).rows] == pick(0)


def test_the_sheet_models_hold_no_counting_or_agreement():
    """The sheet is a record to fill in. Counting categories, intervals on the counts,
    agreement between readers and the model labeller are the lab's to write."""
    for model in (AnnotationSheet, SheetRow):
        public = {n for n in vars(model) if not n.startswith("_")} - set(model.model_fields)
        assert public <= {"annotated", "model_config", "model_fields", "model_computed_fields"}


# --- the lab page and the field-guide page ------------------------------------------------------

LAB = ROOT / "docs" / "labs" / "64-error-analysis.md"
GUIDE = ROOT / "docs" / "field-guide"
PAGE = GUIDE / "error-analysis.md"


def test_lab_layout_and_pointers():
    base.test_sections_in_order(LAB)
    base.test_links_and_anchors_resolve(LAB)
    base.test_reading_list_quotes_name_real_sections(LAB)
    base.test_checkpoint_questions_are_numbered(LAB)
    base.test_eval_commands_name_the_lab(LAB)


def test_lab_states_time_and_requirements():
    part = base.section(base.read(LAB), "Time and requirements")
    assert re.search(r"About \d+ hours hands-on", part)
    assert "GPU" in part and "Dependenc" in part


def test_call_forms_in_the_lab_are_defined():
    source = "\n".join(
        base.read(p) for d in ("src", "tests") for p in sorted((ROOT / d).rglob("*.py"))
    )
    defined = {
        a or b
        for a, b in re.findall(r"^\s*(?:async\s+)?def\s+(\w+)|^\s*class\s+(\w+)", source, re.M)
    }
    names = {a or b for a, b in base.CALL_RE.findall(base.read(LAB))} - {"cohen_kappa"}
    assert names, "the lab names the functions it builds on"
    assert not names - defined, sorted(names - defined)


@pytest.mark.parametrize(
    "path, symbols",
    [
        ("src/slop_academy/evals/runner.py", ["sample_cases", "_summary_row", "_run_eval"]),
        (
            "src/slop_academy/evals/annotations.py",
            [
                "build_sheet",
                "run_rows",
                "answer_rows",
                "write_sheet",
                "read_sheet",
                "SheetRow",
                "AnnotationSheet",
            ],
        ),
        ("src/slop_academy/answer_log.py", ["read_answers"]),
        ("src/slop_academy/tracing.py", ["phoenix_trace_url"]),
        (
            "src/slop_academy/evals/evaluators.py",
            ["StructureChecks", "RefusalCorrect", "RetrievalMetrics"],
        ),
        ("src/slop_academy/evals/judge.py", ["JudgeEvaluator"]),
        ("src/slop_academy/evals/stats.py", ["bootstrap_mean", "paired_bootstrap"]),
        ("src/slop_academy/llm.py", ["langchain_chat_model"]),
        ("src/slop_academy/evals/synth.py", ["synthesize"]),
        ("src/slop_academy/engines/common.py", ["SYSTEM_PROMPT"]),
        ("tests/fakes.py", ["FakeStructuredChat"]),
    ],
)
def test_files_and_symbols_the_lab_points_at_exist(path: str, symbols: list[str]):
    page = base.read(LAB)
    assert f"`{path}`" in page, path
    text = (ROOT / path).read_text(encoding="utf-8")
    for symbol in symbols:
        assert f"`{symbol}" in page, symbol
        assert re.search(rf"^\s*(?:async\s+)?(?:def\s+|class\s+|){symbol}\b", text, re.M), symbol


def test_the_lab_leaves_the_analysis_to_the_learner():
    """The extension points stop at picking cases and laying rows out to annotate: no kappa,
    no counting, no labeller, no committed taxonomy or annotated sheet."""
    source = "\n".join(p.read_text(encoding="utf-8") for p in (ROOT / "src").rglob("*.py"))
    assert not re.search(r"def \w*kappa", source, re.I)
    assert not (ROOT / "src" / "slop_academy" / "evals" / "labeller.py").exists()
    assert not (ROOT / "scripts" / "error_analysis.py").exists()
    sheets = [
        p.name
        for p in sorted((ROOT / "evals").rglob("*.yaml"))
        if {"categories", "rows"} <= set(yaml.safe_load(p.read_text(encoding="utf-8")) or {})
    ]
    assert sheets == []


def test_the_commands_the_lab_runs_exist_with_their_options():
    page = base.read(LAB)
    for option in ("--sample", "--sample-seed", "--sample-offset", "--blind", "--answers"):
        assert option in page, option
    cli = (ROOT / "docs" / "cli.md").read_text(encoding="utf-8")
    assert "### slop eval sheet" in cli and "--sample-offset" in cli
    assert "](labs/64-error-analysis.md)" in cli and "](field-guide/error-analysis.md)" in cli


SECTIONS = [
    "## The concept",
    "### Open coding: one note per row",
    "### Axial coding: from notes to a taxonomy",
    "### Counting, and when to stop reading",
    "### From a category to a fix or an evaluator",
    "### Agreement: you, yourself later, and a model",
    "## Where this repo uses it",
    "## Trade-offs and alternatives",
    "## Common mistakes",
    "## How to debug it",
    "## In production",
    "## Questions you should be able to answer",
]


def test_the_guide_page_keeps_its_sections_in_order():
    body = base.read(PAGE)
    positions = [body.find(f"\n{h}\n") for h in SECTIONS]
    assert -1 not in positions, [h for h, p in zip(SECTIONS, positions, strict=True) if p < 0]
    assert positions == sorted(positions)


def test_the_guide_page_points_at_code_that_exists():
    from test_walkthroughs import symbol_exists

    cites = re.findall(r"`((?:src|tests)/[\w./-]+?\.py):([A-Za-z_][\w.]*)`", base.read(PAGE))
    assert len(cites) >= 6
    missing = [f"{p}:{s}" for p, s in cites if not symbol_exists(ROOT / p, s)]
    assert not missing, missing


def test_the_guide_page_answers_its_questions():
    questions = base.read(PAGE).split("\n## Questions you should be able to answer\n")[1]
    items = re.findall(r"^- \*\*(.+?)\*\*\s+(.+?)(?=^- \*\*|\Z)", questions, re.M | re.S)
    assert len(items) >= 10
    for question, answer in items:
        assert question.rstrip().endswith("?"), question
        assert len(answer.split()) >= 15, question
    for pattern in (r"open coding", r"kappa", r"--sample", r"evaluator", r"held-out"):
        assert re.search(pattern, questions), pattern


def test_the_guide_page_is_linked_from_the_evals_pages_and_the_lab():
    for page in ("evals.md", "failure-modes.md"):
        assert "](error-analysis.md)" in base.read(GUIDE / page), page
    assert "](../field-guide/error-analysis.md)" in base.read(LAB)
    assert "](../labs/64-error-analysis.md)" in base.read(PAGE)
