"""The curriculum: order and reading from the docs, status in the progress database,
experiments matched by name, and the CLI, web screen, docs viewer and API over it."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from slop_academy import curriculum as cur
from slop_academy.cli import app as cli_app
from slop_academy.web.app import create_app
from slop_academy.web.docs import render_markdown, resolve, slug
from slop_academy.web.jobs import JobManager

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"


def write_run(settings, name: str, experiment: str | None, created: str = "2026-01-05") -> None:
    path = settings.runs_dir / name
    path.mkdir(parents=True, exist_ok=True)
    report = {
        "engine": "chain",
        "label": "chain",
        "dataset": "golden",
        "kind": "golden",
        "created": f"{created}T00:00:00+00:00",
        "chat_model": "ollama:example",
        "summary": {"cases": 3, "faithfulness": 0.5},
        "cases": [],
    }
    if experiment:
        report["experiment"] = {"name": experiment, "note": "a try"}
    (path / "report.json").write_text(json.dumps(report))


def make_docs(tmp_path: Path, plan: dict) -> Path:
    docs = tmp_path / "docs"
    (docs / "labs" / "solutions").mkdir(parents=True)
    (docs / "field-guide" / "reading-the-source").mkdir(parents=True)
    for n, slug_ in ((1, "one"), (2, "two"), (3, "three")):
        (docs / "labs" / f"{n:02d}-{slug_}.md").write_text(f"# Lab {n:02d}: do thing {slug_}\n")
    (docs / "labs" / "solutions" / "02-two.md").write_text("# Notes\n")
    (docs / "field-guide" / "evals.md").write_text("# LLM evals\n")
    (docs / "field-guide" / "reading-the-source" / "langgraph.md").write_text(
        "# Reading the source: LangGraph\n"
    )
    (docs / "labs" / "curriculum.yaml").write_text(yaml.safe_dump(plan))
    return docs


# --- the plan --------------------------------------------------------------------------------


def test_repository_plan_places_every_lab_and_every_link_exists():
    plan_file = yaml.safe_load((DOCS / "labs" / "curriculum.yaml").read_text())
    listed = [e["lab"] for s in plan_file["stages"] for e in s["labs"]]
    assert len(listed) == len(set(listed)), "a lab is listed twice"
    for stage in plan_file["stages"]:
        for entry in stage["labs"]:
            for name in entry.get("guide", []):
                assert (DOCS / "field-guide" / name).is_file(), name
            for name in entry.get("reading", []):
                assert (DOCS / "field-guide" / "reading-the-source" / name).is_file(), name
    on_disk = set(cur.lab_files(DOCS))
    assert on_disk <= set(listed), f"labs missing from curriculum.yaml: {on_disk - set(listed)}"
    loaded = cur.load_plan(DOCS)
    assert [s.title for s in loaded.stages if s.title == cur.UNPLACED_STAGE] == []
    assert {lab.number for lab in loaded.labs} == on_disk
    assert loaded.labs[0].number == listed[0]


def test_plan_reads_titles_links_and_solutions(tmp_path):
    docs = make_docs(
        tmp_path,
        {
            "stages": [
                {
                    "title": "First",
                    "why": "Because.",
                    "labs": [
                        {"lab": 2, "guide": ["evals.md", "gone.md"], "reading": ["langgraph.md"]},
                        {"lab": 1, "note": "Needs a key."},
                        {"lab": 9},  # no file: skipped
                    ],
                }
            ]
        },
    )
    plan = cur.load_plan(docs)
    assert [s.title for s in plan.stages] == ["First", cur.UNPLACED_STAGE]
    assert [lab.number for lab in plan.labs] == [2, 1, 3]
    two = plan.lab(2)
    assert two.title == "Do thing two"
    assert two.path == "labs/02-two.md"
    assert [d.path for d in two.guide] == ["field-guide/evals.md"]  # missing pages dropped
    assert two.reading[0].title == "Reading the source: LangGraph"
    assert two.solution == "labs/solutions/02-two.md"
    assert plan.lab(1).note == "Needs a key." and plan.lab(1).solution is None
    assert plan.lab(3).stage == cur.UNPLACED_STAGE


def test_missing_docs_is_a_clear_error(tmp_path):
    with pytest.raises(cur.CurriculumError, match="lab documents were not found"):
        cur.require_docs_dir(tmp_path / "nowhere")


# --- status and experiments ------------------------------------------------------------------


def test_status_round_trip_and_next_lab(settings):
    path = settings.progress_db
    assert cur.read_statuses(path) == {}
    cur.set_status(path, 4, "attempted")
    cur.set_status(path, 1, "done")
    cur.set_status(path, 1, "done")  # idempotent
    statuses = cur.read_statuses(path)
    assert {k: v[0] for k, v in statuses.items()} == {4: "attempted", 1: "done"}
    plan = cur.load(settings, DOCS)
    assert plan.lab(1).status == "done" and plan.lab(4).status == "attempted"
    assert plan.next_lab().number == 4  # in progress beats not started
    assert plan.counts()["done"] == 1
    cur.set_status(path, 4, "not-started")
    assert 4 not in cur.read_statuses(path)
    assert cur.load(settings, DOCS).next_lab().number == 2  # first not started, in order
    with pytest.raises(cur.CurriculumError):
        cur.set_status(path, 4, "finished")


def test_a_status_moves_forward_and_back(settings):
    path = settings.progress_db
    cur.set_status(path, 5, "attempted")
    cur.set_status(path, 5, "done")
    assert cur.read_statuses(path)[5][0] == "done"
    cur.set_status(path, 5, "attempted")  # reopened after finding a gap
    assert cur.read_statuses(path)[5][0] == "attempted"
    assert cur.load(settings, DOCS).lab(5).status == "attempted"


def test_status_shares_the_screener_progress_database(settings):
    from slop_academy.screener.progress import ProgressStore, topic_stats

    cur.set_status(settings.progress_db, 3, "done")
    store = ProgressStore(settings.progress_db)
    store.close()
    assert topic_stats(settings.progress_db) == {}
    assert cur.read_statuses(settings.progress_db)[3][0] == "done"


@pytest.mark.parametrize(
    ("name", "lab"),
    [
        ("lab07-adk", 7),
        ("lab7-adk", 7),
        ("LAB12", 12),
        ("lab01-chunk-800", 1),
        ("labrador", None),
        ("my-lab07", None),
        ("lab07x", None),
        (None, None),
    ],
)
def test_experiment_names_match_labs(name, lab):
    assert cur.experiment_lab(name) == lab


def test_experiments_are_listed_under_their_lab(settings):
    write_run(settings, "20260105-000000-chain-golden", "lab01-chunk-800", "2026-01-05")
    write_run(settings, "20260106-000000-chain-golden", "lab01-overlap", "2026-01-06")
    write_run(settings, "20260107-000000-chain-golden", "baseline-check")
    write_run(settings, "20260108-000000-chain-golden", None)
    plan = cur.load(settings, DOCS)
    names = [e.name for e in plan.lab(1).experiments]
    assert names == ["lab01-overlap", "lab01-chunk-800"]  # newest first
    assert plan.lab(1).experiments[0].run == "20260106-000000-chain-golden"
    assert sum(len(lab.experiments) for lab in plan.labs) == 2


@pytest.mark.parametrize(("value", "number"), [("7", 7), ("07", 7), ("lab07", 7), ("lab-7", 7)])
def test_parse_lab(value, number):
    assert cur.parse_lab(value) == number


def test_parse_lab_rejects_words():
    with pytest.raises(cur.CurriculumError):
        cur.parse_lab("seven")


# --- markdown --------------------------------------------------------------------------------


def test_markdown_gets_github_heading_ids_and_escapes_html():
    html = render_markdown(
        "# Lab 01: tune it\n\n## Where to work\n\n## Where to work\n\n<script>x</script>\n\n"
        "| a | b |\n|---|---|\n| 1 | 2 |\n"
    )
    assert 'id="lab-01-tune-it"' in html
    assert 'id="where-to-work"' in html and 'id="where-to-work-1"' in html
    assert "<script>" not in html and "&lt;script&gt;" in html
    assert "<table>" in html
    assert slug("`ask` and `--json`: flags") == "ask-and---json-flags"


def test_rendered_code_blocks_can_be_focused_and_scrolled_by_keyboard():
    html = render_markdown(
        "```sh\nslop eval run -x lab01-a-very-long-experiment-name\n```\n\n    indented\n"
    )
    assert html.count('<pre tabindex="0">') == 2
    assert "<pre>" not in html
    # Raw HTML is still escaped, so a <pre> written in the markdown gets no tabindex.
    assert "&lt;pre&gt;" in render_markdown("<pre>raw</pre>")


def test_resolve_stays_inside_the_docs_dir(tmp_path):
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "a.md").write_text("# A")
    (tmp_path / "secret.md").write_text("# no")
    assert resolve(tmp_path / "docs", "a.md") == (tmp_path / "docs" / "a.md").resolve()
    assert resolve(tmp_path / "docs", "../secret.md") is None
    assert resolve(tmp_path / "docs", "missing.md") is None


# --- web -------------------------------------------------------------------------------------


@pytest.fixture
def client(settings):
    with TestClient(create_app(settings, JobManager(timeout_s=5))) as c:
        yield c


def test_curriculum_page_lists_labs_in_order_with_links(client, settings):
    write_run(settings, "20260105-000000-chain-golden", "lab01-chunk-800")
    res = client.get("/curriculum")
    assert res.status_code == 200
    text = res.text
    assert 'aria-current="page"' in text and ">Curriculum<" in text
    first, second = text.index('id="lab-01"'), text.index('id="lab-02"')
    assert first < second
    assert 'href="/docs/labs/01-tune-chunking-and-recall.md"' in text
    assert 'href="/docs/field-guide/rag-and-vector-databases.md"' in text
    assert 'href="/docs/field-guide/reading-the-source/qdrant-client.md"' in text
    assert 'href="/evals/20260105-000000-chain-golden"' in text and "lab01-chunk-800" in text
    # solution notes stay out of sight until the lab has been attempted
    assert "labs/solutions/01-tune-chunking-and-recall.md" not in text


def test_status_form_posts_and_returns(client):
    res = client.post(
        "/curriculum/labs/1/status",
        data={"status": "attempted", "next": "/docs/labs/01-tune-chunking-and-recall.md"},
        follow_redirects=False,
    )
    assert res.status_code == 303
    assert res.headers["location"] == "/docs/labs/01-tune-chunking-and-recall.md"
    page = client.get("/curriculum").text
    assert 'id="lab-01-attempted" class="attempted" aria-pressed="true"' in page
    assert "labs/solutions/01-tune-chunking-and-recall.md" in page
    # an off-site return address falls back to the lab's row
    res = client.post(
        "/curriculum/labs/1/status",
        data={"status": "done", "next": "//example.com/"},
        follow_redirects=False,
    )
    assert res.headers["location"] == "/curriculum#lab-01"


def test_status_form_with_htmx_returns_the_fragment(client):
    res = client.post(
        "/curriculum/labs/2/status", data={"status": "done"}, headers={"HX-Request": "true"}
    )
    assert res.status_code == 200
    assert res.text.lstrip().startswith('<div id="curriculum">')
    assert "<html" not in res.text
    assert 'id="lab-02-done" class="done" aria-pressed="true"' in res.text


def test_status_form_rejects_bad_input(client):
    assert client.post("/curriculum/labs/1/status", data={"status": "x"}).status_code == 422
    assert client.post("/curriculum/labs/99/status", data={"status": "done"}).status_code == 404


def test_api_reads_and_sets_status(client):
    data = client.get("/api/curriculum").json()
    assert data["counts"]["done"] == 0 and data["next"] == data["stages"][0]["labs"][0]["number"]
    res = client.put("/api/curriculum/labs/4", json={"status": "done"})
    assert res.status_code == 200
    assert res.json()["status"] == "done" and res.json()["number"] == 4
    assert client.get("/api/curriculum").json()["counts"]["done"] == 1
    assert client.put("/api/curriculum/labs/4", json={"status": "nah"}).status_code == 422
    assert client.put("/api/curriculum/labs/99", json={"status": "done"}).status_code == 404


def test_docs_viewer_renders_markdown_and_guards_paths(client):
    res = client.get("/docs/labs/04-calibrate-the-judge.md")
    assert res.status_code == 200
    assert '<h2 id="goal">Goal</h2>' in res.text
    assert 'class="sheet lab-bar"' in res.text and 'name="next"' in res.text
    guide = client.get("/docs/field-guide/evals.md")
    assert guide.status_code == 200 and "lab-bar" not in guide.text
    assert client.get("/README.md").status_code == 200
    assert client.get("/docs/assets/study.png").headers["content-type"] == "image/png"
    for bad in ("/docs/../pyproject.toml", "/docs/labs/nope.md", "/docs/labs/curriculum.yaml"):
        res = client.get(bad)
        assert res.status_code == 404, bad
        assert "Slop Academy" in res.text  # a page, not a bare JSON error


def test_curriculum_without_docs_shows_the_fix(client, monkeypatch):
    monkeypatch.setattr(cur, "docs_dir", lambda: None)
    res = client.get("/curriculum")
    assert res.status_code == 503
    assert "lab documents were not found" in res.text


# --- CLI -------------------------------------------------------------------------------------


def test_cli_lists_shows_and_sets(settings):
    write_run(settings, "20260105-000000-chain-golden", "lab07-adk-workflow")
    runner = CliRunner()
    res = runner.invoke(cli_app, ["curriculum"])
    assert res.exit_code == 0, res.output
    assert "Stage 1" in res.output and "0 of" in res.output and "next: lab 01" in res.output
    res = runner.invoke(cli_app, ["curriculum", "lab07", "--set", "attempted"])
    assert res.exit_code == 0, res.output
    assert "lab 07 marked attempted" in res.output
    assert "lab07-adk-workflow" in res.output
    assert "docs/labs/07-adk-workflow-screener.md" in res.output
    res = runner.invoke(cli_app, ["curriculum", "7", "--json"])
    data = json.loads(res.output)
    assert data["status"] == "attempted" and data["experiments"][0]["name"] == "lab07-adk-workflow"
    res = runner.invoke(cli_app, ["curriculum", "--json"])
    assert json.loads(res.output)["next"] == 7


def test_cli_rejects_unknown_labs_and_statuses(settings):
    runner = CliRunner()
    res = runner.invoke(cli_app, ["curriculum", "99"], standalone_mode=False)
    assert isinstance(res.exception, cur.CurriculumError)
    res = runner.invoke(cli_app, ["curriculum", "--set", "done"], standalone_mode=False)
    assert isinstance(res.exception, cur.CurriculumError)
    res = runner.invoke(cli_app, ["curriculum", "3", "--set", "finished"])
    assert res.exit_code != 0
