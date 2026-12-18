"""The curriculum: levels, tracks, estimates, prerequisites and reading from the docs, status
in the progress database, experiments matched by name, and the CLI, web screen, docs viewer
and API over it."""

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
    (docs / "field-guide" / "evals.md").write_text("# LLM evals\n" + "word " * 1700)
    (docs / "first-hour.md").write_text("# Your first hour\n")
    (docs / "field-guide" / "reading-the-source" / "langgraph.md").write_text(
        "# Reading the source: LangGraph\n"
    )
    (docs / "labs" / "curriculum.yaml").write_text(yaml.safe_dump(plan))
    return docs


# --- the plan --------------------------------------------------------------------------------


def test_repository_plan_places_every_lab_and_every_link_exists():
    plan_file = yaml.safe_load((DOCS / "labs" / "curriculum.yaml").read_text())
    entries = [e for level in plan_file["levels"] for e in level.get("labs", [])]
    listed = [e["lab"] for e in entries]
    assert len(listed) == len(set(listed)), "a lab is listed twice"
    tracks = {t["key"] for t in plan_file["tracks"]}
    for entry in entries:
        for name in entry.get("guide", []):
            assert (DOCS / "field-guide" / name).is_file(), name
        for name in entry.get("reading", []):
            assert (DOCS / "field-guide" / "reading-the-source" / name).is_file(), name
        if "track" in entry:
            assert entry["track"] in tracks, entry
        assert not set(entry) - {
            "lab",
            "track",
            "hours",
            "after",
            "guide",
            "reading",
            "learn",
            "note",
        }, entry
        # each concept guide a lab names is written, or listed as coming in the guides index
        learn = entry.get("learn", [])
        assert len(cur._learn_links(DOCS, learn)) == len(learn), entry
        hours = entry["hours"]
        assert hours["hands_on"] > 0 and hours["gpu"] >= 0, entry
        for n in entry.get("after", []):
            assert n in listed and listed.index(n) < listed.index(entry["lab"]), (
                f"lab {entry['lab']} comes before its prerequisite {n}"
            )
    for level in plan_file["levels"]:
        if not level.get("labs"):
            assert (DOCS / level["page"]).is_file(), level
        for name in level.get("learn", []):
            assert (DOCS / "learn" / name).is_file(), name
        for key, names in (level.get("track_learn") or {}).items():
            assert key in tracks, key
            for name in names:
                assert (DOCS / "learn" / name).is_file(), name
    on_disk = set(cur.lab_files(DOCS))
    assert on_disk <= set(listed), f"labs missing from curriculum.yaml: {on_disk - set(listed)}"
    loaded = cur.load_plan(DOCS)
    assert [lv.title for lv in loaded.levels if lv.title == cur.UNPLACED_LEVEL] == []
    numbers = [lv.number for lv in loaded.levels]
    assert numbers == [int(level["level"]) for level in plan_file["levels"]]
    assert numbers[:4] == [0, 1, 2, 3]
    assert {lab.number for lab in loaded.labs} == on_disk
    assert loaded.labs[0].number == listed[0]
    assert [t.key for t in loaded.tracks] == ["rag", "agents", "evals", "safety", "serving"]
    # every track has a part in Level 2 and Level 3, and the core comes first in each
    for level in loaded.levels[2:4]:
        groups = level.groups()
        assert groups[0][0] is None and groups[0][1]
        assert [t.key for t, _ in groups[1:]] == [t.key for t in loaded.tracks]
    # a level after them (the capstone) is for everyone: a core and no track parts
    for level in loaded.levels[4:]:
        assert [t for t, _ in level.groups()] == [None], level.heading


def test_plan_reads_titles_links_estimates_and_solutions(tmp_path):
    docs = make_docs(
        tmp_path,
        {
            "tracks": [{"key": "rag", "title": "RAG depth", "why": "Deeper."}],
            "levels": [
                {"level": 0, "title": "Get it running", "page": "first-hour.md"},
                {
                    "level": 1,
                    "title": "First",
                    "why": "Because.",
                    "done": "When it is.",
                    "labs": [
                        {
                            "lab": 2,
                            "hours": {"hands_on": 3, "gpu": 0.5},
                            "guide": ["evals.md", "gone.md"],
                            "reading": ["langgraph.md"],
                        },
                        {"lab": 1, "track": "rag", "after": [2, 9], "note": "Needs a key."},
                        {"lab": 9},  # no file: skipped
                    ],
                },
                {"level": 2, "title": "Empty", "labs": [{"lab": 9}]},  # no labs: dropped
            ],
        },
    )
    plan = cur.load_plan(docs)
    assert [lv.heading for lv in plan.levels] == [
        "Level 0: Get it running",
        "Level 1: First",
        cur.UNPLACED_LEVEL,
    ]
    assert plan.levels[0].page.path == "first-hour.md" and plan.levels[0].page.minutes == 5
    assert [lab.number for lab in plan.labs] == [2, 1, 3]
    two = plan.lab(2)
    assert two.title == "Do thing two"
    assert two.path == "labs/02-two.md"
    assert two.place == "Level 1" and two.level_title == "First"
    assert (two.hours_hands_on, two.hours_gpu) == (3, 0.5)
    assert two.time_label == "3 h hands-on, 0.5 h unattended GPU"
    assert [d.path for d in two.guide] == ["field-guide/evals.md"]  # missing pages dropped
    assert two.guide[0].minutes == 10  # 1700 words at 160 a minute, in steps of five
    assert two.reading[0].title == "Reading the source: LangGraph"
    assert two.solution == "labs/solutions/02-two.md"
    one = plan.lab(1)
    assert one.note == "Needs a key." and one.solution is None
    assert one.track.title == "RAG depth" and one.place == "Level 1, RAG depth"
    assert one.after == [2] and one.after_label == "after lab 02"  # lab 9 has no file
    assert one.time_label == ""
    assert plan.levels[1].groups() == [(None, [two]), (one.track, [one])]
    assert plan.levels[1].hours() == (3, 0.5)
    assert plan.levels[1].done == "When it is."
    three = plan.lab(3)
    assert three.level is None and three.place == cur.UNPLACED_LEVEL
    data = plan.to_dict()
    assert data["tracks"] == [{"key": "rag", "title": "RAG depth", "why": "Deeper."}]
    assert data["levels"][1]["hours"] == {"hands_on": 3, "gpu": 0.5}
    assert data["levels"][1]["labs"][1]["track_title"] == "RAG depth"
    assert data["levels"][1]["labs"][1]["after"] == [2]


def test_each_level_lists_its_learning_guides_first(tmp_path, settings, monkeypatch):
    docs = make_docs(
        tmp_path,
        {
            "levels": [
                {
                    "level": 0,
                    "title": "Get it running",
                    "page": "first-hour.md",
                    "learn": ["01-models.md", "gone.md"],
                },
                {
                    "level": 1,
                    "title": "First",
                    "learn": ["02-search.md"],
                    "labs": [{"lab": 1, "hours": {"hands_on": 2, "gpu": 0}}],
                },
            ],
        },
    )
    (docs / "learn").mkdir()
    (docs / "learn" / "01-models.md").write_text("# What a model does\n" + "word " * 1700)
    (docs / "learn" / "02-search.md").write_text("# Searching by meaning\n")
    plan = cur.load_plan(docs)
    zero, one = plan.levels[0], plan.levels[1]
    assert [(d.title, d.path, d.minutes) for d in zero.learn] == [
        ("What a model does", "learn/01-models.md", 10)
    ]  # a missing guide is dropped
    assert cur.level_dict(one)["learn"][0]["path"] == "learn/02-search.md"
    monkeypatch.setattr(cur, "docs_dir", lambda: docs)
    out = CliRunner().invoke(cli_app, ["curriculum"]).output
    order = [
        "Level 0: Get it running",
        "learn first: docs/learn/01-models.md (10 min)",
        "then: docs/first-hour.md (5 min)",
        "Level 1: First",
        "learn first: docs/learn/02-search.md (5 min)",
        "Do thing one",
    ]
    assert [out.index(s) for s in order] == sorted(out.index(s) for s in order), out
    with TestClient(create_app(settings, JobManager(timeout_s=5))) as client:
        page = client.get("/curriculum").text
    order = [
        'href="/docs/learn/01-models.md"',
        'href="/docs/first-hour.md"',
        'href="/docs/learn/02-search.md"',
        'id="lab-01"',
    ]
    assert [page.index(s) for s in order] == sorted(page.index(s) for s in order)
    assert "<strong>Learn first:</strong>" in page


def test_a_track_lists_its_learning_guides_first(tmp_path, settings, monkeypatch):
    docs = make_docs(
        tmp_path,
        {
            "tracks": [{"key": "rag", "title": "RAG depth"}],
            "levels": [
                {
                    "level": 2,
                    "title": "Second",
                    "learn": ["13-tools.md"],
                    "track_learn": {"rag": ["18-rerank.md", "gone.md"], "nope": ["13-tools.md"]},
                    "labs": [
                        {"lab": 1, "hours": {"hands_on": 2, "gpu": 0}},
                        {"lab": 2, "track": "rag", "hours": {"hands_on": 3, "gpu": 1}},
                    ],
                },
            ],
        },
    )
    (docs / "learn").mkdir()
    (docs / "learn" / "13-tools.md").write_text("# Tools and agents\nAbout 30 minutes.\n")
    (docs / "learn" / "18-rerank.md").write_text("# Better retrieval\nAbout 30 minutes.\n")
    level = cur.load_plan(docs).levels[0]
    # an unknown track and a missing guide are dropped
    assert {k: [d.path for d in v] for k, v in level.track_learn.items()} == {
        "rag": ["learn/18-rerank.md"]
    }
    assert cur.level_dict(level)["track_learn"]["rag"][0]["title"] == "Better retrieval"
    monkeypatch.setattr(cur, "docs_dir", lambda: docs)
    out = CliRunner().invoke(cli_app, ["curriculum"]).output
    order = [  # the table wraps long cells, so look for the parts
        "learn first: docs/learn/13-tools.md",
        "Do thing one",
        "RAG depth",
        "docs/learn/18-rerank.md",
        "Do thing two",
    ]
    assert [out.index(s) for s in order] == sorted(out.index(s) for s in order), out
    with TestClient(create_app(settings, JobManager(timeout_s=5))) as client:
        page = client.get("/curriculum").text
    order = ['id="lab-01"', "RAG depth</strong>", 'href="/docs/learn/18-rerank.md"', 'id="lab-02"']
    assert [page.index(s) for s in order] == sorted(page.index(s) for s in order)


def test_a_lab_lists_the_guides_to_learn_first(tmp_path, settings, monkeypatch):
    docs = make_docs(
        tmp_path,
        {
            "levels": [
                {
                    "level": 1,
                    "title": "First",
                    "labs": [
                        {
                            "lab": 1,
                            "hours": {"hands_on": 2, "gpu": 0},
                            "learn": ["03-rag.md", "07-later.md", "09-unknown.md"],
                            "guide": ["evals.md"],
                        }
                    ],
                },
            ],
        },
    )
    (docs / "learn").mkdir()
    (docs / "learn" / "03-rag.md").write_text(
        "# RAG from zero\nAbout 30 minutes.\n" + "word " * 1700
    )
    (docs / "learn" / "README.md").write_text(
        "| # | Guide | Time | Level |\n|---|---|---|---|\n"
        "| 3 | [RAG from zero](03-rag.md) | 30 min | Level 0 |\n"
        "| 7 | Structured replies (coming) | 25 min | Level 1 |\n"
    )
    lab = cur.load_plan(docs).lab(1)
    assert [(d.title, d.path, d.minutes, d.coming) for d in lab.learn] == [
        ("RAG from zero", "learn/03-rag.md", 30, False),  # the time it states, not its length
        ("Structured replies", "learn/07-later.md", 25, True),
    ]  # a guide neither written nor planned is dropped
    assert [d["path"] for d in cur.lab_dict(lab)["learn"]] == [
        "learn/03-rag.md",
        "learn/07-later.md",
    ]
    monkeypatch.setattr(cur, "docs_dir", lambda: docs)
    out = CliRunner().invoke(cli_app, ["curriculum", "1"]).output
    order = [
        "learn:   docs/learn/03-rag.md (30 min)",
        "learn:   Structured replies (coming)",
        "guide:   docs/field-guide/evals.md",
    ]
    assert [out.index(s) for s in order] == sorted(out.index(s) for s in order), out
    with TestClient(create_app(settings, JobManager(timeout_s=5))) as client:
        page = client.get("/curriculum").text
        doc = client.get("/docs/labs/01-one.md").text
    for html in (page, doc):
        order = ['href="/docs/learn/03-rag.md"', "Structured replies (coming)", "evals.md"]
        assert [html.index(s) for s in order] == sorted(html.index(s) for s in order)
        assert 'href="/docs/learn/07-later.md"' not in html
    assert "<dt>Learn first</dt>" in page and "Learn first: " in doc
    # the next lab's first thing to read is its first written guide
    assert 'Read first: <a href="/docs/learn/03-rag.md">RAG from zero</a> (30 min)' in page


def test_the_command_says_its_argument_is_a_lab_not_a_level(settings):
    runner = CliRunner()
    help_text = " ".join(runner.invoke(cli_app, ["curriculum", "--help"]).output.split())
    assert "not a level" in help_text and "its guides first" in help_text
    out = " ".join(runner.invoke(cli_app, ["curriculum"]).output.split())
    assert "`./slop curriculum NN` shows lab NN (a lab number, not a level)" in out


def test_hours_labels():
    assert cur.hours(0.5) == "0.5 h" and cur.hours(3) == "3 h" and cur.hours(3.0) == "3 h"
    lab = cur.Lab(number=5, title="t", path="labs/05-t.md", level=2, level_title="x")
    assert lab.after_label == ""
    lab.after = [1, 4, 12]
    assert lab.after_label == "after labs 01, 04 and 12"


def test_an_old_style_or_empty_plan_file_still_lists_every_lab(tmp_path):
    docs = make_docs(tmp_path, {"stages": [{"title": "Old", "labs": [{"lab": 1}]}]})
    plan = cur.load_plan(docs)
    assert [lv.title for lv in plan.levels] == [cur.UNPLACED_LEVEL]
    assert [lab.number for lab in plan.labs] == [1, 2, 3]
    (docs / "labs" / "curriculum.yaml").write_text("")
    assert [lab.number for lab in cur.load_plan(docs).labs] == [1, 2, 3]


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
    assert cur.load(settings, DOCS).next_lab().number == 4  # first not started, in order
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
    # levels, tracks, the first-hour page as Level 0, and the estimates
    assert "Level 0</span> Get it running" in text and 'href="/docs/first-hour.md"' in text
    assert "Level 1</span> Foundations" in text and "Level 2</span> Practitioner" in text
    assert text.index("Level 1</span>") < text.index('id="lab-01"') < text.index("Level 2</span>")
    assert "<strong>Done when:</strong>" in text
    assert '<ol class="route" aria-label="Level 2, RAG depth">' in text
    assert 'data-track="rag"' in text and "4 labs, about 13 h hands-on" in text
    assert "2 h hands-on, 0.5 h unattended GPU" in text and "after lab 01" in text
    # The page's reading time follows its length, so a new section moves it.
    minutes = cur.reading_minutes(ROOT / "docs" / "field-guide" / "rag-and-vector-databases.md")
    assert f"RAG and vector databases</a> ({minutes} min)" in text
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
    assert data["counts"]["done"] == 0 and data["next"] == data["levels"][1]["labs"][0]["number"]
    assert data["levels"][0]["page"]["path"] == "first-hour.md" and data["levels"][0]["labs"] == []
    assert [t["key"] for t in data["tracks"]] == ["rag", "agents", "evals", "safety", "serving"]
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
    assert "Lab 04, Level 1, 3 h hands-on, 1 h unattended GPU" in res.text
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
    assert "Level 1: Foundations" in res.output and "Level 0: Get it running" in res.output
    assert "Everyone" in res.output and "RAG depth" in res.output
    assert "0 of" in res.output and "next: lab 01" in res.output
    assert "2 h + 0.5 h GPU" in res.output
    res = runner.invoke(cli_app, ["curriculum", "lab07", "--set", "attempted"])
    assert res.exit_code == 0, res.output
    assert "lab 07 marked attempted" in res.output
    assert "level:   Level 2, Agents" in res.output
    assert "time:    6 h hands-on, 1 h unattended GPU" in res.output
    assert "after:   lab 15" in res.output
    assert "lab07-adk-workflow" in res.output
    # The run name is shown whole, for `slop eval diff`, even where the table is narrow.
    runs = [ln.split("│")[2].strip() for ln in res.output.splitlines() if ln.startswith("│")]
    assert "".join(runs) == "20260105-000000-chain-golden"
    assert "docs/labs/07-adk-workflow-screener.md" in res.output
    assert "docs/field-guide/human-in-the-loop.md (20 min)" in res.output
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
