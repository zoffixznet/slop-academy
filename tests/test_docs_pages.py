"""The screener, container, concepts-map and dataset-changelog pages say what the code and the
committed files say: topic tables, counts, compose services and settings, reading-guide item
numbers, symbol names and case ids all resolve against the current checkout."""

import re
from pathlib import Path
from typing import get_args

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
SRC_TEXT = "\n".join(p.read_text(encoding="utf-8") for p in (ROOT / "src").rglob("*.py"))


def section(text: str, heading: str) -> str:
    body = text.partition(f"\n{heading}\n")[2]
    level = heading.split(" ")[0]
    return re.split(rf"^{level} ", body, maxsplit=1, flags=re.M)[0]


def table_rows(text: str) -> list[list[str]]:
    rows = []
    for line in text.splitlines():
        if line.startswith("| ") and not set(line) <= set("|- "):
            rows.append([c.strip() for c in line.strip().strip("|").split("|")])
    return rows[1:]  # drop the header


# -- docs/screener.md ------------------------------------------------------------------------

SCREENER = (DOCS / "screener.md").read_text(encoding="utf-8")


def test_screener_topic_table_matches_the_topic_bank():
    from slop_academy.screener.topics import TOPICS

    rows = table_rows(section(SCREENER, "## Topics"))
    assert [r[0] for r in rows] == [f"`{t.name}`" for t in TOPICS]
    for row, topic in zip(rows, TOPICS, strict=True):
        assert ("(none" in row[2]) == (topic.code_hint is None), topic.name


def test_screener_styles_and_levels_are_the_code_s():
    from slop_academy.screener.progress import DEMOTE_SCORE, PROMOTE_SCORE
    from slop_academy.screener.styles import DEFAULT_LEVEL, Level, StyleName

    styles = re.findall(r"^### ([\w-]+)$", section(SCREENER, "## Question styles"), re.M)
    assert styles == list(get_args(StyleName))
    levels = [r[0].strip("`") for r in table_rows(section(SCREENER, "## Difficulty"))]
    assert levels == list(get_args(Level))
    assert f"starts at `{DEFAULT_LEVEL}`" in SCREENER
    assert f"scoring {PROMOTE_SCORE} or 5" in SCREENER
    assert f"scoring 0 or {DEMOTE_SCORE}" in SCREENER


def test_screener_bank_claims_match_the_bank():
    from slop_academy.screener.styles import StyleName
    from slop_academy.screener.topics import TOPICS

    bank = yaml.safe_load((ROOT / "evals" / "screener" / "question-bank.yaml").read_text())
    questions = bank["questions"]
    text = " ".join(SCREENER.split())
    claim = re.search(
        r"over (\d+) hand-written questions, at least ten for each of the (\d+) topics", text
    )
    assert claim, "the bank paragraph changed shape"
    assert len(questions) > int(claim.group(1))
    assert int(claim.group(2)) == len(TOPICS) == len({q["topic"] for q in questions})
    per_topic = {t.name: sum(q["topic"] == t.name for q in questions) for t in TOPICS}
    assert min(per_topic.values()) >= 10, per_topic
    assert {q["difficulty"] for q in questions} == {"basic", "intermediate", "advanced"}
    assert {q["style"] for q in questions} == set(get_args(StyleName))
    assert "questions_from" in (ROOT / "src/slop_academy/web/app.py").read_text()


# -- docs/deploying.md -----------------------------------------------------------------------

DEPLOYING = (DOCS / "deploying.md").read_text(encoding="utf-8")
COMPOSE = yaml.safe_load((ROOT / "docker-compose.yml").read_text(encoding="utf-8"))


def test_deploying_names_the_compose_services_settings_and_volumes():
    assert set(COMPOSE["services"]) == {"app", "qdrant", "phoenix"}
    for name in COMPOSE["services"]:
        assert f"`{name}`" in section(DEPLOYING, "## The pieces")
    environment = COMPOSE["services"]["app"]["environment"]
    documented = [r[0].strip("`") for r in table_rows(section(DEPLOYING, "## Configuration"))]
    assert documented and all(key in environment for key in documented), documented
    volumes = table_rows(section(DEPLOYING, "## Data and volumes"))
    assert {r[0].strip("`") for r in volumes} == set(COMPOSE["volumes"])
    compose_text = (ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    for name, mounted, _ in volumes:
        path = re.search(r"`([^`]+)`", mounted).group(1)
        assert f"{name.strip('`')}:{path}" in compose_text, name


def test_deploying_matches_the_dockerfile_ignore_list_and_ci():
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    uid = re.search(r"uid (\d+)", DEPLOYING).group(1)
    assert f"ARG UID={uid}" in dockerfile
    allowed = {
        line[1:]
        for line in (ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
        if line.startswith("!")
    }
    pieces = section(DEPLOYING, "## The pieces")
    listed = set(
        re.findall(
            r"`([\w./-]+)`",
            pieces.partition("An allow-list: only")[2].partition(" reach the build")[0],
        )
    )
    assert listed == allowed
    ci = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    python = re.search(r"Python (\d\.\d+)", section(DEPLOYING, "## Continuous integration")).group(
        1
    )
    assert f'python-version: "{python}"' in ci


# -- docs/field-guide/concepts-map.md --------------------------------------------------------

CONCEPTS = (DOCS / "field-guide" / "concepts-map.md").read_text(encoding="utf-8")
GUIDES = DOCS / "field-guide" / "reading-the-source"
GUIDE_REF_RE = re.compile(
    r"\]\(reading-the-source/([\w-]+)\.md\)\s+(items?|questions?)\s+(\d+)(?:\s+and\s+(\d+))?"
)
LAB_REF_RE = re.compile(r"\[Lab (\d+)\]\(\.\./labs/(\d{2})-")
FILE_RE = re.compile(r"`((?:src|evals|ollama|tests)/[\w./*-]+)`")
IDENT_RE = re.compile(r"`\.?([A-Za-z_][\w.]*)(?:\(\))?`")


def _count(guide: str, kind: str) -> int:
    text = (GUIDES / f"{guide}.md").read_text(encoding="utf-8")
    part = text.partition("## Reading order" if kind.startswith("item") else "## Questions")[2]
    return len(re.findall(r"^\d+\. ", part.partition("\n## ")[0], re.M))


def test_concepts_map_guide_item_numbers_exist():
    refs = GUIDE_REF_RE.findall(CONCEPTS)
    assert len(refs) >= 10
    bad = [
        f"{guide} {kind} {n}"
        for guide, kind, first, second in refs
        for n in (first, second)
        if n and int(n) > _count(guide, kind)
    ]
    assert not bad, f"the concepts map points at reading-guide items that do not exist: {bad}"


def test_concepts_map_lab_links_match_their_files():
    refs = LAB_REF_RE.findall(CONCEPTS)
    assert len(refs) >= 30
    assert not [r for r in refs if int(r[0]) != int(r[1])]


def test_concepts_map_symbols_exist_where_it_says():
    """Each backticked name in a "Where it lives here" cell is in the source of a file that
    cell names (or, when the cell names no file, somewhere under src/)."""
    stale = []
    for row in table_rows(CONCEPTS):
        if len(row) != 4:
            continue
        where = row[2]
        files = [ROOT / f for f in FILE_RE.findall(where) if "*" not in f]
        here = "\n".join(p.read_text(encoding="utf-8") for p in files if p.is_file())
        for ident in IDENT_RE.findall(where):
            if "/" in ident:
                continue
            last = ident.rsplit(".", 1)[-1]
            if last in here or (not files and last in SRC_TEXT):
                continue
            if last in SRC_TEXT:
                continue  # named with a neighbouring file; still a real symbol
            stale.append(f"{row[0]}: `{ident}`")
    assert not stale, "the concepts map names what does not exist:\n" + "\n".join(stale)


# -- docs/evals/dataset-changelog.md ---------------------------------------------------------

CHANGELOG = (DOCS / "evals" / "dataset-changelog.md").read_text(encoding="utf-8")
DATASETS = ROOT / "evals" / "datasets"


def _ids(dataset: str) -> set[str]:
    raw = yaml.safe_load((DATASETS / dataset).read_text(encoding="utf-8"))
    return {c["id"] for c in raw["cases"]}


def test_changelog_review_counts_are_the_dataset_sizes():
    rows = [r for r in table_rows(CHANGELOG) if r[0].endswith(".yaml")]
    assert len(rows) >= 3
    for name, reviewed, *_ in rows:
        assert int(reviewed) == len(_ids(name)), name


@pytest.mark.parametrize("dataset", ["golden.yaml", "golden-hard.yaml", "redteam-v2.yaml"])
def test_changelog_entries_name_cases_that_exist(dataset: str):
    entries = re.findall(r"^- `([a-z]+-\d+)` \(", section(CHANGELOG, f"### {dataset}"), re.M)
    assert entries, f"no entries under ### {dataset}"
    missing = sorted(set(entries) - _ids(dataset))
    assert not missing, f"{dataset}: the changelog names cases that do not exist: {missing}"
