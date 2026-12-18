"""The multi-agent, memory, human-in-the-loop and tool-protocol pages of the field guide
point at code that exists and keep the sections a second-edition page promises.

A pointer is `path` or `path:Symbol` (dotted for methods and nested functions). A path under
`src/`, `tests/`, `evals/` or `docs/` is this repository; any other `.py` path is a file inside
an installed package (`langgraph/types.py:Send`), resolved against site-packages the way
tests/test_framework_comparison.py resolves the comparison matrix. Every path must exist and
every symbol must be defined at that place in that file. Corpus pages (`data/corpus/...`) are
checked when the corpus has been fetched. Every `SLOP_*` variable named must be a setting,
every `make` target a Makefile target, every lab and exercise mentioned a real one, and each
page must carry its sections in order with at least ten answered questions at the end.
"""

from __future__ import annotations

import re
import sysconfig
from pathlib import Path

import pytest
import yaml

from slop_academy.config import Settings
from test_field_guide_whole import environment_names
from test_walkthroughs import symbol_exists

ROOT = Path(__file__).resolve().parents[1]
SITE = Path(sysconfig.get_paths()["purelib"])
GUIDE = ROOT / "docs" / "field-guide"
LABS = ROOT / "docs" / "labs"
PAGES = [
    GUIDE / f"{name}.md"
    for name in ("multi-agent-orchestration", "agent-memory", "human-in-the-loop", "tool-protocols")
]
REPO_DIRS = {"src", "tests", "evals", "docs", "ollama", "scripts"}
REPO_CITE_RE = re.compile(
    r"`((?:src|tests|evals|docs|ollama|scripts)/[\w./-]+?)(?::([A-Za-z_][\w.]*))?`"
)
PACKAGE_CITE_RE = re.compile(r"`([\w./-]+\.py):([A-Za-z_][\w.]*)`")
CORPUS_RE = re.compile(r"`(data/corpus/[\w./-]+?)`")
SETTING_RE = re.compile(r"\bSLOP_([A-Z0-9_]+)\b")
TARGET_RE = re.compile(r"^([a-zA-Z0-9_-]+):", re.M)
LAB_RE = re.compile(r"\b[Ll]abs? (\d{2})\b")
EXERCISE_RE = re.compile(r"\b([Rr]eview )?[Ee]xercises? (\d{2})\b")
QUESTION_RE = re.compile(r"^- \*\*(?P<q>.+?)\*\*\s+(?P<a>.+?)(?=^- \*\*|\Z)", re.M | re.S)
SECTIONS = [
    "## The concept",
    "## Where this repo uses it",
    "## Design trade-offs and alternatives",
    "## Common mistakes",
    "## How to debug it",
    "## In production",
    "## Questions you should be able to answer",
]


def text(page: Path) -> str:
    return page.read_text(encoding="utf-8")


def section(page: Path, heading: str) -> str:
    return text(page).partition(f"\n{heading}\n")[2].partition("\n## ")[0]


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.stem)
def test_repo_pointers_exist(page: Path):
    cites = REPO_CITE_RE.findall(text(page))
    assert sum(1 for _, sym in cites if sym) >= 8, f"{page.name} cites too few symbols"
    missing = []
    for rel, symbol in cites:
        path = ROOT / rel.rstrip(".,:")
        if not path.exists():
            missing.append(f"{rel} (no such file)")
        elif symbol and not (path.suffix == ".py" and symbol_exists(path, symbol)):
            missing.append(f"{rel}:{symbol}")
    assert not missing, f"{page.name} points at what does not exist:\n" + "\n".join(missing)


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.stem)
def test_installed_package_pointers_exist(page: Path):
    cites = [
        (rel, sym)
        for rel, sym in PACKAGE_CITE_RE.findall(text(page))
        if rel.split("/")[0] not in REPO_DIRS
    ]
    assert len(cites) >= 5, f"{page.name} cites too few framework symbols"
    missing = []
    for rel, symbol in cites:
        path = SITE / rel
        if not path.is_file():
            missing.append(f"{rel} (not installed)")
        elif not symbol_exists(path, symbol):
            missing.append(f"{rel}:{symbol}")
    assert not missing, f"{page.name} points at what is not installed:\n" + "\n".join(missing)


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.stem)
def test_corpus_pages_exist_once_fetched(page: Path):
    corpus = ROOT / "data" / "corpus"
    if not corpus.is_dir():
        pytest.skip("corpus not fetched")
    missing = [
        rel for rel in CORPUS_RE.findall(text(page)) if not (ROOT / rel.rstrip("/")).exists()
    ]
    assert not missing, f"{page.name}: {missing}"


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.stem)
def test_named_settings_exist(page: Path):
    fields = {name.upper() for name in Settings.model_fields} | environment_names()
    unknown = sorted(n for n in set(SETTING_RE.findall(text(page))) if n not in fields)
    assert not unknown, f"{page.name} names settings that do not exist: {unknown}"


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.stem)
def test_make_targets_exist(page: Path):
    targets = set(TARGET_RE.findall((ROOT / "Makefile").read_text(encoding="utf-8")))
    named = set(re.findall(r"`make ([a-zA-Z0-9_-]+)", text(page)))
    assert named <= targets, f"{page.name}: {sorted(named - targets)}"


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.stem)
def test_second_edition_sections_in_order(page: Path):
    body = text(page)
    positions = [body.find(f"\n{heading}\n") for heading in SECTIONS]
    missing = [h for h, p in zip(SECTIONS, positions, strict=True) if p < 0]
    assert not missing, f"{page.name} is missing {missing}"
    assert positions == sorted(positions), f"{page.name}: sections out of order"


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.stem)
def test_at_least_ten_answered_questions(page: Path):
    items = QUESTION_RE.findall(section(page, SECTIONS[-1]))
    assert len(items) >= 10, f"{page.name} has {len(items)} questions"
    for question, answer in items:
        assert question.rstrip().endswith("?"), f"{page.name}: not a question: {question}"
        assert len(answer.split()) >= 15, f"{page.name}: answer too short: {question}"


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.stem)
def test_mistakes_debugging_and_production_have_substance(page: Path):
    for heading in ("## Common mistakes", "## How to debug it", "## In production"):
        bullets = re.findall(r"^- \*\*", section(page, heading), re.M)
        assert len(bullets) >= 5, f"{page.name}: {heading} has {len(bullets)} points"


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.stem)
def test_relative_links_resolve(page: Path):
    broken = [
        target
        for target in re.findall(r"\]\((?!https?:|#)([^)#]+)", text(page))
        if not (page.parent / target).exists()
    ]
    assert not broken, f"{page.name}: {broken}"


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.stem)
def test_every_lab_and_exercise_mentioned_exists(page: Path):
    body = text(page)
    missing = []
    for number in LAB_RE.findall(body):
        if not list((ROOT / "docs" / "labs").glob(f"{number}-*.md")):
            missing.append(f"lab {number}")
    for review, number in EXERCISE_RE.findall(body):
        folder = ROOT / "docs" / "exercises" / ("review" if review else "")
        if not list(folder.glob(f"{number}-*.md")):
            missing.append(f"{'review ' if review else ''}exercise {number}")
    assert not missing, f"{page.name}: {missing}"


# The labs each page was written for.
SERVED = {
    "multi-agent-orchestration": ["13-", "31-"],
    "agent-memory": ["14-"],
    "human-in-the-loop": ["07-", "15-"],
    "tool-protocols": ["10-", "26-"],
}


def before_you_start(lab: Path) -> str | None:
    """The lab's "Before you start" section, or None when the lab has none."""
    body = lab.read_text(encoding="utf-8")
    if "## Before you start" not in body:
        return None
    return body.split("## Before you start", 1)[1].split("\n## ", 1)[0]


def curriculum_guides() -> dict[int, list[str]]:
    plan = yaml.safe_load((LABS / "curriculum.yaml").read_text(encoding="utf-8"))
    return {e["lab"]: e.get("guide", []) for s in plan["levels"] for e in s.get("labs", [])}


def assert_served_labs_point_back(page: Path, prefixes: list[str]) -> None:
    guides = curriculum_guides()
    for prefix in prefixes:
        (lab,) = LABS.glob(f"{prefix}*.md")
        assert page.name in guides[int(prefix.rstrip("-"))], (
            f"curriculum lab {prefix} lacks {page.name}"
        )
        section = before_you_start(lab)
        if section is not None:
            assert f"../field-guide/{page.name}" in section, f"{lab.name} does not list {page.name}"


def test_pages_link_each_other_and_the_labs_they_serve():
    """Each page sends the reader to the labs it was written for."""
    for page in PAGES:
        body = text(page)
        for prefix in SERVED[page.stem]:
            assert f"../labs/{prefix}" in body, f"{page.name} does not link lab {prefix}"


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.stem)
def test_served_labs_point_back_at_the_page(page: Path):
    """The other direction: each lab the page serves lists it in the curriculum and, when
    the lab has a reading list, under "Before you start"."""
    assert_served_labs_point_back(page, SERVED[page.stem])


def test_the_pydantic_ai_page_names_both_retry_fences():
    """A retry that answers no tool call reaches the model fenced, and which fence depends on
    what caused it: validation errors in one, a validator's own retry text in the other. The
    page has to name both, with the tags the installed version writes."""
    from pydantic_ai import _framing
    from pydantic_ai.messages import RetryFeedbackPart, RetryInfo

    page = (GUIDE / "pydantic-ai.md").read_text(encoding="utf-8")
    named = set(re.findall(r"`<(pyai:[a-z_]+)>`", page))
    assert named == {_framing.VALIDATION_ERRORS_TAG, _framing.RETRY_FEEDBACK_TAG}
    shown = {
        cause: RetryFeedbackPart(content=content, retry=RetryInfo(cause)).model_response()
        for cause, content in (
            ("validation_error", [{"type": "missing", "loc": ("answer",), "msg": "m", "input": 1}]),
            ("model_retry", "quote the excerpt"),
        )
    }
    assert f"<{_framing.VALIDATION_ERRORS_TAG}>" in shown["validation_error"]
    assert f"<{_framing.RETRY_FEEDBACK_TAG}>" in shown["model_retry"]
