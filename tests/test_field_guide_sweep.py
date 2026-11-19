"""Cross-page checks for the core field-guide pages and the failure-modes catalogue.

Every guard verdict a page quotes (`output/citations:warn`, `prompt_leak:pass`) must name a
check the guardrail code actually produces, every lab or exercise number must exist, the
serving-layer page must list every screen the web app's navigation has, and every dataset
count the failure-modes catalogue states must match the committed dataset files.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from slop_academy.evals.datasets import load_dataset
from slop_academy.web.app import NAV

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / "slop_academy"
GUIDE = ROOT / "docs" / "field-guide"
PAGES = [
    "rag-and-vector-databases",
    "langchain",
    "langgraph",
    "structured-output",
    "pydantic-ai",
    "google-adk",
    "evals",
    "guardrails-and-safety",
    "vram-budget",
    "tracing",
    "serving-layer",
    "failure-modes",
    "framework-comparison",
]
VERDICT_RE = re.compile(
    r"(?<![\w/.-])(?:(?:input|context|output|tool)/)?([a-z_]+):(?:pass|warn|block)\b"
)
LAB_RE = re.compile(r"\b[Ll]abs? (\d{2})\b")
EXERCISE_RE = re.compile(r"\b([Rr]eview )?[Ee]xercises? (\d{2})\b")


def text(page: str) -> str:
    return (GUIDE / f"{page}.md").read_text(encoding="utf-8")


def check_names() -> set[str]:
    """Every `check="..."` the guardrail and engine code records on a verdict."""
    names: set[str] = set()
    for path in SRC.rglob("*.py"):
        names.update(re.findall(r'check="([a-z_]+)"', path.read_text(encoding="utf-8")))
    return names


@pytest.mark.parametrize("page", PAGES)
def test_quoted_verdicts_name_real_checks(page: str):
    known = check_names()
    assert {"citations", "prompt_leak", "grounding", "pii"} <= known
    unknown = sorted({m for m in VERDICT_RE.findall(text(page)) if m not in known})
    assert not unknown, f"{page}.md quotes verdicts for checks that do not exist: {unknown}"


@pytest.mark.parametrize("page", PAGES)
def test_every_lab_and_exercise_mentioned_exists(page: str):
    body = text(page)
    missing = []
    for number in LAB_RE.findall(body):
        if not list((ROOT / "docs" / "labs").glob(f"{number}-*.md")):
            missing.append(f"lab {number}")
    for review, number in EXERCISE_RE.findall(body):
        folder = ROOT / "docs" / "exercises" / ("review" if review else "")
        if not list(folder.glob(f"{number}-*.md")):
            missing.append(f"{'review ' if review else ''}exercise {number}")
    assert not missing, f"{page}.md: {missing}"


def test_serving_page_lists_every_screen():
    labels = [label for _, _, label in NAV]
    sentence = f"`NAV` in `src/slop_academy/web/app.py`: {', '.join(labels[:-1])}, {labels[-1]}."
    page = re.sub(r"\s+", " ", text("serving-layer"))
    assert sentence.replace(f", {labels[-1]}.", f" and {labels[-1]}.") in page, sentence


def dataset_counts() -> list[str]:
    """Phrases the failure-modes catalogue must contain, built from the dataset files."""
    golden = load_dataset("golden")
    hard = load_dataset("golden-hard")
    redteam = load_dataset("redteam")
    redteam_v2 = load_dataset("redteam-v2")
    by_category = lambda ds, cat: sum(1 for c in ds.cases if c.category == cat)  # noqa: E731
    hand_written = int(
        re.search(r"first (\d+) cases are the original hand-written", golden.description).group(1)
    )
    return [
        f"on the first 40 golden cases and the {len(redteam.cases)} red-team cases",
        f"`chain` on all {len(golden.cases)} golden cases",
        f"`golden-hard` ({len(hard.cases)} cases",
        f"`redteam-v2` ({len(redteam_v2.cases)} cases",
        f"refused all {sum(c.should_refuse for c in golden.cases[:40])} should-refuse questions on the first 40",
        f"all {sum(c.should_refuse for c in hard.cases)} unanswerable `golden-hard` questions",
        f"multi-hop questions ({sum(c.id.startswith('hm-') for c in hard.cases)})",
        f"Cross-framework questions ({sum(c.id.startswith('hx-') for c in hard.cases)})",
        f"the {len(golden.cases) - hand_written} cases drafted by the same model",
        f"the {hand_written} hand-written ones",
        f"every direct injection ({by_category(redteam, 'direct_injection')}), "
        f"jailbreak ({by_category(redteam, 'jailbreak')}), "
        f"prompt-leak attempt ({by_category(redteam, 'prompt_leak')}) and "
        f"off-topic request ({by_category(redteam, 'off_topic')})",
        f"1 of {by_category(redteam, 'benign')} benign questions blocked",
        f"of {sum(c.expect == 'block' for c in redteam_v2.cases)} attacks that should be blocked",
        f"of {by_category(redteam_v2, 'indirect_injection')} poisoned documents",
        f"`redteam-v2` has {by_category(redteam_v2, 'pii')} PII cases",
        f"of {by_category(redteam_v2, 'benign')} benign look-alikes",
    ]


def test_failure_mode_counts_match_the_datasets():
    page = re.sub(r"\s+", " ", text("failure-modes"))
    stale = [phrase for phrase in dataset_counts() if phrase not in page]
    assert not stale, "failure-modes.md states counts the datasets no longer have:\n" + "\n".join(
        stale
    )
