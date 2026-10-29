"""The fine-tuning and inference-serving pages of the field guide point at code that exists,
keep the sections a second-edition page promises, and say which releases of the outside tools
their details come from.

Neither page's subject ships in this repository (no training code, no server besides
Ollama), so besides the shared pointer checks this file pins the few facts about the
repository the pages build their arguments on: how a derived tag gets its model profile, the
KV-cache byte sizes the VRAM estimate uses, and the context the shipped chat model is pinned
to.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from slop_academy.config import Settings
from test_walkthroughs import symbol_exists

ROOT = Path(__file__).resolve().parents[1]
GUIDE = ROOT / "docs" / "field-guide"
LABS = ROOT / "docs" / "labs"
PAGES = [GUIDE / "fine-tuning.md", GUIDE / "inference-serving.md"]
CITE_RE = re.compile(
    r"`((?:src|tests|evals|docs|ollama|scripts)/[\w./-]+?)(?::([A-Za-z_][\w.]*))?`"
)
SETTING_RE = re.compile(r"`SLOP_([A-Z0-9_]+)(?:=[^`]*)?`")
LAB_RE = re.compile(r"\b[Ll]abs? (\d{2})\b|\[(\d{2})\]\(\.\./labs/")
SECTIONS = [
    "## The concept",
    "## Where this repo uses it",
    "## Trade-offs and alternatives",
    "## Common mistakes",
    "## How to debug it",
    "## In production",
    "## Questions you should be able to answer",
]
# The outside projects each page describes, each of which must be named with the release
# its details come from.
VERSIONED = {
    "fine-tuning": ["TRL", "PEFT", "transformers", "llama.cpp", "Ollama"],
    "inference-serving": ["vLLM", "llama.cpp", "Ollama"],
}


def text(page: Path) -> str:
    return page.read_text(encoding="utf-8")


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.stem)
def test_cited_paths_and_symbols_exist(page: Path):
    cites = CITE_RE.findall(text(page))
    assert sum(1 for _, sym in cites if sym) >= 10, f"{page.name} cites too few symbols"
    missing = []
    for rel, symbol in cites:
        path = ROOT / rel.rstrip(".,:")
        if not path.exists():
            missing.append(f"{rel} (no such file)")
        elif symbol and not symbol_exists(path, symbol):
            missing.append(f"{rel}:{symbol}")
    assert not missing, f"{page.name} points at what does not exist:\n" + "\n".join(missing)


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.stem)
def test_named_settings_exist(page: Path):
    fields = {name.upper() for name in Settings.model_fields}
    named = set(SETTING_RE.findall(text(page)))
    assert named, f"{page.name} names no SLOP_ setting"
    unknown = sorted(n for n in named if n not in fields)
    assert not unknown, f"{page.name} names settings that do not exist: {unknown}"


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.stem)
def test_labs_sent_to_exist(page: Path):
    numbers = {a or b for a, b in LAB_RE.findall(text(page))}
    assert numbers, f"{page.name} sends the reader to no lab"
    missing = sorted(n for n in numbers if not list(LABS.glob(f"{n}-*.md")))
    assert not missing, f"{page.name} names labs that do not exist: {missing}"


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.stem)
def test_second_edition_sections_in_order(page: Path):
    body = text(page)
    positions = [body.find(f"\n{heading}\n") for heading in SECTIONS]
    missing = [h for h, p in zip(SECTIONS, positions, strict=True) if p < 0]
    assert not missing, f"{page.name} is missing {missing}"
    assert positions == sorted(positions), f"{page.name}: sections out of order"


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.stem)
def test_at_least_ten_answered_questions(page: Path):
    questions = text(page).split("\n## Questions you should be able to answer\n")[1]
    items = re.findall(r"^- \*\*(.+?)\*\*\s+(.+?)(?=^- \*\*|\Z)", questions, re.M | re.S)
    assert len(items) >= 10, f"{page.name} has {len(items)} questions"
    for question, answer in items:
        assert question.rstrip().endswith("?"), question
        assert len(answer.split()) >= 15, f"answer too short: {question}"


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.stem)
def test_relative_links_resolve(page: Path):
    broken = [
        target
        for target in re.findall(r"\]\((?!https?:|#)([^)#]+)", text(page))
        if not (page.parent / target).exists()
    ]
    assert not broken, f"{page.name}: {broken}"


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.stem)
def test_outside_tools_are_named_with_their_release(page: Path):
    """Library and server details go stale with releases; each tool the page describes is
    named once with the version its details were taken from, so a reader can tell."""
    body = re.sub(r"\s+", " ", text(page))
    unversioned = [
        tool
        for tool in VERSIONED[page.stem]
        if not re.search(rf"{re.escape(tool)} v?\d+\.\d+(?:\.\d+)?\b", body)
    ]
    assert not unversioned, f"{page.name} names no release for {unversioned}"


def test_a_tag_named_after_its_family_gets_that_family_profile():
    """The fine-tuning page tells readers to name a fine-tuned tag after its model family,
    because a `slop-` tag outside DERIVED_TAG_BASES gets no family profile."""
    from pydantic_ai.providers.ollama import OllamaProvider

    from slop_academy.llm import DERIVED_TAG_BASES, profile_model_name

    assert all(tag.startswith("slop-") for tag in DERIVED_TAG_BASES)
    assert profile_model_name("slop-grader-ft") == "slop-grader-ft"
    family = OllamaProvider.model_profile("qwen3-grader-ft")
    base = OllamaProvider.model_profile("qwen3:4b-instruct")
    unknown = OllamaProvider.model_profile("slop-grader-ft")
    assert family == base
    assert unknown != base


def test_the_kv_numbers_the_serving_page_uses_are_the_estimators():
    """The serving page's per-slot KV arithmetic rests on the estimator's byte sizes and on
    the chat model's pinned 8K context."""
    from slop_academy.vram import KV_BYTES

    assert KV_BYTES == {"f16": 2.0, "q8_0": 1.0, "q4_0": 0.5}
    modelfile = (ROOT / "ollama" / "slop-qwen3-4b-instruct.Modelfile").read_text(encoding="utf-8")
    assert "PARAMETER num_ctx 8192" in modelfile
    assert "PARAMETER num_gpu 99" in modelfile
    # 2 (K and V) x 36 layers x 8 KV heads x head dim 128 x 2 bytes, as the page works it out.
    per_token = 2 * 36 * 8 * 128 * 2
    assert per_token == 144 * 1024
    assert "144 KiB" in text(GUIDE / "inference-serving.md")
