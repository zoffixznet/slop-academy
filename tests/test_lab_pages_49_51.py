"""Labs 49 to 51 get the checks labs 52 to 54 get: the section layout, links and anchors,
reading-list quotes, numbered checkpoint questions, experiment names that carry the lab number,
symbols named with the file that defines them, settings that exist or are named as additions,
case ids that exist, and the counts they quote from the files they measure with. They also say
how long they take, what needs the GPU, and which pinned dependencies they add."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

import test_lab_pages_22_42 as pages
import test_lab_pages_27_38 as base

ROOT = Path(__file__).resolve().parents[1]
LABS = sorted(
    p for p in (ROOT / "docs" / "labs").glob("[0-9][0-9]-*.md") if 49 <= int(p.name[:2]) <= 51
)
# Library calls the labs name in call form: pdfplumber's page rendering for OCR.
LIBRARY_CALLS = base.LIBRARY_CALLS | {"to_image"}
# Settings read from the environment directly rather than through Settings.
ENV_ONLY = {"SLOP_CORPUS_MANIFEST"}


def test_the_three_labs_exist():
    assert [p.name[:2] for p in LABS] == ["49", "50", "51"]


@pytest.mark.parametrize("lab", LABS, ids=lambda p: p.name)
def test_sections_in_order(lab: Path):
    base.test_sections_in_order(lab)


@pytest.mark.parametrize("lab", LABS, ids=lambda p: p.name)
def test_links_and_anchors_resolve(lab: Path):
    base.test_links_and_anchors_resolve(lab)


@pytest.mark.parametrize("lab", LABS, ids=lambda p: p.name)
def test_reading_list_quotes_name_real_sections(lab: Path):
    base.test_reading_list_quotes_name_real_sections(lab)


@pytest.mark.parametrize("lab", LABS, ids=lambda p: p.name)
def test_checkpoint_questions_are_numbered(lab: Path):
    base.test_checkpoint_questions_are_numbered(lab)


@pytest.mark.parametrize("lab", LABS, ids=lambda p: p.name)
def test_eval_commands_name_the_lab(lab: Path):
    base.test_eval_commands_name_the_lab(lab)


@pytest.mark.parametrize("lab", LABS, ids=lambda p: p.name)
def test_settings_exist_or_are_named_as_additions(lab: Path, monkeypatch):
    monkeypatch.setattr(pages, "real_settings", lambda real=pages.real_settings: real() | ENV_ONLY)
    pages.test_settings_exist_or_are_named_as_additions(lab)


@pytest.mark.parametrize("lab", LABS, ids=lambda p: p.name)
def test_named_case_ids_exist(lab: Path):
    named = set(pages.CASE_ID_RE.findall(base.read(lab)))
    assert not named - pages.all_case_ids(), sorted(named - pages.all_case_ids())


@pytest.mark.parametrize("lab", LABS, ids=lambda p: p.name)
def test_the_goal_says_how_long_it_takes_and_what_needs_the_gpu(lab: Path):
    goal = base.section(base.read(lab), "Goal")
    assert re.search(r"^Time: about \d+ to \d+ hours hands-on", goal, re.M), lab.name
    assert "GPU" in goal, lab.name


@pytest.mark.parametrize("lab", LABS, ids=lambda p: p.name)
def test_dependencies_are_named(lab: Path):
    assert "- Dependencies:" in base.section(base.read(lab), "Before you start"), lab.name


@pytest.mark.parametrize(
    "number,pins",
    [
        (49, ["pdfplumber==", "pytesseract=="]),
        (50, ["vllm==", "langchain-openai=="]),
    ],
)
def test_the_dependencies_a_lab_installs_are_pinned(number: int, pins: list[str]):
    lab = next(p for p in LABS if p.name.startswith(f"{number}-"))
    deps = base.section(base.read(lab), "Before you start").split("- Dependencies:", 1)[1]
    for pin in pins:
        assert re.search(re.escape(pin) + r"\d", deps), (lab.name, pin)


def test_symbols_are_defined_in_the_files_named():
    checked, wrong = 0, []
    for page in LABS:
        for symbol, rel in pages.SYMBOL_IN_FILE_RE.findall(pages.flat(page)):
            path = ROOT / rel
            name = symbol.split("(")[0].split(".")[-1]
            checked += 1
            if not path.is_file() or name not in pages.defined_names(path):
                wrong.append(f"{page.name}: {symbol} in {rel}")
    assert checked >= 6 and not wrong, "\n".join(wrong)


def test_call_forms_are_defined():
    source = "\n".join(
        base.read(p) for d in ("src", "tests", "scripts") for p in sorted((ROOT / d).rglob("*.py"))
    )
    defined = {
        m.group(1) or m.group(2)
        for m in re.finditer(r"^\s*(?:async\s+)?def\s+(\w+)|^\s*class\s+(\w+)", source, re.M)
    }
    defined |= set(re.findall(r"self\.(\w+)\s*[:=]", source))
    missing = []
    for page in LABS:
        names = {a or b for a, b in base.CALL_RE.findall(base.read(page))}
        missing += [f"{page.name}: {n}()" for n in sorted(names - defined - LIBRARY_CALLS)]
    assert not missing, "\n".join(missing)


def _count(path: str, key: str) -> int:
    return len(yaml.safe_load((ROOT / path).read_text(encoding="utf-8"))[key])


@pytest.mark.parametrize(
    "number,phrase,count",
    [
        (49, r"`evals/datasets/documents.yaml` has (\d+) cases", _count("evals/datasets/documents.yaml", "cases")),
    ],
)  # fmt: skip
def test_counts_match_the_files(number: int, phrase: str, count: int):
    lab = next(p for p in LABS if p.name.startswith(f"{number}-"))
    m = re.search(phrase, pages.flat(lab))
    assert m and int(m.group(1)) == count, (phrase, count)


def test_lab_49_counts_the_sample_files_in_words():
    files = [p for p in (ROOT / "evals/documents/files").rglob("*") if p.is_file()]
    words = {8: "eight"}
    text = pages.flat(next(p for p in LABS if p.name.startswith("49-")))
    assert f"({words[len(files)]} files in `evals/documents/files/`)" in text
