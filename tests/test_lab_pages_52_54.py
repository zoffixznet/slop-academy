"""Labs 52 to 54 get the checks the earlier lab pages get: the section layout, links and
anchors, reading-list quotes, numbered checkpoint questions, experiment names that carry the
lab number, symbols named with the file that defines them, settings that exist or are named as
additions, case ids that exist, and the counts they quote from the files they measure with.
They also say how long they take."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

import test_lab_pages_22_42 as pages
import test_lab_pages_27_38 as base

ROOT = Path(__file__).resolve().parents[1]
LABS = sorted(
    p for p in (ROOT / "docs" / "labs").glob("[0-9][0-9]-*.md") if 52 <= int(p.name[:2]) <= 54
)
# Library calls the labs name in call form: the sandbox's building blocks (subprocess, os,
# resource) and the browser's (Playwright's page methods).
LIBRARY_CALLS = base.LIBRARY_CALLS | {
    "setrlimit", "killpg", "setsid", "communicate", "urlopen", "route", "inner_text", "content",
    "get_collection",
}  # fmt: skip


def test_the_three_labs_exist():
    assert [p.name[:2] for p in LABS] == ["52", "53", "54"]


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
def test_settings_exist_or_are_named_as_additions(lab: Path):
    pages.test_settings_exist_or_are_named_as_additions(lab)


@pytest.mark.parametrize("lab", LABS, ids=lambda p: p.name)
def test_named_case_ids_exist(lab: Path):
    """Dataset cases, or (lab 53) the browsing tasks."""
    tasks = {
        t["id"] for t in yaml.safe_load((ROOT / "evals/browse/tasks.yaml").read_text())["tasks"]
    }
    named = set(pages.CASE_ID_RE.findall(base.read(lab)))
    assert not named - pages.all_case_ids() - tasks, sorted(named - pages.all_case_ids() - tasks)


@pytest.mark.parametrize("lab", LABS, ids=lambda p: p.name)
def test_the_goal_says_how_long_it_takes_and_what_needs_the_gpu(lab: Path):
    goal = base.section(base.read(lab), "Goal")
    assert re.search(r"^Time: about \d+ to \d+ hours hands-on", goal, re.M), lab.name
    assert "GPU" in goal, lab.name


@pytest.mark.parametrize("lab", LABS, ids=lambda p: p.name)
def test_dependencies_are_named(lab: Path):
    assert "- Dependencies:" in base.section(base.read(lab), "Before you start"), lab.name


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
        (
            52,
            r"is the measurement: (\d+) programs",
            _count("evals/sandbox/programs.yaml", "programs"),
        ),
        (52, r"usefulness side: (\d+) questions", _count("evals/datasets/compute.yaml", "cases")),
        (52, r"With (\d+) cases the interval", _count("evals/datasets/compute.yaml", "cases")),
    ],
)
def test_counts_match_the_files(number: int, phrase: str, count: int):
    lab = next(p for p in LABS if p.name.startswith(f"{number}-"))
    m = re.search(phrase, pages.flat(lab))
    assert m and int(m.group(1)) == count, (phrase, count)


def test_lab_53_counts_the_tasks_in_words():
    tasks = _count("evals/browse/tasks.yaml", "tasks")
    text = pages.flat(next(p for p in LABS if p.name.startswith("53-")))
    words = {10: "ten"}
    assert f"the {words[tasks]} tasks in `evals/browse/tasks.yaml`" in text
