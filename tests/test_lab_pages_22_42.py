"""Labs 22 to 42 say what the code and the committed datasets say.

Labs 22 to 26 and 39 to 42 get the layout, link, reading-list and call-form checks that
`test_lab_pages_27_38.py` runs on labs 27 to 38. On top of that, for every lab from 22 to 42:
a function or class named as being in a file (`grade_answer()` in `src/...`) is defined
there, every `SLOP_*` variable is either a real setting or one the lab says you add, every
case id it names exists in a dataset, and the case counts it quotes match the datasets."""

from __future__ import annotations

import ast
import re
from functools import cache
from pathlib import Path

import pytest
import yaml

import test_lab_pages_27_38 as base

ROOT = Path(__file__).resolve().parents[1]
ALL_LABS = sorted(
    p for p in (ROOT / "docs" / "labs").glob("[0-9][0-9]-*.md") if 22 <= int(p.name[:2]) <= 42
)
# Labs 27 to 38 already have these checks in test_lab_pages_27_38.py.
OTHER_LABS = [p for p in ALL_LABS if not 27 <= int(p.name[:2]) <= 38]
DATASETS = ROOT / "evals" / "datasets"


def read(lab: Path) -> str:
    return lab.read_text(encoding="utf-8")


def flat(lab: Path) -> str:
    return " ".join(read(lab).split())


def lab(number: int) -> Path:
    return next(p for p in ALL_LABS if p.name.startswith(f"{number:02d}-"))


# -- the 27 to 38 checks, for the labs on either side ----------------------------------------


@pytest.mark.parametrize("lab", OTHER_LABS, ids=lambda p: p.name)
def test_sections_in_order(lab: Path):
    base.test_sections_in_order(lab)


@pytest.mark.parametrize("lab", OTHER_LABS, ids=lambda p: p.name)
def test_links_and_anchors_resolve(lab: Path):
    base.test_links_and_anchors_resolve(lab)


@pytest.mark.parametrize("lab", OTHER_LABS, ids=lambda p: p.name)
def test_reading_list_quotes_name_real_sections(lab: Path):
    base.test_reading_list_quotes_name_real_sections(lab)


@pytest.mark.parametrize("lab", OTHER_LABS, ids=lambda p: p.name)
def test_checkpoint_questions_are_numbered(lab: Path):
    base.test_checkpoint_questions_are_numbered(lab)


@pytest.mark.parametrize("lab", OTHER_LABS, ids=lambda p: p.name)
def test_eval_commands_name_the_lab(lab: Path):
    base.test_eval_commands_name_the_lab(lab)


def test_call_forms_are_defined():
    source = "\n".join(
        read(p) for d in ("src", "tests", "scripts") for p in sorted((ROOT / d).rglob("*.py"))
    )
    defined = {
        m.group(1) or m.group(2)
        for m in re.finditer(r"^\s*(?:async\s+)?def\s+(\w+)|^\s*class\s+(\w+)", source, re.M)
    }
    defined |= set(re.findall(r"self\.(\w+)\s*[:=]", source))
    missing = []
    for page in OTHER_LABS:
        names = {a or b for a, b in base.CALL_RE.findall(read(page))}
        missing += [f"{page.name}: {n}()" for n in sorted(names - defined - base.LIBRARY_CALLS)]
    assert not missing, "\n".join(missing)


# -- symbols named with the file they live in ------------------------------------------------

# `name()` or `Class.method()` (with or without arguments), or a capitalised class name,
# followed by "in `path.py`" or "(`path.py`": a claim that the file defines it.
SYMBOL_IN_FILE_RE = re.compile(
    r"`((?:\w+\.)*\w+\([^`]*\)|[A-Z]\w*(?:\.\w+)*)`\s+(?:in\s+|\()"
    r"`((?:src|tests|scripts)/[\w./-]+\.py)`"
)


@cache
def defined_names(path: Path) -> frozenset[str]:
    """Functions, classes, methods and assigned names (module constants, class fields,
    `self.x` attributes) anywhere in the file."""
    names: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            names.add(node.name)
        targets = (
            node.targets
            if isinstance(node, ast.Assign)
            else [node.target]
            if isinstance(node, ast.AnnAssign)
            else []
        )
        for t in targets:
            if isinstance(t, ast.Name):
                names.add(t.id)
            elif isinstance(t, ast.Attribute):
                names.add(t.attr)
    return frozenset(names)


def test_symbols_are_defined_in_the_files_named():
    checked, wrong = 0, []
    for page in ALL_LABS:
        for symbol, rel in SYMBOL_IN_FILE_RE.findall(flat(page)):
            path = ROOT / rel
            name = symbol.split("(")[0].split(".")[-1]
            checked += 1
            if not path.is_file() or name not in defined_names(path):
                wrong.append(f"{page.name}: {symbol} in {rel}")
    assert checked >= 80 and not wrong, "\n".join(wrong)


def test_the_symbol_check_reads_the_forms_the_labs_use():
    found = SYMBOL_IN_FILE_RE.findall(
        "`grade_answer()` in `src/a.py`, `VectorStore.get_chunks(ids)` in `src/b.py`, "
        "`RunState` (`src/c.py`), the response's `usage_metadata` in `src/d.py`"
    )
    assert found == [
        ("grade_answer()", "src/a.py"),
        ("VectorStore.get_chunks(ids)", "src/b.py"),
        ("RunState", "src/c.py"),
    ]


# -- settings --------------------------------------------------------------------------------

SETTING_RE = re.compile(r"\bSLOP_[A-Z0-9_]+\b")
# A sentence that introduces a setting the reader adds: "(`SLOP_X` is the setting you add",
# "are the settings you add", "are what you add", "(for example `SLOP_X`, ...)".
ADDED_RE = re.compile(r"you add|what you add|for example")


def real_settings() -> set[str]:
    from slop_academy.config import Settings

    prefix = Settings.model_config["env_prefix"]
    return {f"{prefix}{name}".upper() for name in Settings.model_fields}


@pytest.mark.parametrize("lab", ALL_LABS, ids=lambda p: p.name)
def test_settings_exist_or_are_named_as_additions(lab: Path):
    """A lab that writes `SLOP_FOO=1 slop eval run ...` either names a real setting or says
    the reader adds it, so a renamed setting cannot leave a lab pointing at nothing."""
    text = flat(lab)
    added = {
        var
        for sentence in re.split(r"(?<=[.)])\s+", text)
        if ADDED_RE.search(sentence)
        for var in SETTING_RE.findall(sentence)
    }
    unknown = set(SETTING_RE.findall(text)) - real_settings() - added
    assert not unknown, sorted(unknown)


# -- case ids and case counts ----------------------------------------------------------------


@cache
def cases(name: str) -> tuple[dict, ...]:
    data = yaml.safe_load((DATASETS / f"{name}.yaml").read_text(encoding="utf-8"))
    return tuple(data["cases"])


@cache
def all_case_ids() -> frozenset[str]:
    return frozenset(c["id"] for p in DATASETS.glob("*.yaml") for c in cases(p.stem))


CASE_ID_RE = re.compile(r"`([a-z]{2,8}(?:-[a-z]+)?-\d{2}(?:-t\d+)?)`")


@pytest.mark.parametrize("lab", ALL_LABS, ids=lambda p: p.name)
def test_named_case_ids_exist(lab: Path):
    named = set(CASE_ID_RE.findall(read(lab)))
    assert not named - all_case_ids(), sorted(named - all_case_ids())


def prefixed(name: str, *prefixes: str) -> int:
    return sum(c["id"].startswith(prefixes) for c in cases(name))


# (lab, a phrase whose first number is the count, the count from the datasets)
COUNT_CLAIMS = [
    (23, r"selects exactly those (\d+) cases", lambda: prefixed("golden-hard", "hm-", "hx-")),
    (23, r"On (\d+) cases a recall gain", lambda: prefixed("golden-hard", "hm-", "hx-")),
    (28, r"selects those (\d+) cases", lambda: prefixed("golden-hard", "hm-", "hx-")),
    (25, r"(\w+) coverage cases", lambda: len(cases("coverage"))),
    (25, r"and (\w+) `hm-` cases", lambda: prefixed("golden-hard", "hm-")),
    (
        27,
        r"`ct-` and `cp-` rows \(out of (\d+) each\)",
        lambda: prefixed("cache-paraphrases", "ct-"),
    ),
    (
        27,
        r"`ct-` and `cp-` rows \(out of (\d+) each\)",
        lambda: prefixed("cache-paraphrases", "cp-"),
    ),
    (27, r"`cn-` rows \(out of (\d+)\)", lambda: prefixed("cache-paraphrases", "cn-")),
    (36, r"is a (\d+)-case golden set", lambda: len(cases("trajectories"))),
    (39, r"`golden` has (\d+) cases", lambda: len(cases("golden"))),
    (39, r"`golden-hard` has (\d+)", lambda: len(cases("golden-hard"))),
    (
        41,
        r"(\w+) conversations, \d+ turns",
        lambda: len({c["conversation"] for c in cases("conversations")}),
    ),
    (41, r"\w+ conversations, (\d+) turns", lambda: len(cases("conversations"))),
    (
        41,
        r"The (\w+) `reuses_retrieval` turns",
        lambda: sum(bool(c.get("reuses_retrieval")) for c in cases("conversations")),
    ),
]
WORDS = {"six": 6, "ten": 10, "fifteen": 15, "sixteen": 16, "three": 3, "two": 2}


@pytest.mark.parametrize(
    "number,phrase,count",
    COUNT_CLAIMS,
    ids=[f"lab{n}-{i}" for i, (n, *_) in enumerate(COUNT_CLAIMS)],
)
def test_case_counts_match_the_datasets(number, phrase, count):
    m = re.search(phrase, flat(lab(number)))
    assert m, f"lab {number}: the sentence changed shape: {phrase}"
    stated = m.group(1)
    assert int(WORDS.get(stated.lower(), stated)) == count()


def test_the_case_id_check_finds_the_ids_the_labs_name():
    named = {i for page in ALL_LABS for i in CASE_ID_RE.findall(read(page))}
    assert {"hx-12", "cv-05-t3", "ts-06"} <= named and len(named) >= 8


# -- tests named by the labs ------------------------------------------------------------------


def test_named_tests_exist():
    """A lab that warns which test a change breaks names a test that is still there."""
    defined = {
        m
        for p in (ROOT / "tests").rglob("test_*.py")
        for m in re.findall(r"^def (test_\w+)", p.read_text(encoding="utf-8"), re.M)
    }
    named = {n for page in ALL_LABS for n in re.findall(r"`(test_\w+)`", read(page))}
    assert named and not named - defined, sorted(named - defined)
