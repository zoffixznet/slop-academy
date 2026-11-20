"""Labs 01 to 21 keep their section layout, and what they point at is still there: every linked
page and `#anchor` resolves, every "quoted phrase" in a reading-list bullet appears in a page or
repository file the bullet names, reading-guide item numbers exist, every backticked `name()`
call form is defined in this repository (or is a library or browser call listed below, or a
method the lab asks you to add), and every backticked `Class.member` on one of this
repository's classes names a member the class has.

The checks are the ones labs 27 to 38 run (`test_lab_pages_27_38.py`), adapted to the older
layout: labs 01 to 06 put "Background" before "Before you start", labs 07 to 12 add an
"Extension points that exist" section, and labs 07 and 09 measure under "How to measure it"
instead of "Eval command". A lab extended by a later part (lab 10) carries its time and
requirements after the goal and the part after its checkpoint questions."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from test_lab_pages_27_38 import (
    CALL_RE,
    GUIDE_LINK_RE,
    LIBRARY_CALLS,
    LINK_RE,
    NUMBERS_RE,
    QUOTED_RE,
    anchors,
    flat,
    guide_count,
    read,
    section,
)
from test_walkthroughs import _defined, repo_classes

ROOT = Path(__file__).resolve().parents[1]
LABS = sorted(
    p for p in (ROOT / "docs" / "labs").glob("[0-9][0-9]-*.md") if 1 <= int(p.name[:2]) <= 21
)
MEASURE = ("Eval command", "How to measure it")
PART_RE = re.compile(r"Part (\d+): .+")
EXTENSION_POINTS = "Extension points that exist"
# A repository file named in a reading-list bullet, whose text a quoted phrase may come from
# (the dataset card at the top of a YAML file, for instance).
REPO_FILE_RE = re.compile(r"`((?:src|evals|tests|docs|scripts|ollama)/[\w./-]+\.\w+)`")
MEMBER_RE = re.compile(r"`(?:[\w.]+\.)?([A-Z]\w+)\.(\w+)(?:\(\))?`")
JS_FUNCTION_RE = re.compile(r"^(?:async\s+)?function\s+(\w+)", re.M)
# Library calls these labs name in call form, beyond the ones labs 27 to 38 use.
OLDER_LAB_LIBRARY_CALLS = {
    "compile",  # langgraph StateGraph.compile
    "create",  # openai client.chat.completions.create
    "from_language",  # langchain RecursiveCharacterTextSplitter.from_language
    "get_state",  # langgraph CompiledStateGraph.get_state
    "infer_provider",  # pydantic_ai.providers.infer_provider
    "model_dump",  # pydantic BaseModel.model_dump
    "request_confirmation",  # google.adk ToolContext.request_confirmation
    "run_async",  # google.adk Runner.run_async
    "uuid4",  # uuid.uuid4
}
# What a lab asks the reader to add, named in call form before it exists.
ADDS = {"18-production-concerns.md": {"aanswer"}}


def headings(lab: Path) -> list[str]:
    return re.findall(r"^## (.+)$", read(lab), re.M)


def measure_section(lab: Path) -> str:
    name = next(h for h in headings(lab) if h in MEASURE)
    return section(read(lab), name)


@pytest.mark.parametrize("lab", LABS, ids=lambda p: p.name)
def test_sections_in_order(lab: Path):
    found = [("Eval command" if h in MEASURE else h) for h in headings(lab)]
    # A lab extended by later parts keeps them after its own checkpoint questions, each under a
    # "Part N: ..." heading whose subsections are ### headings.
    parts = [h for h in found if PART_RE.match(h)]
    assert found[len(found) - len(parts) :] == parts, "a later part sits inside part 1"
    assert [int(PART_RE.match(h)[1]) for h in parts] == list(range(2, 2 + len(parts)))
    found = found[: len(found) - len(parts)]
    # Time and requirements, where a lab has them, come before the reading list and background.
    if "Time and requirements" in found:
        reading = min(found.index(h) for h in ("Before you start", "Background"))
        assert 0 < found.index("Time and requirements") < reading, found
        found.remove("Time and requirements")
    # A lab that starts from a tagged commit instead of master (lab 20) says how, after the goal.
    start = ["Starting point"] if "Starting point" in found else []
    first = ["Before you start", "Background"]
    after_start = 1 + len(start)
    if found[after_start : after_start + 2] == first[::-1]:
        first = first[::-1]  # labs 01 to 06 give the background first
    middle = ["Where to work", EXTENSION_POINTS] if EXTENSION_POINTS in found else ["Where to work"]
    rest = ["Hints", "Eval command", "Stretch goal", "Checkpoint questions"]
    assert found == ["Goal", *start, *first, *middle, *rest]


def test_lab_20_starts_from_its_tag_not_from_master():
    """master moves to current releases, so lab 20's refresh starts from fixed pins: the page
    branches from the `lab-20-start` tag before anything else, and its background quotes the
    pins at that tag rather than the ones `pyproject.toml` has now."""
    lab = ROOT / "docs" / "labs" / "20-dependency-refresh.md"
    assert headings(lab)[:2] == ["Goal", "Starting point"]
    start = section(read(lab), "Starting point")
    assert "git switch -c lab-20 lab-20-start" in start
    assert "git worktree add -b lab-20 ../slop-lab-20 lab-20-start" in start
    background = section(read(lab), "Background")
    assert background.lstrip().startswith("At `lab-20-start`, `pyproject.toml` pins")


PIN_RE = re.compile(r"([a-z0-9-]+(?:\[[a-z]+\])?)==([0-9][0-9.]*)")


def pins_at(ref: str) -> dict[str, str] | None:
    """The exact pins `pyproject.toml` carries at a git ref, or None when the ref is not here
    (a clone without the tag, or a source tree without git)."""
    import subprocess

    try:
        shown = subprocess.run(
            ["git", "show", f"{ref}:pyproject.toml"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return dict(PIN_RE.findall(shown.stdout)) if shown.returncode == 0 else None


def test_pins_at_reads_a_ref_and_reports_a_missing_one():
    assert pins_at("no-such-ref-anywhere") is None
    head = pins_at("HEAD")
    if head is None:
        pytest.skip("not a git checkout")
    assert head == dict(PIN_RE.findall((ROOT / "pyproject.toml").read_text(encoding="utf-8")))


def test_lab_20_background_quotes_the_pins_its_tag_carries():
    """The page promises that the pins in its background are the ones at `lab-20-start`. Where
    the tag exists, every `name==version` the background quotes must be that commit's pin, so a
    tag put on the wrong commit (one after the pins moved) fails here."""
    tagged = pins_at("lab-20-start")
    if tagged is None:
        pytest.skip("no lab-20-start tag in this clone")
    background = section(read(ROOT / "docs" / "labs" / "20-dependency-refresh.md"), "Background")
    quoted = PIN_RE.findall(background.lstrip().split("\n\n", 1)[0])
    assert len(quoted) >= 10
    assert {name: tagged.get(name) for name, _ in quoted} == dict(quoted)


def test_lab_20_runs_the_second_tree_with_its_own_launcher():
    """`make install-cli` links `slop` to the checkout it ran in, and the launcher runs that
    checkout's environment from any directory. In a second tree at the tag the linked command
    would run master's code on master's pins, so the page has to send the learner to the tree's
    own launcher."""
    launcher = (ROOT / "slop").read_text(encoding="utf-8")
    assert 'exe="$root/.venv/bin/slop"' in launcher  # the link's target decides the environment
    assert "install-cli:" in (ROOT / "Makefile").read_text(encoding="utf-8")
    start = section(read(ROOT / "docs" / "labs" / "20-dependency-refresh.md"), "Starting point")
    after_worktree = start.split("git worktree add", 1)[1]
    assert "`./slop`" in after_worktree and "`uv run slop`" in after_worktree
    assert "`make install-cli`" in after_worktree
    assert "`uv sync` again" in after_worktree  # the single tree, back on master


@pytest.mark.parametrize("lab", LABS, ids=lambda p: p.name)
def test_links_and_anchors_resolve(lab: Path):
    broken = []
    for target, anchor in LINK_RE.findall(read(lab)):
        page = (lab.parent / target).resolve()
        if not page.exists():
            broken.append(target)
        elif anchor and anchor not in anchors(page):
            broken.append(f"{target}#{anchor}")
    assert not broken, broken


@pytest.mark.parametrize("lab", LABS, ids=lambda p: p.name)
def test_reading_list_quotes_name_real_sections(lab: Path):
    """A quoted phrase in a "Before you start" bullet is a section or a heading of something
    the bullet points at: a linked page, or a repository file named in backticks."""
    missing = []
    bullets = re.split(r"\n(?=- )", section(read(lab), "Before you start").strip())
    for bullet in bullets:
        pages = [(lab.parent / t).resolve() for t, _ in LINK_RE.findall(bullet)]
        pages += [ROOT / f for f in REPO_FILE_RE.findall(bullet)]
        texts = [flat(read(p)) for p in pages if p.is_file()]
        for phrase in QUOTED_RE.findall(flat(bullet)):
            if not any(phrase in t for t in texts):
                missing.append(f"{bullet[:50]!r}: {phrase!r}")
    assert not missing, "\n".join(missing)


def test_reading_guide_item_numbers_exist():
    refs, bad = 0, []
    for lab in LABS:
        text = read(lab)
        links = list(GUIDE_LINK_RE.finditer(text))
        for i, link in enumerate(links):
            end = links[i + 1].start() if i + 1 < len(links) else len(text)
            segment = text[link.end() : end].split("\n- ")[0]
            for kind, numbers in NUMBERS_RE.findall(segment):
                for n in re.findall(r"\d+", numbers):
                    refs += 1
                    if int(n) > guide_count(link.group(1), kind):
                        bad.append(f"{lab.name}: {link.group(1)} {kind} {n}")
    assert refs >= 2 and not bad, bad


@pytest.mark.parametrize("lab", LABS, ids=lambda p: p.name)
def test_checkpoint_questions_are_numbered(lab: Path):
    numbers = re.findall(r"^(\d+)\. ", section(read(lab), "Checkpoint questions"), re.M)
    assert 2 <= len(numbers) <= 3 and numbers == [str(i) for i in range(1, len(numbers) + 1)]


@pytest.mark.parametrize("lab", LABS, ids=lambda p: p.name)
def test_eval_commands_name_the_lab(lab: Path):
    names = re.findall(r"-x (\S+)", measure_section(lab))
    assert all(n.startswith(f"lab{lab.name[:2]}-") for n in names), names


def test_call_forms_are_defined():
    source = "\n".join(
        read(p) for d in ("src", "tests", "scripts") for p in sorted((ROOT / d).rglob("*.py"))
    )
    defined = {
        m.group(1) or m.group(2)
        for m in re.finditer(r"^\s*(?:async\s+)?def\s+(\w+)|^\s*class\s+(\w+)", source, re.M)
    }
    defined |= set(re.findall(r"self\.(\w+)\s*[:=]", source))
    for js in sorted((ROOT / "src" / "slop_academy" / "web" / "static").glob("*.js")):
        defined |= set(JS_FUNCTION_RE.findall(read(js)))
    known = defined | LIBRARY_CALLS | OLDER_LAB_LIBRARY_CALLS
    missing, unused = [], []
    for lab in LABS:
        names = {a or b for a, b in CALL_RE.findall(read(lab))}
        adds = ADDS.get(lab.name, set())
        missing += [f"{lab.name}: {n}()" for n in sorted(names - known - adds)]
        unused += [f"{lab.name}: {n}()" for n in sorted(adds - (names - defined))]
    assert not missing, "\n".join(missing)
    assert not unused, (
        "ADDS entries a lab no longer names, or that now exist (re-read the lab):\n"
        + "\n".join(unused)
    )


@pytest.mark.parametrize("lab", LABS, ids=lambda p: p.name)
def test_class_members_exist(lab: Path):
    """`Class.member` (or `module.Class.member()`) on one of this repository's classes names
    a member defined on it. Framework classes and pydantic's `model_*` methods are skipped."""
    classes = repo_classes()
    missing = [
        f"{cls}.{member}"
        for cls, member in MEMBER_RE.findall(read(lab))
        if cls in classes
        and not member.startswith("model_")
        and not any(_defined(c.body, member) for c in classes[cls])
    ]
    assert not missing, f"{lab.name} names members that do not exist:\n" + "\n".join(missing)


def test_the_checks_cover_every_early_lab():
    assert [int(p.name[:2]) for p in LABS] == list(range(1, 22))
