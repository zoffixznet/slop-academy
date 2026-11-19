"""docs/cli.md stays in step with the CLI.

The generated blocks are rendered again from the live Typer app and must match the page byte
for byte; every command needs a section with a heading, and no section may outlive its
command. The hand-written parts are held to what can be checked mechanically: the exit-code
table names every error class with its real code, and every `SLOP_*` setting the page names
exists. `tests/test_docs_commands.py` parses the page's examples against the CLI.
"""

from __future__ import annotations

import importlib.util
import inspect
import re
import sys
from pathlib import Path

import pytest

from slop_academy import errors
from slop_academy.config import Settings

ROOT = Path(__file__).resolve().parents[1]
PAGE = ROOT / "docs" / "cli.md"

_spec = importlib.util.spec_from_file_location("cli_reference", ROOT / "scripts/cli_reference.py")
ref = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = ref  # dataclasses look their module up while the class is built
_spec.loader.exec_module(ref)

FIX = "run `uv run python scripts/cli_reference.py` and review the diff of docs/cli.md"
# Settings read from the environment only, so they are not Settings fields.
ENV_ONLY = {"SLOP_HOME", "SLOP_CORPUS_MANIFEST"}


@pytest.fixture(scope="module")
def text() -> str:
    return PAGE.read_text(encoding="utf-8")


def test_generated_blocks_match_the_cli(text):
    problems = ref.problems(text)
    assert not problems, (
        "docs/cli.md is out of step with the CLI:\n" + "\n".join(problems) + (f"\n{FIX}")
    )


def test_regenerating_changes_nothing(text):
    assert ref.regenerate(text) == text, FIX


def test_every_command_has_a_heading_right_above_its_block(text):
    for c in ref.commands():
        heading = "## slop" if c.path == "slop" else f"### {c.path}"
        m = re.search(rf"^{re.escape(heading)}\n(.*?)^<!-- cli-reference: ", text, re.M | re.S)
        assert m, f"no `{heading}` heading before the block for {c.path}"
        assert "<!-- /cli-reference -->" not in m[1], f"{c.path}: the heading is not its own"
        assert "\n#" not in m[1], f"{c.path}: another heading sits between it and its block"


def test_the_contents_and_command_tables_link_to_real_headings(text):
    anchors = {
        re.sub(r"[^\w\s-]", "", h.strip().lower()).replace(" ", "-")
        for h in re.findall(r"^#{2,4} (.+)$", text, re.M)
    }
    links = set(re.findall(r"\]\(#([^)]+)\)", text))
    assert links, "the page should link to its own sections"
    assert links <= anchors, sorted(links - anchors)


ERROR_CLASS_RE = re.compile(
    r"^class \w+\(\w*(?:Error|NotFound|Unavailable|Pulled|Built|Locked|Mismatch|Exceeded|Timeout)\):",
    re.M,
)


def _error_classes() -> list[type[errors.SlopError]]:
    """Every SlopError subclass in the package, wherever it is defined."""
    src = ROOT / "src"
    for path in sorted((src / "slop_academy").rglob("*.py")):
        if ERROR_CLASS_RE.search(path.read_text(encoding="utf-8")):
            importlib.import_module(".".join(path.relative_to(src).with_suffix("").parts))
    found, todo = [], [errors.SlopError]
    while todo:
        cls = todo.pop()
        found.append(cls)
        todo.extend(cls.__subclasses__())
    return [c for c in found if c.__module__.startswith("slop_academy")]


def exit_code_rows(text: str) -> dict[int, str]:
    """Code -> the "Raised by" cell of the exit-code table."""
    table = text.split("## Exit codes", 1)[1].split("\n## ", 1)[0]
    rows = {}
    for line in table.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) == 3 and cells[0].isdigit():
            rows[int(cells[0])] = cells[2]
    return rows


def test_the_exit_code_table_names_every_error_class_with_its_code(text):
    rows = exit_code_rows(text)
    assert set(rows) == {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 130}
    classes = _error_classes()
    assert len(classes) >= 15
    wrong = []
    for cls in classes:
        listed = [code for code, cell in rows.items() if f"`{cls.__name__}`" in cell]
        if listed != [cls.exit_code]:
            wrong.append(f"{cls.__name__}: exits {cls.exit_code}, listed under {listed}")
    assert not wrong, "\n".join(wrong)


def test_every_named_setting_exists(text):
    fields = {f"SLOP_{name.upper()}" for name in Settings.model_fields} | ENV_ONLY
    named = set(re.findall(r"\bSLOP_[A-Z_]+[A-Z]\b", text))
    assert named, "the page should name the settings each command reads"
    assert named <= fields, sorted(named - fields)


def test_the_checker_catches_drift(text):
    first = next(iter(ref.blocks(text)))
    stale = text.replace(ref.blocks(text)[first], "Usage: something else\n", 1)
    assert f"{first}: the generated block is out of date" in ref.problems(stale)
    assert ref.regenerate(stale) == text
    gone = re.sub(
        r"<!-- cli-reference: slop vram -->.*?<!-- /cli-reference -->",
        "",
        text,
        count=1,
        flags=re.S,
    )
    assert "slop vram: no generated block" in ref.problems(gone)
    assert "<!-- cli-reference: slop vram -->" in ref.regenerate(gone)
    extra = text + "\n<!-- cli-reference: slop nope -->\nx\n<!-- /cli-reference -->\n"
    assert "slop nope: no such command (delete its section)" in ref.problems(extra)


def test_options_render_with_their_types_choices_and_defaults():
    by_path = {c.path: c for c in ref.commands()}
    run = ref.render(by_path["slop eval run"])
    assert "Usage: slop eval run [OPTIONS]" in run
    assert (
        "| `--engine`, `-e` | `chain`, `langgraph`, `pydantic-ai`, `adk`, `lc-agent`, "
        "`lc-files`, `lc-hybrid` | `chain` |" in run
    )
    assert "| `--judge` / `--no-judge` | flag | `--judge` |" in run
    assert "| `--limit`, `-n` | integer |  |" in run
    assert "--help" not in run.split("Examples from")[0]
    diff = ref.render(by_path["slop eval diff"])
    assert "Usage: slop eval diff [OPTIONS] RUN_A RUN_B" in diff
    assert "| `RUN_A` | yes |" in diff
    assert "Usage: slop ask [OPTIONS] [QUESTION]" in ref.render(by_path["slop ask"])
    group = ref.render(by_path["slop eval"])
    assert "[`slop eval run`](#slop-eval-run)" in group
    assert "Repeatable." in ref.render(by_path["slop ingest"])
    assert inspect.cleandoc(by_path["slop curriculum"].cmd.help) in ref.render(
        by_path["slop curriculum"]
    )
