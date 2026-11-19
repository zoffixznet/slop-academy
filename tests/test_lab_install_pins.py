"""Install commands and dependency lists in the lab pages and solution notes pin the versions
`pyproject.toml` pins.

A lab that adds an extra (`uv add --optional mcp "pydantic-ai-slim[mcp]==..."`) or swaps a
package for its GPU build has to name the version the project already pins: a second pin of
the same package at another version does not resolve, and a swap to an older build quietly
downgrades it. So every `name==version` in a fenced block of `docs/labs/` whose package is a
main dependency must carry that dependency's pin. Lab 20's notes are left out: they record
refreshes from the lab's fixed starting point and quote the pins those moved from and to.
"""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LABS = ROOT / "docs" / "labs"
# Drop-in builds of a pinned package that install the same version line.
SAME_PACKAGE = {"fastembed-gpu": "fastembed"}
HISTORICAL = {LABS / "solutions" / "20-dependency-refresh.md"}
PIN = re.compile(r"(?<![\w.-])([A-Za-z][\w.-]*)(?:\[[^\]]*\])?==([0-9][0-9A-Za-z.]*[0-9A-Za-z])")


def main_pins() -> dict[str, str]:
    deps = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    pins = {}
    for dep in deps["dependencies"]:
        if m := PIN.fullmatch(dep):
            pins[m[1].lower()] = m[2]
    return pins


def quoted_pins(text: str) -> list[tuple[str, str]]:
    found = []
    for block in re.findall(r"^\s*```[^\n]*\n(.*?)^\s*```", text, re.S | re.M):
        for m in PIN.finditer(block):
            name = m[1].lower()
            found.append((SAME_PACKAGE.get(name, name), m[2]))
    return found


def test_the_main_pins_are_read():
    pins = main_pins()
    assert {"pydantic-ai-slim", "fastembed", "google-adk", "litellm"} <= set(pins)


def test_the_scanner_finds_pins_in_install_commands_and_dependency_lists():
    text = (
        "```sh\n  uv pip install --python .venv-gpu fastembed-gpu==0.1.0\n```\n"
        '```toml\n"pydantic-ai-slim[mcp,openai]==0.2.0",\n```\n'
        "Outside a block: litellm==0.3.0\n"
    )
    assert quoted_pins(text) == [("fastembed", "0.1.0"), ("pydantic-ai-slim", "0.2.0")]


def test_lab_install_pins_match_pyproject():
    pins = main_pins()
    wrong = []
    for page in sorted(LABS.rglob("*.md")):
        if page in HISTORICAL:
            continue
        for name, quoted in quoted_pins(page.read_text(encoding="utf-8")):
            if name in pins and quoted != pins[name]:
                wrong.append(f"{page.relative_to(ROOT)}: {name}=={quoted}, pinned {pins[name]}")
    assert not wrong, "\n".join(wrong)
