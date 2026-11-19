"""What the second part of lab 20 (supply chain and compliance) builds on, and its page.

`OllamaClient.tags()` returns every model the server holds with its manifest digest and
details, and `OllamaClient.show()` the licence text and the Modelfile that names the weights
blob. Nothing in the repository scans `.pth` files, checks pins, sniffs weight formats, records
weight digests with a run, or holds a model card or a governance page: that is the lab."""

from __future__ import annotations

import re
from pathlib import Path

import test_lab_pages_27_38 as base

ROOT = Path(__file__).resolve().parents[1]
LAB = ROOT / "docs" / "labs" / "20-dependency-refresh.md"
PART = "Part 2: supply chain and compliance"


def part_two() -> str:
    text = base.read(LAB)
    start = text.index(f"## {PART}")
    return text[start : text.index("\n---\n", start)]


def subsection(name: str) -> str:
    m = re.search(rf"^### {re.escape(name)}\n(.*?)(?=^### |\Z)", part_two(), re.M | re.S)
    assert m, name
    return m.group(1)


def test_the_time_lines_cover_both_parts():
    times = " ".join(base.section(base.read(LAB), "Time and requirements").split())
    assert re.search(r"About \d+ hours hands-on: \d+ for part 1 .* \d+ for part 2", times)
    assert re.search(r"about an hour for part 1 .* about 30 minutes for part 2", times)
    assert "`uv audit`" in times


def test_the_part_has_the_lab_shape():
    found = re.findall(r"^### (.+)$", part_two(), re.M)
    assert found == [
        "Goal",
        "Background",
        "Where to work",
        "Hints",
        "Measurement",
        "Stretch goal",
        "Checkpoint questions",
    ]
    goals = re.findall(r"^(\d)\. ", subsection("Goal"), re.M)
    assert goals == ["1", "2", "3", "4", "5", "6"]
    questions = re.findall(r"^(\d)\. ", subsection("Checkpoint questions"), re.M)
    assert questions == ["1", "2", "3"]


def test_the_part_names_the_hooks_it_builds_on():
    text = " ".join(part_two().split())
    for needle in (
        "`OllamaClient.tags()`",
        "`OllamaClient.show()`",
        "`experiment_record()`",
        "`uv audit --frozen`",
        "`git switch -c lab-20-supply master`",
    ):
        assert needle in text, needle


def test_the_measurement_names_its_runs_after_the_lab():
    names = re.findall(r"-x (\S+)", subsection("Measurement"))
    assert names and all(n.startswith("lab20-") for n in names), names


def test_the_lab_leaves_the_supply_chain_work_to_the_learner():
    source = "\n".join(p.read_text(encoding="utf-8") for p in sorted((ROOT / "src").rglob("*.py")))
    for word in ("pth", "pickle", "safetensors", "weights_format", "model_card"):
        assert not re.search(rf"^\s*(?:def|class)\s+\w*{word}\w*", source, re.M | re.I), word
    record = (ROOT / "src" / "slop_academy" / "evals" / "experiments.py").read_text()
    # The record names models by tag; making it name the weights is the lab's decision.
    assert not re.search(r"\b(?:tags|show)\(\)|model_digest|weights", record)
    docs = {p.name for p in (ROOT / "docs").glob("*.md")}
    assert not {n for n in docs if re.search(r"governance|model-card|sbom|artifacts", n)}
