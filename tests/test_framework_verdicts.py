"""The framework verdicts stand on evidence that still says what the page claims.

Every claim on the page carries a footnote, and every footnote names its evidence in one of
four forms:

- `` `path`: "quote", "quote" ``: each quote appears verbatim in the file (whitespace
  normalised, markdown left as is);
- `` baseline `engine/dataset/n`: `metric` 0.90, `metric` 1 ``: the metric in
  `evals/baseline.json` has that value at two decimals (integers as written);
- `` commit `abc1234` ("subject") ``: the commit exists and has that subject;
- `` `src/...py:Symbol` ``: the symbol is defined in that file.

On top of that, every paragraph, list item and table row in the verdict sections cites at
least one footnote, and every decimal number in one must appear in the evidence it cites, so
a number cannot drift away from its source. When a re-run or a refactor changes the facts,
this fails and the page has to be re-argued.
"""

from __future__ import annotations

import json
import re
import subprocess
from functools import cache
from pathlib import Path

import pytest

from test_walkthroughs import symbol_exists

ROOT = Path(__file__).resolve().parents[1]
PAGE = ROOT / "docs" / "field-guide" / "framework-verdicts.md"
BASELINE = ROOT / "evals" / "baseline.json"
FRAMEWORKS = ["LangChain and `create_agent`", "LangGraph", "PydanticAI", "Google ADK 2.x"]
SUBSECTIONS = [
    "Where it shone",
    "Where it fought the engine",
    "What it cost",
    "How it failed under a small model",
    "When to pick it",
    "Three things to know before production",
]

REF_RE = re.compile(r"\[\^([\w-]+)\]")
DEF_RE = re.compile(r"^\[\^([\w-]+)\]: (.*)$")
QUOTE_ITEM_RE = re.compile(
    r"`((?:src|tests|evals|docs|scripts|ollama)/[^`\s]+|README\.md)`: "
    r"((?:\"[^\"]+\"(?:, )?)+)"
)
QUOTE_RE = re.compile(r"\"([^\"]+)\"")
BASELINE_ITEM_RE = re.compile(r"baseline `([\w-]+/[\w-]+/\d+)`: ((?:`[\w@]+` -?[\d.]+(?:, )?)+)")
METRIC_RE = re.compile(r"`([\w@]+)` (-?[\d.]+)")
COMMIT_RE = re.compile(r"commit `([0-9a-f]{7,40})` \(\"([^\"]+)\"\)")
SYMBOL_RE = re.compile(r"`((?:src|tests|scripts)/[\w./-]+\.py):([A-Za-z_][\w.]*)`")
DECIMAL_RE = re.compile(r"(?<![\d.])\d+\.\d+(?![\d.])")


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


@cache
def page() -> str:
    return PAGE.read_text(encoding="utf-8")


@cache
def definitions() -> dict[str, str]:
    """Footnote id to its definition text (continuation lines folded in)."""
    defs: dict[str, str] = {}
    current = None
    for line in page().splitlines():
        if m := DEF_RE.match(line):
            current = m.group(1)
            assert current not in defs, f"footnote {current} defined twice"
            defs[current] = m.group(2)
        elif current and line.startswith("    "):
            defs[current] += " " + line.strip()
        else:
            current = None
    return defs


def body() -> str:
    """The page without its footnote definitions."""
    return "\n".join(line for line in page().splitlines() if not DEF_RE.match(line))


def sections() -> dict[str, str]:
    parts = re.split(r"^## (.+)$", body(), flags=re.MULTILINE)
    return {title.strip(): text for title, text in zip(parts[1::2], parts[2::2], strict=True)}


def subsections(text: str) -> dict[str, str]:
    parts = re.split(r"^### (.+)$", text, flags=re.MULTILINE)
    return {title.strip(): sub for title, sub in zip(parts[1::2], parts[2::2], strict=True)}


def blocks(text: str) -> list[str]:
    """Paragraphs, list items and table rows: the units a claim lives in."""
    out: list[str] = []
    current: list[str] = []

    def flush() -> None:
        if current:
            out.append(" ".join(current))
            current.clear()

    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            flush()
        elif stripped.startswith("|"):
            flush()
            if not re.fullmatch(r"\|[-| ]+\|", stripped):
                out.append(stripped)
        elif re.match(r"(?:[-*]|\d+\.) ", stripped):
            flush()
            current.append(stripped)
        else:
            current.append(stripped)
    flush()
    return out


def claim_blocks() -> list[str]:
    """Every block in the at-a-glance table, the four framework sections and the summary."""
    s = sections()
    found = [b for b in blocks(s["At a glance"]) if not b.startswith("| Framework |")]
    for fw in FRAMEWORKS:
        for sub in subsections(s[fw]).values():
            found += blocks(sub)
    found += blocks(s["Across all four"])
    return found


@cache
def baseline() -> dict:
    return json.loads(BASELINE.read_text(encoding="utf-8"))


@cache
def file_text(rel: str) -> str:
    return norm((ROOT / rel).read_text(encoding="utf-8"))


def evidence_text(footnote: str) -> str:
    """What a footnote's evidence says: its quotes, metric values and commit subjects."""
    text = definitions()[footnote]
    parts = [q for item in QUOTE_ITEM_RE.finditer(text) for q in QUOTE_RE.findall(item.group(2))]
    for _key, pairs in BASELINE_ITEM_RE.findall(text):
        parts += [value for _, value in METRIC_RE.findall(pairs)]
    parts += [subject for _, subject in COMMIT_RE.findall(text)]
    return " ".join(parts)


def git_history_available() -> bool:
    try:
        shallow = subprocess.run(
            ["git", "-C", str(ROOT), "rev-parse", "--is-shallow-repository"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return False
    return shallow == "false"


def test_every_framework_has_every_verdict_section():
    s = sections()
    for fw in FRAMEWORKS:
        assert fw in s, f"no section for {fw}"
        assert list(subsections(s[fw])) == SUBSECTIONS, fw


@pytest.mark.parametrize("framework", FRAMEWORKS)
def test_exactly_three_things_before_production(framework: str):
    text = subsections(sections()[framework])["Three things to know before production"]
    items = re.findall(r"^\d+\. ", text, flags=re.MULTILINE)
    assert len(items) == 3, f"{framework}: {len(items)} items"


def test_the_glance_table_has_a_row_per_framework():
    rows = [b for b in blocks(sections()["At a glance"]) if b.startswith("|")]
    names = [row.strip("|").split("|")[0].strip() for row in rows[1:]]
    assert names == FRAMEWORKS


def test_every_claim_cites_evidence():
    bare = [b[:90] for b in claim_blocks() if not REF_RE.search(b)]
    assert not bare, "claims without a footnote:\n" + "\n".join(bare)


def test_footnotes_are_defined_and_used():
    refs = set(REF_RE.findall(body()))
    defs = set(definitions())
    assert refs - defs == set(), f"cited but not defined: {sorted(refs - defs)}"
    assert defs - refs == set(), f"defined but never cited: {sorted(defs - refs)}"


def test_every_footnote_names_checkable_evidence():
    empty = [
        name
        for name, text in definitions().items()
        if not (
            QUOTE_ITEM_RE.search(text)
            or BASELINE_ITEM_RE.search(text)
            or COMMIT_RE.search(text)
            or SYMBOL_RE.search(text)
        )
    ]
    assert not empty, f"footnotes with no evidence the test can check: {empty}"


def test_quotes_are_verbatim_in_their_files():
    missing = []
    for name, text in definitions().items():
        for item in QUOTE_ITEM_RE.finditer(text):
            rel = item.group(1)
            if not (ROOT / rel).is_file():
                missing.append(f"[^{name}] {rel}: no such file")
                continue
            for quote in QUOTE_RE.findall(item.group(2)):
                if norm(quote) not in file_text(rel):
                    missing.append(f"[^{name}] {rel}: {quote[:80]}")
    assert not missing, "quotes no longer in their source:\n" + "\n".join(missing)


def test_baseline_metrics_match():
    wrong = []
    for name, text in definitions().items():
        for key, pairs in BASELINE_ITEM_RE.findall(text):
            if key not in baseline():
                wrong.append(f"[^{name}] no baseline {key}")
                continue
            metrics = baseline()[key]["metrics"]
            for metric, stated in METRIC_RE.findall(pairs):
                actual = metrics.get(metric)
                if actual is None:
                    wrong.append(f"[^{name}] {key} has no {metric}")
                    continue
                shown = str(actual) if "." not in stated else f"{actual:.2f}"
                if shown != stated:
                    wrong.append(f"[^{name}] {key} {metric}: page {stated}, baseline {shown}")
    assert not wrong, "\n".join(wrong)


def test_symbols_exist():
    missing = [
        f"[^{name}] {rel}:{symbol}"
        for name, text in definitions().items()
        for rel, symbol in SYMBOL_RE.findall(text)
        if not ((ROOT / rel).is_file() and symbol_exists(ROOT / rel, symbol))
    ]
    assert not missing, missing


@pytest.mark.slow  # one git subprocess per cited commit
@pytest.mark.skipif(not git_history_available(), reason="needs the full git history")
def test_commits_exist_with_their_subjects():
    wrong = []
    for name, text in definitions().items():
        for sha, subject in COMMIT_RE.findall(text):
            got = subprocess.run(
                ["git", "-C", str(ROOT), "log", "-1", "--format=%s", sha, "--"],
                capture_output=True,
                text=True,
            )
            if got.returncode != 0:
                wrong.append(f"[^{name}] {sha}: no such commit")
            elif got.stdout.strip() != subject:
                wrong.append(f"[^{name}] {sha}: subject is {got.stdout.strip()!r}")
    assert not wrong, "\n".join(wrong)


def test_numbers_come_from_the_evidence_they_cite():
    unbacked = []
    for block in claim_blocks():
        backing = " ".join(
            evidence_text(ref) for ref in REF_RE.findall(block) if ref in definitions()
        )
        text = REF_RE.sub("", block)
        unbacked += [f"{n}: {text[:70]}" for n in DECIMAL_RE.findall(text) if n not in backing]
    assert not unbacked, "numbers not found in the cited evidence:\n" + "\n".join(unbacked)


def test_draws_on_every_kind_of_artifact():
    text = " ".join(definitions().values())
    for source in (
        "docs/field-guide/framework-comparison.md",
        "docs/field-guide/walkthroughs/",
        "docs/field-guide/failure-modes.md",
        "docs/labs/solutions/",
        "README.md",
    ):
        assert source in text, f"no evidence from {source}"
    assert BASELINE_ITEM_RE.search(text), "no baseline metrics"
    assert COMMIT_RE.search(text), "no commits"
