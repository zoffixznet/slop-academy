"""The README and docs cite real files, and the README's table of contents resolves."""

import re
import sysconfig
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SITE = Path(sysconfig.get_paths()["purelib"])
READING_GUIDES = ROOT / "docs" / "field-guide" / "reading-the-source"
DOCS = [ROOT / "README.md", *sorted((ROOT / "docs").rglob("*.md"))]
PATH_RE = re.compile(r"`((?:src|tests|evals|docs|ollama|scripts)/[\w./-]+)`")


def github_anchor(heading: str) -> str:
    return re.sub(r"[^\w\s-]", "", heading.strip().lower()).replace(" ", "-")


def test_cited_paths_exist():
    missing = []
    for doc in DOCS:
        if doc.is_relative_to(ROOT / "docs" / "labs" / "solutions"):
            continue  # notes name files their lab adds; test_solution_notes.py checks them
        for path in PATH_RE.findall(doc.read_text(encoding="utf-8")):
            path = path.rstrip(".,:")
            if "*" in path or "<" in path:
                continue
            if (ROOT / path).exists():
                continue
            # The source reading guides cite installed packages, and the ollama package's
            # files look like this repository's ollama/ directory.
            if doc.is_relative_to(READING_GUIDES) and (SITE / path).is_file():
                continue
            missing.append(f"{doc.relative_to(ROOT)}: {path}")
    assert not missing, "\n".join(missing)


def test_readme_toc_links_resolve():
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    anchors = {github_anchor(h) for h in re.findall(r"^#{2,4} (.+)$", text, re.MULTILINE)}
    links = re.findall(r"\]\(#([^)]+)\)", text)
    assert links and all(link in anchors for link in links)


# A fenced code block (a diff, a template, a page skeleton) is shown, not rendered as links.
FENCED_RE = re.compile(r"^(`{3,})[^\n]*\n.*?^\1[ \t]*$", re.M | re.S)


def test_relative_doc_links_resolve():
    broken = []
    for doc in DOCS:
        text = FENCED_RE.sub("", doc.read_text(encoding="utf-8"))
        for target in re.findall(r"\]\((?!https?:|#)([^)#]+)", text):
            if not (doc.parent / target).exists():
                broken.append(f"{doc.relative_to(ROOT)} -> {target}")
    assert not broken, "\n".join(broken)
