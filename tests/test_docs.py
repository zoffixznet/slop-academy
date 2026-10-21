"""The README and docs cite real files, and the README's table of contents resolves."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = [ROOT / "README.md", *sorted((ROOT / "docs").rglob("*.md"))]
PATH_RE = re.compile(r"`((?:src|tests|evals|docs|ollama|scripts)/[\w./-]+)`")


def github_anchor(heading: str) -> str:
    return re.sub(r"[^\w\s-]", "", heading.strip().lower()).replace(" ", "-")


def test_cited_paths_exist():
    missing = []
    for doc in DOCS:
        if doc.is_relative_to(ROOT / "docs" / "labs" / "solutions"):
            continue  # solution notes name the files a lab adds, which do not exist here
        for path in PATH_RE.findall(doc.read_text(encoding="utf-8")):
            path = path.rstrip(".,:")
            if "*" in path or "<" in path:
                continue
            if not (ROOT / path).exists():
                missing.append(f"{doc.relative_to(ROOT)}: {path}")
    assert not missing, "\n".join(missing)


def test_readme_toc_links_resolve():
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    anchors = {github_anchor(h) for h in re.findall(r"^#{2,4} (.+)$", text, re.MULTILINE)}
    links = re.findall(r"\]\(#([^)]+)\)", text)
    assert links and all(link in anchors for link in links)


def test_relative_doc_links_resolve():
    broken = []
    for doc in DOCS:
        for target in re.findall(r"\]\((?!https?:|#)([^)#]+)", doc.read_text(encoding="utf-8")):
            if not (doc.parent / target).exists():
                broken.append(f"{doc.relative_to(ROOT)} -> {target}")
    assert not broken, "\n".join(broken)
