"""Checks to run before showing the repository to anyone, beyond lint and the unit suite.

The docs (every Markdown file at the root, under docs/ and under evals/) must:

- read as written for any reader on any computer: no phrases about the computer the text was
  written on, no home-directory or /tmp paths, no graphics-card model names;
- contain no em-dashes;
- have every relative link resolve, and every `#anchor` name a heading of the page it points
  at (GitHub's heading ids, duplicates numbered `-1`, `-2`, ...).

With `--commits`, every commit message is also checked for em-dashes.

    uv run python scripts/release_check.py
    uv run python scripts/release_check.py --commits

Exits 0 when everything is clean, 1 with one `path:line: problem` line per finding otherwise.
`make docs-check` and `make release-check` run it, and tests/test_release_check.py runs the
docs half as part of the unit suite.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EM_DASH = "\u2014"

# Phrases that only make sense to whoever wrote the text, on the computer they wrote it on.
WORDING = [
    (re.compile(r"\bthis (?:machine|box|computer|laptop|workstation)\b", re.I), "local wording"),
    (re.compile(r"\bmy (?:machine|box|laptop|workstation|gpu)\b", re.I), "local wording"),
    (re.compile(r"\buntested here\b", re.I), "local wording"),
    (
        re.compile(r"\bverified (?:during|at|while) (?:the )?(?:build|development|dev)\b", re.I),
        "local wording",
    ),
    (re.compile(r"\bverified at build time\b", re.I), "local wording"),
    (re.compile(r"(?<![\w.~])/(?:home|Users|root)/[\w.-]+"), "absolute home path"),
    (re.compile(r"(?<![\w.~])/tmp/"), "fixed /tmp path"),
    (re.compile(r"\b(?:RTX|GTX)\s?\d{3,4}\b|\bGeForce\b|\bRadeon RX\b", re.I), "GPU model name"),
]

FENCE_RE = re.compile(r"^(```|~~~).*?^\1", re.M | re.S)
LINK_RE = re.compile(r"\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
HEADING_RE = re.compile(r"^#{1,6}[ \t]+(.+?)[ \t]*#*[ \t]*$", re.M)


@dataclass(frozen=True)
class Finding:
    where: str
    line: int
    problem: str

    def __str__(self) -> str:
        return f"{self.where}:{self.line}: {self.problem}"


def doc_files(root: Path = ROOT) -> list[Path]:
    """Markdown at the root, under docs/ and under evals/, in a stable order."""
    files = sorted(root.glob("*.md"))
    for sub in ("docs", "evals"):
        files += sorted((root / sub).rglob("*.md"))
    return files


def _blank_fences(text: str) -> str:
    """Fenced code blocks replaced by as many empty lines, so line numbers stay right."""
    return FENCE_RE.sub(lambda m: "\n" * m.group(0).count("\n"), text)


def _line_of(text: str, offset: int) -> int:
    return text.count("\n", 0, offset) + 1


def wording_findings(text: str, where: str) -> list[Finding]:
    """Development-environment wording and em-dashes, code blocks included."""
    found = []
    for pattern, label in WORDING:
        for m in pattern.finditer(text):
            found.append(Finding(where, _line_of(text, m.start()), f"{label}: {m.group(0)!r}"))
    for m in re.finditer(EM_DASH, text):
        found.append(Finding(where, _line_of(text, m.start()), "em-dash"))
    return sorted(found, key=lambda f: f.line)


def github_slug(heading: str) -> str:
    """The id GitHub gives a heading: lower case, punctuation dropped, spaces to hyphens."""
    heading = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", heading)  # a link keeps only its text
    return re.sub(r"[^\w\s-]", "", heading.strip().lower()).replace(" ", "-")


def anchors(text: str) -> set[str]:
    """Every heading id on a page, with GitHub's `-1`, `-2` suffixes for repeats."""
    seen: dict[str, int] = {}
    ids = set()
    for heading in HEADING_RE.findall(_blank_fences(text)):
        slug = github_slug(heading)
        count = seen.get(slug, 0)
        seen[slug] = count + 1
        ids.add(slug if count == 0 else f"{slug}-{count}")
    return ids


def link_findings(doc: Path, root: Path = ROOT) -> list[Finding]:
    """Relative links that point at nothing, and anchors that name no heading."""
    text = _blank_fences(doc.read_text(encoding="utf-8"))
    where = doc.relative_to(root).as_posix()
    found = []
    for m in LINK_RE.finditer(text):
        target = m.group(1)
        if re.match(r"^[a-z][a-z0-9+.-]*:", target, re.I):
            continue  # https:, mailto: and the like
        path, _, anchor = target.partition("#")
        dest = (doc.parent / path).resolve() if path else doc
        line = _line_of(text, m.start())
        if not dest.exists():
            found.append(Finding(where, line, f"broken link: {target}"))
        elif (
            anchor
            and dest.suffix == ".md"
            and dest.is_file()
            and anchor not in anchors(dest.read_text(encoding="utf-8"))
        ):
            found.append(Finding(where, line, f"no heading for anchor: {target}"))
    return found


def docs_findings(root: Path = ROOT) -> list[Finding]:
    found = []
    for doc in doc_files(root):
        where = doc.relative_to(root).as_posix()
        found += wording_findings(doc.read_text(encoding="utf-8"), where)
        found += link_findings(doc, root)
    return found


def commit_findings(root: Path = ROOT) -> list[Finding]:
    """Em-dashes in any commit message reachable from HEAD."""
    log = subprocess.run(
        ["git", "-C", str(root), "log", "--format=%h%x00%B%x1e"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return log_findings(log)


def log_findings(log: str) -> list[Finding]:
    """Em-dashes in `git log --format=%h%x00%B%x1e` output, one finding per line that has one."""
    found = []
    for record in log.split("\x1e"):
        commit, _, message = record.strip("\n").partition("\x00")
        for number, line in enumerate(message.splitlines(), start=1):
            if EM_DASH in line:
                found.append(Finding(f"commit {commit}", number, "em-dash in the message"))
    return found


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--commits", action="store_true", help="also check commit messages")
    args = parser.parse_args(argv)

    findings = docs_findings()
    checked = f"{len(doc_files())} docs"
    if args.commits:
        if (ROOT / ".git").exists():
            findings += commit_findings()
            checked += " and the commit messages"
        else:
            print("not a git checkout: commit messages not checked", file=sys.stderr)
    for finding in findings:
        print(finding)
    if findings:
        print(f"{len(findings)} problem(s) in {checked}", file=sys.stderr)
        return 1
    print(f"release check: {checked} clean")
    return 0


if __name__ == "__main__":
    sys.exit(main())
