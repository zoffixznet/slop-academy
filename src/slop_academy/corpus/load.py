"""Load documentation files and normalise the markup of each docs toolchain to plain markdown."""

from __future__ import annotations

import fnmatch
import hashlib
import re
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import yaml

from ..logs import get_logger, log_event
from .fetch import source_dir
from .manifest import Manifest, Source, local_source_dir

log = get_logger("corpus")

NON_PYTHON_TABS = {"typescript", "javascript", "js", "ts", "go", "golang", "java", "kotlin", "node"}


@dataclass
class Document:
    source: str
    path: str
    title: str
    url: str | None
    text: str

    @property
    def hash(self) -> str:
        return hashlib.sha256(self.text.encode("utf-8")).hexdigest()[:16]


_FRONTMATTER = re.compile(r"\A---\s*\n(.*?)\n---\s*\n", re.DOTALL)


def split_frontmatter(text: str) -> tuple[dict, str]:
    m = _FRONTMATTER.match(text)
    if not m:
        return {}, text
    try:
        meta = yaml.safe_load(m.group(1)) or {}
    except yaml.YAMLError:
        meta = {}
    return (meta if isinstance(meta, dict) else {}), text[m.end() :]


_JSX_LINE = re.compile(r"^\s*</?[A-Za-z][\w.]*(\s[^<>]*)?/?>\s*$")
_IMPORT_LINE = re.compile(r"^(import|export)\s.+$")


def clean_mintlify(body: str) -> str:
    """Mintlify MDX: keep `:::python` blocks, drop `:::js` blocks, strip JSX wrapper lines."""
    out: list[str] = []
    skipping = False
    in_code = False
    for line in body.splitlines():
        stripped = line.strip()
        if stripped.startswith("```"):
            in_code = not in_code
        if not in_code:
            if stripped == ":::js":
                skipping = True
                continue
            if stripped == ":::python":
                continue
            if stripped == ":::":
                skipping = False
                continue
        if skipping:
            continue
        if not in_code and (_JSX_LINE.match(line) or _IMPORT_LINE.match(line)):
            continue
        out.append(line)
    return "\n".join(out)


_TAB = re.compile(r'^(\s*)=== "([^"]+)"\s*$')
_ADMONITION = re.compile(r'^(\s*)(?:!!!|\?\?\?\+?)\s*(\w+)(?:\s+"([^"]*)")?\s*$')


def clean_mkdocs(body: str) -> str:
    """MkDocs Material: keep Python tabs (dedented), drop other language tabs, unwrap admonitions."""
    lines = body.splitlines()
    out: list[str] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        tab = _TAB.match(line)
        adm = _ADMONITION.match(line)
        if tab or adm:
            indent = len((tab or adm).group(1))  # type: ignore[union-attr]
            block: list[str] = []
            j = i + 1
            while j < len(lines):
                nxt = lines[j]
                if nxt.strip() == "" or len(nxt) - len(nxt.lstrip()) >= indent + 4:
                    block.append(nxt[indent + 4 :] if nxt.strip() else "")
                    j += 1
                else:
                    break
            if tab:
                if tab.group(2).strip().lower() not in NON_PYTHON_TABS:
                    out.extend(clean_mkdocs("\n".join(block)).splitlines())
            else:
                assert adm is not None
                label = adm.group(3) or adm.group(2).capitalize()
                out.append(f"{label}:")
                out.extend(clean_mkdocs("\n".join(block)).splitlines())
            i = j
            continue
        if "--8<--" in line or _JSX_LINE.match(line):
            i += 1
            continue
        out.append(line)
        i += 1
    return "\n".join(out)


def normalise(text: str, fmt: str) -> tuple[dict, str]:
    meta, body = split_frontmatter(text)
    if fmt == "mintlify":
        body = clean_mintlify(body)
    elif fmt == "mkdocs":
        body = clean_mkdocs(body)
    body = re.sub(r"\n{3,}", "\n\n", body).strip() + "\n"
    return meta, body


def _title(meta: dict, body: str, path: Path) -> str:
    if isinstance(meta.get("title"), str):
        return meta["title"]
    m = re.search(r"^#\s+(.+)$", body, re.MULTILINE)
    return m.group(1).strip() if m else path.stem.replace("-", " ").title()


def _matches(rel: str, patterns: list[str]) -> bool:
    return any(fnmatch.fnmatch(rel, p) for p in patterns)


def iter_source_files(root: Path, source: Source) -> Iterator[tuple[Path, str]]:
    seen: set[str] = set()
    for pattern in source.include:
        for path in sorted(root.glob(pattern)):
            if not path.is_file():
                continue
            rel = path.relative_to(root).as_posix()
            if rel in seen or _matches(rel, source.exclude):
                continue
            seen.add(rel)
            yield path, rel


def source_root(manifest: Manifest, source: Source, corpus_dir: Path) -> Path | None:
    if source.kind == "local":
        return local_source_dir(manifest, source)
    root = source_dir(corpus_dir, source)
    return root if root.is_dir() else None


def load_source(manifest: Manifest, source: Source, corpus_dir: Path) -> list[Document]:
    root = source_root(manifest, source, corpus_dir)
    if root is None:
        log_event(log, "corpus.load", source=source.name, status="missing")
        return []
    docs = []
    for path, rel in iter_source_files(root, source):
        raw = path.read_text(encoding="utf-8", errors="replace")
        meta, body = normalise(raw, source.format)
        if len(body.strip()) < 40:
            continue
        docs.append(
            Document(
                source=source.name,
                path=rel,
                title=_title(meta, body, path),
                url=source.url_for(rel),
                text=body,
            )
        )
    log_event(log, "corpus.load", source=source.name, status="ok", documents=len(docs))
    return docs
