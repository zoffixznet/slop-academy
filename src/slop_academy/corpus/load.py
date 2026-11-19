"""Load documentation files and normalise the markup of each docs toolchain to plain markdown."""

from __future__ import annotations

import hashlib
import re
import subprocess
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path

import yaml

from ..access import group_list
from ..logs import get_logger, log_event
from .fetch import source_dir
from .manifest import Manifest, Source, local_source_dir

log = get_logger("corpus")

NON_PYTHON_TABS = {"typescript", "javascript", "js", "ts", "go", "golang", "java", "kotlin", "node"}

# Extractors turn a file that is not plain text (a PDF, an HTML page, a scanned image) into
# markdown the chunker can split: headings become `#` lines, tables become markdown tables.
# Keyed by lower-case file suffix (".pdf", ".html"). An extractor returns the document's
# markdown, or an empty string to skip the file. An extractor that raises skips that file
# with a `corpus.skip` log event; the rest of the source still loads. None ship: every file without one is read as
# text, except the binary types below, which are skipped with a `corpus.skip` log event.
Extractor = Callable[[Path], str]
EXTRACTORS: dict[str, Extractor] = {}
BINARY_SUFFIXES = frozenset(
    {".pdf", ".png", ".jpg", ".jpeg", ".gif", ".webp", ".tif", ".tiff", ".docx", ".xlsx", ".zip"}
)


@dataclass
class Document:
    source: str
    path: str
    title: str
    url: str | None
    text: str
    # Set when an extractor turned a non-markdown file into markdown, so the chunker splits it
    # by heading like a .md page instead of by size.
    extracted: bool = False
    # Who may read it (front matter `allowed_groups`, see access.py); empty means anyone.
    allowed_groups: tuple[str, ...] = ()

    @property
    def hash(self) -> str:
        """Content hash ingest compares. The groups are part of it, so a permission change
        with no change to the text still re-ingests the document."""
        key = (
            self.text
            if not self.allowed_groups
            else self.text + "\x00" + ",".join(sorted(self.allowed_groups))
        )
        return hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]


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


def _glob_re(pattern: str) -> re.Pattern[str]:
    """A path glob as a regex: `*` and `?` stay inside one path segment, `**/` spans zero or
    more directories, `**` anything. Matches the whole relative path."""
    out = []
    i = 0
    while i < len(pattern):
        if pattern.startswith("**/", i):
            out.append("(?:.*/)?")
            i += 3
        elif pattern.startswith("**", i):
            out.append(".*")
            i += 2
        elif pattern[i] == "*":
            out.append("[^/]*")
            i += 1
        elif pattern[i] == "?":
            out.append("[^/]")
            i += 1
        else:
            out.append(re.escape(pattern[i]))
            i += 1
    return re.compile("".join(out) + r"\Z")


def _matches(rel: str, patterns: list[str]) -> bool:
    return any(_glob_re(p).match(rel) for p in patterns)


def git_listed_files(root: Path) -> list[str] | None:
    """Files git knows about or would add (tracked plus untracked, minus everything ignored),
    relative to `root`; None when `root` is not a git checkout or git is unavailable. Used so
    a checkout ingested as a corpus never picks up data/, .venv/, caches or local config."""
    if not (root / ".git").exists():
        return None
    try:
        proc = subprocess.run(
            ["git", "ls-files", "-co", "--exclude-standard", "-z"],
            cwd=root,
            capture_output=True,
            timeout=60,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    return [p.decode("utf-8", errors="replace") for p in proc.stdout.split(b"\0") if p]


def iter_source_files(root: Path, source: Source) -> Iterator[tuple[Path, str]]:
    seen: set[str] = set()
    listed = git_listed_files(root)
    if listed is not None:
        for rel in sorted(listed):
            if rel in seen or not _matches(rel, source.include) or _matches(rel, source.exclude):
                continue
            path = root / rel
            if path.is_file():
                seen.add(rel)
                yield path, rel
        return
    for pattern in source.include:
        for path in sorted(root.glob(pattern)):
            if not path.is_file():
                continue
            rel = path.relative_to(root).as_posix()
            if rel in seen or _matches(rel, source.exclude):
                continue
            seen.add(rel)
            yield path, rel


def file_format(source: Source, rel: str) -> str:
    """The format to normalise a file with: the source's, or by extension for `auto`."""
    if source.format != "auto":
        return source.format
    return "markdown" if rel.lower().endswith((".md", ".mdx", ".markdown")) else "text"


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
        doc = _read_document(source, path, rel)
        if doc is not None:
            docs.append(doc)
    log_event(log, "corpus.load", source=source.name, status="ok", documents=len(docs))
    return docs


def _read_document(source: Source, path: Path, rel: str) -> Document | None:
    suffix = path.suffix.lower()
    extractor = EXTRACTORS.get(suffix)
    if extractor is not None:
        try:
            markdown = extractor(path)
        except Exception as exc:  # one bad file must not abort the ingest
            log_event(
                log,
                "corpus.skip",
                source=source.name,
                path=rel,
                reason=f"extractor failed: {type(exc).__name__}: {exc}"[:300],
            )
            return None
        meta, body = normalise(markdown, "markdown")
        if len(body.strip()) < 40:
            return None
        title = _title(meta, body, path)
        groups = _allowed_groups(meta, source, rel)
        if groups is None:
            return None
        return Document(
            source=source.name,
            path=rel,
            title=title,
            url=source.url_for(rel),
            text=body,
            extracted=True,
            allowed_groups=groups,
        )
    if suffix in BINARY_SUFFIXES:
        log_event(log, "corpus.skip", source=source.name, path=rel, reason="no extractor")
        return None
    raw = path.read_text(encoding="utf-8", errors="replace")
    fmt = file_format(source, rel)
    if fmt == "text":
        meta, body, title = {}, raw, rel  # source files keep their lines as written
    else:
        meta, body = normalise(raw, fmt)
        title = _title(meta, body, path)
    if len(body.strip()) < 40:
        return None
    groups = _allowed_groups(meta, source, rel)
    if groups is None:
        return None
    return Document(
        source=source.name,
        path=rel,
        title=title,
        url=source.url_for(rel),
        text=body,
        allowed_groups=groups,
    )


def _allowed_groups(meta: dict, source: Source, rel: str) -> tuple[str, ...] | None:
    """The document's `allowed_groups`, () when the front matter has none, or None (skip the
    file, logged) when the value is malformed: a document whose access cannot be read is left
    out rather than indexed as public."""
    if "allowed_groups" not in meta:
        return ()
    try:
        return tuple(group_list(meta["allowed_groups"]))
    except ValueError as exc:
        log_event(log, "corpus.skip", source=source.name, path=rel, reason=str(exc)[:300])
        return None


def load_document(
    manifest: Manifest, source_name: str, path: str, corpus_dir: Path
) -> Document | None:
    """One whole document, normalised exactly as ingest saw it, or None when the source or
    file is missing or excluded. `chunk_document(doc, chunk_size, chunk_overlap)` with the
    settings the store was built with gives back the stored chunks (same ids) in reading
    order."""
    source = next((s for s in manifest.sources if s.name == source_name), None)
    if source is None:
        return None
    root = source_root(manifest, source, corpus_dir)
    if root is None or not _matches(path, source.include) or _matches(path, source.exclude):
        return None
    file = root / path
    if not file.is_file():
        return None
    return _read_document(source, file, path)
