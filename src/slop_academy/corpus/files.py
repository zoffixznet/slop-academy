"""The corpus as files: the documents ingest reads, opened by path instead of through the index.

Agentic search gives an agent file tools (find files by pattern, search their lines, read a
range of lines) in place of, or next to, `search_docs` over the vector store. `CorpusFiles` is
the boundary such tools stand behind. It accepts exactly the files ingest would read (the
manifest's sources, their include and exclude globs, and in a git checkout only the files git
lists, so data/, .venv/ and local config never appear) and refuses everything else: absolute
paths, `..`, unknown sources, excluded files, and links that lead out of a source's root. It
reads files as they are on disk now, so an edit shows up at once while the index keeps the
text it was built from.

Files are addressed as `<source>/<path>`, with `path` relative to the source root the way
chunks and the eval sets' expected sources name it (`repo/src/slop_academy/llm.py`,
`langchain/src/oss/langchain/agents.mdx`). The text is the raw file, not the normalised text
ingest embeds, so line numbers are the ones an editor shows. `excerpt()` turns a line range
into a `Chunk` with that range, which the citation check and `format_context` already handle.

The tools themselves (their names, arguments, output caps and descriptions) are not here.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from ..errors import CorpusError
from ..schemas import Chunk
from .chunk import chunk_id, source_lines
from .load import BINARY_SUFFIXES, iter_source_files, source_root
from .manifest import Manifest, load_manifest


@dataclass(frozen=True)
class CorpusFile:
    source: str
    path: str  # relative to the source root, as chunks name it
    file: Path  # where it is on disk

    @property
    def address(self) -> str:
        return f"{self.source}/{self.path}"


class CorpusFiles:
    """Read-only access to the corpus files of the named sources (all of them by default).
    The listing is taken when the object is built; `refresh()` takes it again, which a file
    added or deleted since needs. Reads always see the file's current content."""

    def __init__(
        self, manifest: Manifest, corpus_dir: Path, sources: Iterable[str] | None = None
    ) -> None:
        names = list(sources) if sources is not None else [s.name for s in manifest.sources]
        known = {s.name: s for s in manifest.sources}
        unknown = [n for n in names if n not in known]
        if unknown:
            raise CorpusError(f"no corpus source named {unknown[0]!r}")
        self.manifest = manifest
        self.corpus_dir = corpus_dir
        self._sources = [known[n] for n in names]
        self._roots: dict[str, Path] = {}
        self._files: dict[str, CorpusFile] = {}
        self.refresh()

    @classmethod
    def from_settings(cls, settings, sources: Iterable[str] | None = None) -> CorpusFiles:
        """The corpus `slop ingest` reads: the manifest in use and the settings' corpus dir."""
        return cls(load_manifest(), settings.corpus_dir, sources)

    def refresh(self) -> None:
        roots: dict[str, Path] = {}
        files: dict[str, CorpusFile] = {}
        for source in self._sources:
            root = source_root(self.manifest, source, self.corpus_dir)
            if root is None:  # not fetched yet: no files, like ingest
                continue
            roots[source.name] = root.resolve()
            for path, rel in iter_source_files(root, source):
                if path.suffix.lower() in BINARY_SUFFIXES:
                    continue  # PDFs and images reach the index through an extractor only
                entry = CorpusFile(source.name, rel, path)
                files[entry.address] = entry
        self._roots, self._files = roots, files

    @property
    def sources(self) -> list[str]:
        """The sources that have files, in manifest order."""
        return [s.name for s in self._sources if s.name in self._roots]

    def addresses(self) -> list[str]:
        """Every readable file as `<source>/<path>`, sorted."""
        return sorted(self._files)

    def resolve(self, address: str) -> CorpusFile:
        """The file at `address`, or a `CorpusError` saying why it is not one. The message is
        written to be shown to a model as a tool's reply."""
        text = str(address).strip()
        if not text or "\x00" in text:
            raise CorpusError("empty file address; give one as <source>/<path>")
        posix = PurePosixPath(text.replace("\\", "/"))
        if posix.is_absolute() or ".." in posix.parts:
            raise CorpusError(
                f"{text!r} is outside the corpus; give a path as <source>/<path>, "
                f"one of: {', '.join(self.sources)}"
            )
        entry = self._files.get(posix.as_posix().removeprefix("./"))
        if entry is None:
            raise CorpusError(
                f"{text!r} is not a file in the corpus; addresses look like "
                "<source>/<path>, and a pattern search lists them"
            )
        real = entry.file.resolve()
        if not real.is_relative_to(self._roots[entry.source]):
            raise CorpusError(f"{text!r} links outside its source and cannot be read")
        if not real.is_file():
            raise CorpusError(f"{text!r} no longer exists")
        return entry

    def read_text(self, address: str) -> str:
        """The file's current text, decoded as UTF-8 (undecodable bytes replaced)."""
        entry = self.resolve(address)
        return entry.file.read_text(encoding="utf-8", errors="replace")

    def lines(self, address: str) -> list[str]:
        """The file's lines, numbered from 1 by an editor: `lines(a)[n - 1]` is line n."""
        return source_lines(self.read_text(address))

    def excerpt(self, address: str, start: int, end: int) -> Chunk:
        """Lines `start` to `end` (1-based, inclusive, clipped to the file) as a citable chunk:
        its `locator` is `path:Lstart-Lend`, its title the file's address, and its id changes
        when the lines do. An empty range is a `CorpusError`."""
        entry = self.resolve(address)
        lines = self.lines(address)
        first, last = max(1, int(start)), min(len(lines), int(end))
        if first > last:
            raise CorpusError(
                f"{entry.address} has {len(lines)} lines; lines {start} to {end} are empty"
            )
        text = "\n".join(lines[first - 1 : last])
        source = self.manifest.get(entry.source)
        return Chunk(
            id=chunk_id(entry.source, entry.path, f"L{first}-L{last}", text),
            source=entry.source,
            path=entry.path,
            title=entry.address,
            url=source.url_for(entry.path),
            text=text,
            line_start=first,
            line_end=last,
        )
