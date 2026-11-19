"""Agentic search tools: find corpus files by pattern, search their lines, read a range of lines.

The three tools a coding agent searches with, over `CorpusFiles` (the files ingest reads, and
nothing else) instead of over the disk. They are closures over one run's `RunState`, built
per question by `FileTools.tools()`, so each one counts itself in `run.usage.tool_calls`,
logs itself with `run.record_tool_call()`, and a read adds its lines to `run.retrieved` as a
citable excerpt.

Everything a tool returns is capped (files listed, matching lines, characters, lines per
read), and the output says when it was cut and how to narrow the next call: a small model
that cannot see the cut assumes it saw everything. The caps are sized for an 8K window: the
system prompt, the question and the Answer schema take about 1,500 tokens, an 80-line read
of markdown about 1,000 to 1,400, so three reads and a search listing fit with room for the
answer.

What the tools show the model passes the same indirect-injection scan a `search_docs` result
does (`Guardrails.check_context`): a read through `RunState.set_retrieved()`, a search's
matching lines grouped per file, a listing per address. Lines the scan drops are withheld and
the output says how many.

The model writes the search pattern, so the pattern is compiled with the `regex` module rather
than `re` and every match runs under a deadline: a pattern that backtracks without end
(`(a|aa)+b` on a long run of a's) stops the search with a note instead of stalling the run.
Lines are scanned up to `Caps.scan_line_chars` characters.

A file read has no similarity score for the output guard's grounding floor (`check_support()`),
which refuses when the best dense score in a run is under `min_dense_score`. An excerpt here
carries no dense score and is marked `kind="excerpt"`; `check_support()` lets an answer below
the floor stand only when every citation points at an excerpt and one of them keeps a quote
the citation check found in the lines read. A weak `search_docs` hit cited next to an excerpt
still needs the floor.
"""

from __future__ import annotations

import fnmatch
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import regex

from .corpus.files import CorpusFiles
from .corpus.load import _glob_re
from .errors import CorpusError
from .schemas import Chunk, RetrievedChunk

# `Chunk.kind` of a file read: `check_support()` treats an answer resting on these alone as
# grounded in the lines read instead of holding it to the dense-score floor.
EXCERPT = "excerpt"

TOOL_NAMES = ("find_files", "search_files", "read_file")


@dataclass(frozen=True)
class Caps:
    """What one call may return. `max_chars` caps every output; the others cap its parts."""

    max_files: int = 40  # addresses one find_files call lists
    max_matches: int = 20  # matching lines one search_files call lists
    per_file: int = 3  # matching lines listed from any one file
    line_chars: int = 160  # a matching line is cut to this many characters
    read_lines: int = 80  # lines one read_file call returns
    max_chars: int = 4000  # characters any one output carries
    search_seconds: float = 2.0  # wall time one search_files call may spend matching
    scan_line_chars: int = 2000  # a line is searched up to this many characters


@dataclass(frozen=True)
class Scope:
    """A retrieval scope (the eval set's `retrieval:` card) applied to files: only `sources`,
    and for a source with path globs only the paths one matches, as `scope_filter` does for
    the index. None of this narrows `CorpusFiles`' own allow-list; it narrows inside it."""

    sources: tuple[str, ...]
    include_paths: dict[str, list[str]]

    def allows(self, source: str, path: str) -> bool:
        if source not in self.sources:
            return False
        globs = self.include_paths.get(source)
        return globs is None or any(fnmatch.fnmatchcase(path, g) for g in globs)


def _clip(text: str, limit: int) -> tuple[str, bool]:
    if len(text) <= limit:
        return text, False
    cut = text.rfind("\n", 0, limit)
    return text[: cut if cut > 0 else limit], True


def _pattern_re(pattern: str) -> re.Pattern[str]:
    """A file pattern over addresses. A pattern without a slash matches the file name in any
    directory (`*.py`, `lc_agent.py`), the way a model usually means it."""
    pattern = pattern.strip().lstrip("/")
    if "/" not in pattern:
        pattern = "**/" + pattern
    return _glob_re(pattern)


_GLOB_CHARS = set("*?[")


def _find_matcher(pattern: str) -> Callable[[str], bool]:
    """find_files' pattern. A glob (`*`, `?` or `[` in it) matches as `_pattern_re` says. A
    plain word or path matches any address containing it, ignoring case, and failing that any
    address containing its last part: models call find_files with 'retriever' or
    'repo/src/retriever.py' and mean the file whose name holds it."""
    pattern = pattern.strip()
    if _GLOB_CHARS & set(pattern):
        regex = _pattern_re(pattern)
        return lambda address: bool(regex.match(address))
    needle = pattern.strip("/").lower()
    tail = needle.rsplit("/", 1)[-1]
    return lambda address: needle in address.lower() or (bool(tail) and tail in address.lower())


def _in_paths(pattern: str) -> Callable[[str], bool]:
    """search_files' `path_pattern`: a file pattern that also takes a directory, so
    'repo/src/*', 'repo/src' and 'guardrails' mean everything under them. Small models write
    the directory they mean and stop there; a strict glob turned 'repo/*' into no files."""
    regex = _pattern_re(pattern.rstrip("/"))

    def matches(address: str) -> bool:
        parts = address.split("/")
        return any(regex.match("/".join(parts[:i])) for i in range(1, len(parts) + 1))

    return matches


def _search_re(pattern: str) -> tuple[regex.Pattern[str], str]:
    """The model's regular expression, case-insensitive. One that does not compile is searched
    for literally, and the output says so."""
    try:
        return regex.compile(pattern, regex.IGNORECASE), ""
    except regex.error as exc:
        return (
            regex.compile(regex.escape(pattern), regex.IGNORECASE),
            f"(not a valid regular expression ({exc}); searched for it literally)\n",
        )


class FileTools:
    """The three file tools for one run. `scope` narrows the files to an eval set's retrieval
    scope; `None` is the whole corpus."""

    def __init__(
        self,
        files: CorpusFiles,
        run: Any,
        caps: Caps | None = None,
        scope: Scope | None = None,
        by: str = "model",
    ) -> None:
        self.files = files
        self.run = run
        self.caps = caps or Caps()
        self.scope = scope
        self.by = by  # "engine" for calls the engine makes on the model's behalf
        self._seen: dict[tuple[str, str], str] = {}

    # -- helpers ----------------------------------------------------------------------------

    def addresses(self) -> list[str]:
        out = []
        for address in self.files.addresses():
            source, _, path = address.partition("/")
            if self.scope is None or self.scope.allows(source, path):
                out.append(address)
        return out

    def _in_scope(self, address: str) -> None:
        entry = self.files.resolve(address)
        if self.scope is not None and not self.scope.allows(entry.source, entry.path):
            raise CorpusError(
                f"{address!r} is outside the files this question may use; find_files lists them"
            )

    def _repeat(self, tool: str, args: dict) -> str | None:
        """A call made before gets a pointer back instead of the same output again: small
        models repeat a search when they do not know what to do next, and a repeated output
        only fills the window."""
        key = (tool, repr(sorted(args.items())))
        if key in self._seen:
            self.run.record_tool_call(
                tool, args, status="rejected", reason="same call as before", by=self.by
            )
            return (
                f"You already called {tool} with these arguments; the result is above. "
                "Search for something else, read a file you found, or call the Answer tool."
            )
        self._seen[key] = tool
        return None

    def _screen(self, parts: list[tuple[str, str]]) -> set[str]:
        """Run text the model is about to see through the run's context guard, the scan a
        `search_docs` result passes, and record the verdict. `parts` are (key, text) pairs;
        returns the keys whose text the guard kept."""
        if not parts:
            return set()
        chunks = [
            RetrievedChunk(
                chunk=Chunk(id=f"listing:{i}", source="", path=key, text=text),
                score=0.0,
                rank=i,
            )
            for i, (key, text) in enumerate(parts, 1)
        ]
        kept, verdict = self.run.guardrails.check_context(chunks)
        self.run.verdicts.append(verdict)
        return {r.chunk.path for r in kept}

    def _finish(self, text: str) -> str:
        clipped, cut = _clip(text, self.caps.max_chars)
        if cut:
            clipped += "\n(output cut at the size limit; narrow the call to see the rest)"
        return clipped

    # -- the tools ------------------------------------------------------------------------------

    def find_files(self, pattern: str) -> str:
        args = {"pattern": pattern}
        self.run.usage.tool_calls += 1
        if (again := self._repeat("find_files", args)) is not None:
            return again
        matcher = _find_matcher(pattern)
        found = [a for a in self.addresses() if matcher(a)]
        self.run.record_tool_call("find_files", args, hits=len(found), by=self.by)
        if not found:
            sources = sorted({a.partition("/")[0] for a in self.addresses()})
            return (
                f"No file matches {pattern!r}. Addresses look like <source>/<path>, with "
                f"sources {', '.join(sources)}; '*' stays inside one directory, '**' crosses "
                "them, and a word without '*' matches any address containing it. To find a "
                "word inside the files, use search_files."
            )
        shown = found[: self.caps.max_files]
        kept = self._screen([(a, a) for a in shown])
        lines = [f"{len(found)} files match {pattern!r}:", *(a for a in shown if a in kept)]
        if len(found) > len(shown):
            lines.append(f"({len(found) - len(shown)} more; narrow the pattern)")
        if withheld := len(shown) - len(kept):
            lines.append(f"({withheld} withheld by the content guard)")
        return self._finish("\n".join(lines))

    def _search(
        self, pattern: str, path_pattern: str = ""
    ) -> tuple[list[tuple[str, list[tuple[int, str]]]], list[str], str, str]:
        """The matching lines per file inside `path_pattern`, a few files outside it with a
        match (for a miss), the file the deadline stopped at, and the note on the pattern."""
        compiled, note = _search_re(pattern)
        paths = _in_paths(path_pattern) if path_pattern.strip() else None
        deadline = time.monotonic() + self.caps.search_seconds
        cut = self.caps.scan_line_chars
        stopped = ""
        per_file: list[tuple[str, list[tuple[int, str]]]] = []
        elsewhere: list[str] = []  # files outside path_pattern with a match, for a miss
        for address in self.addresses():
            inside = paths is None or paths(address)
            if not inside and (per_file or len(elsewhere) >= 3):
                continue  # only a miss inside path_pattern needs to know what is outside
            try:
                lines = self.files.lines(address)
            except CorpusError:
                continue  # deleted since the listing
            hits = []
            try:
                for n, line in enumerate(lines, 1):
                    left = deadline - time.monotonic()
                    if left <= 0:
                        raise TimeoutError
                    if compiled.search(line[:cut], timeout=left):
                        hits.append((n, line))
                        if not inside:
                            break
            except TimeoutError:
                stopped = address
            if hits and inside:
                per_file.append((address, hits))
            elif hits:
                elsewhere.append(address)
            if stopped:
                break
        return per_file, elsewhere, stopped, note

    def search_files(self, pattern: str, path_pattern: str = "") -> str:
        args = {"pattern": pattern, "path_pattern": path_pattern}
        self.run.usage.tool_calls += 1
        if (again := self._repeat("search_files", args)) is not None:
            return again
        found = self._search(pattern, path_pattern)
        per_file, elsewhere, stopped, note = found
        paths = path_pattern.strip() or None
        total = sum(len(h) for _, h in per_file)
        self.run.record_tool_call(
            "search_files",
            args,
            hits=total,
            reason="stopped at the time limit" if stopped else "",
            by=self.by,
        )
        stop_note = (
            f"(search stopped at {stopped} after {self.caps.search_seconds:g} s; the pattern "
            "is too slow to match: use a simpler one or give path_pattern)\n"
            if stopped
            else ""
        )
        if not per_file:
            if elsewhere:
                return (
                    f"{note}{stop_note}No line matches {pattern!r} in files matching "
                    f"{path_pattern!r}, but other files have matches, for example "
                    f"{', '.join(elsewhere)}. Search again without path_pattern."
                )
            return (
                f"{note}{stop_note}No line matches {pattern!r}"
                + (f" in files matching {path_pattern!r}" if paths is not None else "")
                + ". A pattern matches inside one line: search for one distinctive word or "
                "identifier, or join alternatives with '|'."
            )
        # The files with the most matching lines first: a pattern of common words otherwise
        # fills the listing with whichever source sorts first.
        per_file.sort(key=lambda item: (-len(item[1]), item[0]))
        listed: list[tuple[str, list[str]]] = []
        shown = 0
        for address, hits in per_file:
            if shown >= self.caps.max_matches:
                break
            rows = []
            for n, line in hits[: self.caps.per_file]:
                if shown >= self.caps.max_matches:
                    break
                text = line.strip()
                if len(text) > self.caps.line_chars:
                    text = text[: self.caps.line_chars] + "..."
                rows.append(f"{address}:{n}: {text}")
                shown += 1
            listed.append((address, rows))
        kept = self._screen([(a, "\n".join(rows)) for a, rows in listed])
        out = [f"{note}{stop_note}{total} matching lines in {len(per_file)} files:"]
        for address, rows in listed:
            if address in kept:
                out.extend(rows)
        if total > shown:
            out.append(
                f"({total - shown} more matching lines not shown; narrow the pattern or "
                "give path_pattern)"
            )
        if withheld := len(listed) - len(kept):
            out.append(f"(matching lines from {withheld} files withheld by the content guard)")
        out.append("Read a file with read_file to see the lines around a match.")
        return self._finish("\n".join(out))

    def read_file(self, path: str, start_line: int = 1, end_line: int = 0) -> str:
        args = {"path": path, "start_line": start_line, "end_line": end_line}
        self.run.usage.tool_calls += 1
        if (again := self._repeat("read_file", args)) is not None:
            return again
        try:
            self._in_scope(path)
            total = len(self.files.lines(path))
            first = max(1, int(start_line or 1))
            if first > total:
                raise CorpusError(f"{path} has {total} lines; start_line {first} is past the end")
            wanted = int(end_line or 0)
            last = min(total, first + self.caps.read_lines - 1)
            if wanted >= first:
                last = min(last, wanted)
            chunk = self.files.excerpt(path, first, last)
        except (CorpusError, ValueError) as exc:
            self.run.record_tool_call(
                "read_file", args, status="rejected", reason=str(exc), by=self.by
            )
            return f"Cannot read: {exc}"
        # No dense score: a read is not a similarity match (see the module docstring).
        hit = RetrievedChunk(
            chunk=chunk.model_copy(update={"kind": EXCERPT}),
            score=1.0,
            rank=len(self.run.retrieved) + 1,
        )
        merged = _merge(self.run.retrieved, [hit])
        kept = self.run.set_retrieved(merged)
        if hit.chunk.id not in {r.chunk.id for r in kept}:
            self.run.record_tool_call(
                "read_file",
                args,
                status="withheld",
                reason="withheld by the context guard",
                by=self.by,
            )
            return "These lines were withheld by the content guard; read something else."
        self.run.record_tool_call(
            "read_file", args, hits=chunk.line_end - chunk.line_start + 1, by=self.by
        )
        return self._finish(render_excerpt(hit, total))

    def fallback(self, question: str) -> bool:
        """Search and read on the model's behalf when it answered without reading anything,
        as lc-agent searches the index for a model that never searched. Of the question's
        candidate terms (`question_terms`, at most six), the one matching the fewest lines,
        but some, as a whole word, the way a rare word is the telling one; then
        `Caps.read_lines` lines from a little before the first match in the file with the
        most matches. Logged as one search and one read. True when it read something."""
        best: tuple[int, str, list[tuple[str, list[tuple[int, str]]]]] | None = None
        for term in question_terms(question)[:6]:
            pattern = rf"\b{regex.escape(term)}\b"
            per_file, _, _, _ = self._search(pattern)
            count = sum(len(h) for _, h in per_file)
            if count and (best is None or count < best[0]):
                best = (count, pattern, per_file)
        if best is None:
            return False
        count, pattern, per_file = best
        self.run.usage.tool_calls += 1
        self.run.record_tool_call("search_files", {"pattern": pattern}, hits=count, by=self.by)
        address, lines = max(per_file, key=lambda item: (len(item[1]), -len(item[0])))
        first = max(1, lines[0][0] - self.caps.read_lines // 4)
        self.read_file(address, first, first + self.caps.read_lines - 1)
        return bool(self.run.retrieved)

    def tools(self) -> list[Callable[..., str]]:
        """The tools as plain functions; the model sees each docstring as the description."""

        def find_files(pattern: str) -> str:
            """List the corpus files whose address matches a glob pattern, such as
            'repo/src/**/*.py', or contains a word, such as 'retriever'. Addresses look like
            <source>/<path>. To find a word inside the files, use search_files."""
            return self.find_files(pattern)

        def search_files(pattern: str, path_pattern: str = "") -> str:
            """Search the lines of the corpus files for a regular expression (case-insensitive)
            and list the matches as <address>:<line>: <text>. path_pattern optionally limits
            the search to files matching a glob, such as 'repo/src/**'."""
            return self.search_files(pattern, path_pattern)

        def read_file(path: str, start_line: int = 1, end_line: int = 0) -> str:
            """Read numbered lines of one corpus file by its <source>/<path> address, at most
            80 lines per call, from start_line (default 1) to end_line (default: 80 lines on).
            The result is a document you can cite by its id."""
            return self.read_file(path, start_line, end_line)

        return [find_files, search_files, read_file]


_STOP = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "but",
        "by",
        "can",
        "do",
        "does",
        "for",
        "from",
        "how",
        "i",
        "in",
        "is",
        "it",
        "its",
        "my",
        "of",
        "on",
        "or",
        "so",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "these",
        "this",
        "to",
        "two",
        "use",
        "used",
        "uses",
        "using",
        "what",
        "when",
        "where",
        "which",
        "while",
        "who",
        "why",
        "will",
        "with",
        "would",
        "you",
        "your",
        "about",
        "after",
        "before",
        "between",
        "does",
        "each",
        "into",
        "more",
        "most",
        "other",
        "same",
        "should",
        "some",
        "than",
        "through",
        "under",
    ]
)
_CODE = re.compile(r"`([^`]{3,60})`")
# Identifier shapes: a call, snake_case or dotted, a private name, a path, CamelCase, an
# acronym, a hyphenated name.
_SHAPES = (
    re.compile(r"\b([A-Za-z_][\w.]*)\(\)"),
    re.compile(r"\b([A-Za-z]\w*[_.]\w+)\b"),
    re.compile(r"(?<![\w.])(_[a-z]\w+)\b"),
    re.compile(r"(/[\w.-]+(?:/[\w.-]+)+)"),
    re.compile(r"\b([A-Z][a-z]+(?:[A-Z][a-z0-9]*)+)\b"),
    re.compile(r"\b([A-Z]{2,}[A-Z0-9]*)\b"),
    re.compile(r"\b([a-z][a-z0-9]*(?:-[a-z0-9]+)+)\b"),
)


def question_terms(question: str) -> list[str]:
    """What a fallback search may look for: the backticked text if there is any, else the
    identifier-shaped tokens (a call, snake_case or dotted, a private name, a path, CamelCase,
    an acronym, a hyphenated name), else the words that are not stop words."""
    if code := [c.strip() for c in _CODE.findall(question) if c.strip()]:
        return list(dict.fromkeys(code))
    shaped = [m for shape in _SHAPES for m in shape.findall(question)]
    shaped = [m for m in shaped if m.lower() not in _STOP and not m.lower().endswith("'s")]
    if shaped:
        return list(dict.fromkeys(shaped))
    words = [w for w in re.findall(r"[A-Za-z][\w-]{3,}", question) if w.lower() not in _STOP]
    return list(dict.fromkeys(words))


def question_term(question: str) -> str:
    """The longest of `question_terms`, or "" when there are none."""
    terms = question_terms(question)
    return max(terms, key=len) if terms else ""


def _merge(existing: list[RetrievedChunk], new: list[RetrievedChunk]) -> list[RetrievedChunk]:
    seen = {r.chunk.id for r in existing}
    return [*existing, *(r for r in new if r.chunk.id not in seen)]


def render_excerpt(hit: RetrievedChunk, total: int) -> str:
    """The excerpt as `search_docs` shows a chunk (`format_context`), with line numbers in
    front of the lines and the address and range as its section, then where the file goes on.
    The numbers are only in the output: the chunk's text, which quotes are checked against,
    has none."""
    from .engines.common import format_context

    chunk = hit.chunk
    numbered = "\n".join(
        f"{n}: {line}" for n, line in enumerate(chunk.text.split("\n"), chunk.line_start)
    )
    shown = hit.model_copy(
        update={
            "chunk": chunk.model_copy(
                update={
                    "text": numbered,
                    "heading": f"{chunk.title} lines {chunk.line_start}-{chunk.line_end}",
                }
            )
        }
    )
    out = format_context([shown])
    if chunk.line_end < total:
        out += f"\n({chunk.title} has {total} lines; read on with start_line={chunk.line_end + 1})"
    out += "\nCite this text by its id; quote the text without the line numbers."
    return out
