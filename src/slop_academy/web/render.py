"""Presentation helpers for the templates: quote highlighting and the comparison analysis."""

from __future__ import annotations

import re
from collections import Counter
from typing import Any

from markupsafe import Markup, escape

from ..schemas import EngineResult
from ..text import tidy_fences

_WORD = re.compile(r"\w+", re.UNICODE)


def highlight(text: str, quote: str) -> Markup:
    """The chunk text, escaped, with the quoted span wrapped in <mark>.

    Matches word by word, ignoring case, whitespace, punctuation and markdown markers between
    words, which is the same tolerance the citation check applies.
    """
    words = _WORD.findall(quote or "")
    if not words:
        return escape(text)
    pattern = re.compile(r"[\W_]+".join(re.escape(w) for w in words), re.IGNORECASE)
    m = pattern.search(text)
    if not m:
        return escape(text)
    return Markup("{}<mark>{}</mark>{}").format(
        text[: m.start()], text[m.start() : m.end()], text[m.end() :]
    )


_FENCED = re.compile(r"^ {0,3}(`{3,}|~{3,})[^\n`]*\n(.*?)\n {0,3}\1[`~]*[ \t]*$", re.M | re.S)


def inline_code(text: str | None) -> Markup:
    """Escape model-written text (fences tidied first) and render its fenced blocks as <pre>
    and its `backtick` spans as <code>."""
    # NUL delimits the stashed-block placeholders below, so none may come from the text.
    escaped = str(escape(tidy_fences(text or ""))).replace("\x00", "")
    blocks: list[str] = []

    def stash(m: re.Match) -> str:
        blocks.append(f'<pre class="codeblock"><code>{m.group(2)}</code></pre>')
        return f"\x00{len(blocks) - 1}\x00"

    escaped = _FENCED.sub(stash, escaped)
    escaped = re.sub(r"`([^`\n]+)`", r"<code>\1</code>", escaped)
    return Markup(re.sub(r"\x00(\d+)\x00", lambda m: blocks[int(m.group(1))], escaped))


def verdict_counts(result: EngineResult) -> dict[str, int]:
    return dict(Counter(v.status for v in result.verdicts))


def compare_analysis(results: list[EngineResult]) -> dict[str, Any]:
    """What differs between engines on one question: which chunks each cited (and how many
    engines agree on each), and who was cheapest and fastest."""
    cited: dict[str, set[str]] = {}
    for r in results:
        ids = {c.chunk_id for c in (r.answer.citations if r.answer else [])}
        cited[r.engine] = ids
    counts = Counter(i for ids in cited.values() for i in ids)
    answered = [r for r in results if r.status == "answered"]
    shared = {i for i, n in counts.items() if n == len(answered) and len(answered) > 1}
    out: dict[str, Any] = {
        "cite_counts": dict(counts),
        "shared": shared,
        "engines": len(results),
        "fewest_calls": None,
        "fastest": None,
        "unique": {
            e: sorted(ids - {i for i, n in counts.items() if n > 1}) for e, ids in cited.items()
        },
    }
    if answered:
        out["fewest_calls"] = min(r.usage.llm_calls for r in answered)
        out["fastest"] = min(answered, key=lambda r: r.usage.latency_s).engine
    return out
