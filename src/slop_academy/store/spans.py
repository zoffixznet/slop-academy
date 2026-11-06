"""Where a chunk sits in its document, as character offsets into `Document.text`.

Late chunking pools a chunk's vector from the tokens of its span, and contextual retrieval
puts a window around the chunk in the prompt when the document does not fit. A chunk's text
is not quite a verbatim slice of the document: the markdown splitters strip each line's
indentation and rewrap whitespace, and a code window drops leading blank lines. So the match
ignores whitespace: the document and the chunk are compared with every run of whitespace
collapsed to one space, and the match is mapped back to the original offsets.
"""

from __future__ import annotations

from ..corpus.load import Document
from ..schemas import Chunk


def _collapse(text: str) -> tuple[str, list[int]]:
    """`text` with whitespace runs collapsed to one space and leading whitespace dropped,
    plus the original offset of every character kept."""
    out: list[str] = []
    offsets: list[int] = []
    in_space = True
    for i, ch in enumerate(text):
        if ch.isspace():
            if not in_space:
                out.append(" ")
                offsets.append(i)
                in_space = True
        else:
            out.append(ch)
            offsets.append(i)
            in_space = False
    return "".join(out), offsets


class Spans:
    """Span lookup for one document; the collapsed text is computed once."""

    def __init__(self, doc: Document) -> None:
        self.text = doc.text
        self._flat, self._offsets = _collapse(doc.text)

    def find(self, chunk: Chunk) -> tuple[int, int] | None:
        """`(start, end)` of the chunk's text in the document, or None when it is not there
        (an extractor or a splitter changed more than whitespace). The first occurrence wins
        when a document repeats a passage."""
        needle = _collapse(chunk.text)[0].strip()
        if not needle:
            return None
        at = self._flat.find(needle)
        if at < 0:
            return None
        return self._offsets[at], self._offsets[at + len(needle) - 1] + 1
