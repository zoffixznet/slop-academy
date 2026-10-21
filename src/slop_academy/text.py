"""Clean-up for model-written prose, shared by every engine, the screener, the CLI and the web
app, so the same text reads the same everywhere.

- `tidy_fences`: small models sometimes end an answer with a stray code fence ("...rank from
  1.```") or open a fenced block and never close it. Drop the stray trailing fence, close the
  unclosed block, and leave well-formed code blocks alone.
- `scrub_chunk_ids`: graders like to paste raw chunk ids into prose ("(chunk_id: 3aa3915d4286)").
  The ids belong in structured citations, not in text a person reads.
- `first_sentences`: a short verdict out of a longer paragraph.
- `json_string_prefix`: the text of one string field of a JSON object that is still streaming.
"""

from __future__ import annotations

import json
import re

# An opening fence: up to three spaces, then 3+ backticks (info string without backticks) or
# 3+ tildes. A closing fence is the same character, at least as long, with nothing after it.
_OPEN_FENCE = re.compile(r"^ {0,3}(?P<fence>`{3,}(?=[^`]*$)|~{3,})(?P<info>.*)$")
_TRAILING_TICKS = re.compile(r"`{3,}\s*$")
_TICK_RUN = re.compile(r"`{3,}")


def _closes(line: str, fence: str) -> bool:
    m = re.match(r"^ {0,3}(`{3,}|~{3,})\s*$", line)
    return bool(m and m.group(1)[0] == fence[0] and len(m.group(1)) >= len(fence))


def tidy_fences(text: str) -> str:
    """Drop unmatched trailing code fences and close an unclosed fenced block.

    Well-formed fenced blocks and inline code are left exactly as they are.
    """
    if not text or ("```" not in text and "~~~" not in text):
        return text
    lines = text.rstrip().split("\n")
    open_fence: str | None = None
    open_at = -1
    for i, line in enumerate(lines):
        if open_fence is not None:
            if _closes(line, open_fence):
                open_fence = None
            continue
        m = _OPEN_FENCE.match(line)
        if m:
            open_fence, open_at = m.group("fence"), i
    if open_fence is not None:
        if not any(line.strip() for line in lines[open_at + 1 :]):
            # A fence with nothing after it is a stray, not a code block.
            del lines[open_at:]
        else:
            lines.append(open_fence)
    elif lines:
        # A prose line that ends in an unpaired run of backticks ("...from 1.```").
        last = lines[-1]
        if not _OPEN_FENCE.match(last) and len(_TICK_RUN.findall(last)) % 2 == 1:
            lines[-1] = _TRAILING_TICKS.sub("", last)
    return "\n".join(lines).rstrip()


_HEX_ID = r"[0-9a-f]{12}"
_ID_LABEL = r"(?:chunk[\s_-]?ids?|chunks?|ids?|doc(?:ument)?s?)\s*[:=#]?\s*"
# "(chunk_id: 3aa3915d4286)", "[chunk 3aa3915d4286, 9099b7db9a10]", "(3aa3915d4286)"
_BRACKETED_IDS = re.compile(
    rf"\s*[(\[]\s*(?:{_ID_LABEL})?{_HEX_ID}(?:\s*(?:,|;|and)\s*(?:{_ID_LABEL})?{_HEX_ID})*\s*[)\]]",
    re.IGNORECASE,
)
# "chunk_id: 3aa3915d4286" or "chunk 3aa3915d4286" in running text
_LABELLED_ID = re.compile(rf"\s*\b{_ID_LABEL}{_HEX_ID}\b", re.IGNORECASE)


def scrub_chunk_ids(text: str, known_ids: set[str] | None = None) -> str:
    """Remove raw chunk ids from prose, bracketed or labelled, plus any bare known ids."""
    if not text:
        return text
    out = _BRACKETED_IDS.sub("", text)
    out = _LABELLED_ID.sub("", out)
    for cid in known_ids or ():
        out = re.sub(rf"\s*\b{re.escape(cid)}\b", "", out)
    out = re.sub(r"[ \t]+([.,;:])", r"\1", out)  # "point ." left behind by a removal
    out = re.sub(r"[ \t]{2,}", " ", out)
    return out.strip()


def chunk_ids_in(text: str) -> list[str]:
    """The chunk ids a piece of prose mentions in brackets or with a label, in order."""
    ids: list[str] = []
    for m in (*_BRACKETED_IDS.finditer(text or ""), *_LABELLED_ID.finditer(text or "")):
        for cid in re.findall(_HEX_ID, m.group(0)):
            if cid not in ids:
                ids.append(cid)
    return ids


_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(`])")


def first_sentences(text: str, n: int = 2, max_chars: int = 320) -> str:
    """The first `n` sentences of `text`, cut at a word boundary if still over `max_chars`."""
    text = " ".join((text or "").split())
    if not text:
        return ""
    out = " ".join(_SENTENCE_END.split(text)[:n])
    if len(out) > max_chars:
        out = out[:max_chars].rsplit(" ", 1)[0].rstrip(",;:") + "..."
    return out


# How the screener used to append a follow-up round to the grader's notes.
_FOLDED_REPLY = re.compile(r"\n\nFollow-up: .*?\nCandidate: (?P<reply>.*)\Z", re.DOTALL)
# A "Follow-up question: ..." paragraph a grader wrote into its notes.
_FOLLOW_UP_PARA = re.compile(
    r"(?:^|(?<=\s))\**Follow[- ]up(?: question)?\**\s*:.*?(?=\n\s*\n|\Z)",
    re.IGNORECASE | re.DOTALL,
)


def split_notes(
    text: str, follow_up: str | None = None, known_ids: set[str] | None = None
) -> tuple[str, str | None]:
    """Grader notes fit to read, plus the candidate's follow-up reply if an older session folded
    it into the notes. When the grade has a follow-up question, a copy of it in the notes is
    dropped (it is shown on its own)."""
    text = text or ""
    reply = None
    m = _FOLDED_REPLY.search(text)
    if m:
        reply = m.group("reply").strip() or None
        text = text[: m.start()]
    if follow_up and follow_up.strip():
        text = _FOLLOW_UP_PARA.sub("", text).replace(follow_up.strip(), "")
    return tidy_fences(scrub_chunk_ids(text, known_ids)), reply


def clean_notes(text: str, follow_up: str | None = None, known_ids: set[str] | None = None) -> str:
    return split_notes(text, follow_up, known_ids)[0]


# --- streamed JSON ----------------------------------------------------------------------------

# One step through a JSON string body: a run of plain characters, a complete escape, or the
# closing quote. Anything else is an escape cut off by a chunk boundary.
_STRING_TOKEN = re.compile(r'[^"\\]+|\\u[0-9a-fA-F]{4}|\\[^u]|"')


def json_string_prefix(buffer: str, key: str) -> tuple[str, bool]:
    """The value of string field `key` in a JSON object still being written left to right, as
    far as `buffer` has got, and whether the string is complete.

    A schema-constrained answer streams its `answer` field long before the object closes, so
    its text can be shown while the citations are still being written. An escape sequence
    cut off by the chunk boundary (`\\` or `\\u12` at the very end) is held back until the
    rest arrives. Before the field's opening quote has arrived the prefix is empty.
    """
    start = re.search(rf'"{re.escape(key)}"\s*:\s*"', buffer)
    if not start:
        return "", False
    body = buffer[start.end() :]
    pos = 0
    complete = False
    while pos < len(body):
        m = _STRING_TOKEN.match(body, pos)
        if m is None:
            break
        if m.group(0) == '"':
            complete = True
            break
        pos = m.end()
    raw = body[:pos]
    try:
        return json.loads(f'"{raw}"', strict=False), complete
    except ValueError:
        return raw, complete
