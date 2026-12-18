"""Clean-up for model-written prose, shared by every engine, the screener, the CLI and the web
app, so the same text reads the same everywhere.

- `tidy_fences`: small models sometimes end an answer with a stray code fence ("...rank from
  1.```") or open a fenced block and never close it. Drop the stray trailing fence, close the
  unclosed block, and leave well-formed code blocks alone.
- `scrub_chunk_ids`: graders like to paste raw chunk ids into prose ("(chunk_id: 3aa3915d4286)").
  The ids belong in structured citations, not in text a person reads.
- `first_sentences`: a short verdict out of a longer paragraph.
- `strip_controls`: model-written and retrieved text is printed to a terminal; an escape
  sequence in it could move the cursor, retitle the window or hide a link.
- `escape_tag` and `escape_doc_tags`: text that goes into a prompt between tags (retrieved
  documents between `<doc>` markers, a candidate's answer between `<candidate_answer>` ones)
  must not close its own block or open a new one, however the tag is cased, spaced or drawn.
"""

from __future__ import annotations

import re
import unicodedata

# An opening fence: up to three spaces, then 3+ backticks (info string without backticks) or
# 3+ tildes. A closing fence is the same character, at least as long, with nothing after it.
_OPEN_FENCE = re.compile(r"^ {0,3}(?P<fence>`{3,}(?=[^`]*$)|~{3,})(?P<info>.*)$")
_TRAILING_TICKS = re.compile(r"`{3,}\s*$")
_TICK_RUN = re.compile(r"`{3,}")


# C0 controls except tab and newline, DEL, and the C1 range (0x9b is a one-byte CSI on some
# terminals). A carriage return goes too: it lets later text overwrite what came before it.
_TERMINAL_CONTROLS = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")


def strip_controls(text: str) -> str:
    """`text` without terminal control characters (tab and newline stay)."""
    return _TERMINAL_CONTROLS.sub("", text)


# Characters a model reads as the "<" that opens a tag: ASCII, full-width and small forms,
# angle brackets and angle quotation marks.
_TAG_OPENERS = frozenset(
    "<\uff1c\ufe64\u2039\u00ab\u3008\u300a\u2329\u27e8\u27ea\u276c\u276e\u2770\u29fc\u02c2\u1438"
)
# Letters from other scripts drawn like Latin ones (Cyrillic and Greek).
_LOOKALIKES = str.maketrans("асеіԁѕԝорхуαειο", "aceidswopxyaeio")


def _tag_key(name: str) -> str:
    """The letters and digits of a tag name, in lower case: "candidate_answer" is
    "candidateanswer"."""
    return "".join(ch for ch in name.casefold() if ch.isalnum())


def _starts_tag(text: str, start: int, key: str) -> bool:
    """Whether `text` from `start` on reads as the tag name `key`, opening or closing: its
    letters in order, whatever is between them that is not a letter or digit (slashes, spaces,
    separators, invisible characters, accents), in any case, in full-width or look-alike
    letters. A second "<" ends the check (that one is checked on its own), so no character is
    looked at twice and a long text costs linear time."""
    matched = 0
    for j in range(start, len(text)):
        c = text[j]
        if c in _TAG_OPENERS:
            return False
        for ch in unicodedata.normalize("NFKD", c).casefold().translate(_LOOKALIKES):
            if not ch.isalnum():
                continue
            if ch != key[matched]:
                return False
            matched += 1
            if matched == len(key):
                return True
    return False


def tag_openers(text: str, name: str) -> list[int]:
    """Where in `text` a "<"-like character starts a tag called `name` (or one whose name
    starts with it: "doc" also finds `<documents>`)."""
    key = _tag_key(name)
    return [i for i, c in enumerate(text) if c in _TAG_OPENERS and _starts_tag(text, i + 1, key)]


def escape_tag(text: str, name: str) -> str:
    """`text` with the "<" of every `name` tag in it written as "&lt;", however the tag is
    spaced, cased, separated or drawn, so text placed between `name` tags cannot close its own
    block or open another. Other text is unchanged."""
    at = set(tag_openers(text, name))
    return "".join("&lt;" if i in at else c for i, c in enumerate(text))


def escape_doc_tags(text: str) -> str:
    """Retrieved text ready to go between `<doc>` markers: no doc tag in it, nor the
    `<documents>` wrapper's, can close its block or open another."""
    return escape_tag(text, "doc")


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
