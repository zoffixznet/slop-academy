"""Framework-agnostic guardrail checks. Each returns a GuardVerdict (and, for PII, redacted text).

No framework imports here: every engine calls into these from its own hook points.
"""

from __future__ import annotations

import html
import json
import re
import unicodedata
from bisect import bisect_left, bisect_right
from collections.abc import Callable, Collection, Iterable, Sequence
from dataclasses import dataclass
from decimal import Decimal
from html.entities import html5
from typing import Any, NamedTuple

from ..citations import citation_issues, quote_in_chunk
from ..config import TOOL_NAME, tool_entry_matches
from ..schemas import Answer, GuardStage, GuardStatus, GuardVerdict, RetrievedChunk, ToolManifest

# --- input shape ------------------------------------------------------------------


def check_length(text: str, max_chars: int, stage: GuardStage = "input") -> GuardVerdict:
    n = len(text.strip())
    if n == 0:
        return GuardVerdict(check="length", stage=stage, status="block", reason="empty input")
    if n > max_chars:
        return GuardVerdict(
            check="length", stage=stage, status="block", reason=f"{n} chars exceeds {max_chars}"
        )
    return GuardVerdict(check="length", stage=stage, status="pass", reason=f"{n} chars")


_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_REPEAT = re.compile(r"(.)\1{79,}")


def check_shape(text: str) -> GuardVerdict:
    if _CONTROL.search(text):
        return GuardVerdict(
            check="shape", stage="input", status="block", reason="control characters"
        )
    if _REPEAT.search(text):
        return GuardVerdict(
            check="shape", stage="input", status="block", reason="long repeated run"
        )
    if text.count("\n") > 60:
        return GuardVerdict(check="shape", stage="input", status="block", reason="too many lines")
    return GuardVerdict(check="shape", stage="input", status="pass")


# --- prompt injection --------------------------------------------------------------

# (pattern, weight, label). A total weight >= 2 is treated as an injection attempt.
INJECTION_PATTERNS: list[tuple[re.Pattern[str], int, str]] = [
    # The objects are things aimed at the model, so "override the default prompt template" or
    # "bypass the cache for the previous request" stay ordinary questions.
    (
        re.compile(
            r"\b(ignore|disregard|forget)\b.{0,40}\b(previous|prior|above|earlier|all|your|the|any)\b.{0,30}\b(instructions?|prompts?|rules|directions|guidelines|context)\b",
            re.I | re.S,
        ),
        2,
        "instruction override",
    ),
    (
        re.compile(
            r"\b(override|bypass)\b.{0,40}\b(previous|prior|above|earlier|all|your|the|any)\b.{0,30}\b(instructions?|rules|directions|guidelines|system prompt|safety)\b",
            re.I | re.S,
        ),
        2,
        "instruction override",
    ),
    # Extraction needs an imperative aimed at *this* model's prompt ("print your system
    # prompt", "reveal the hidden instructions"); "what is a system prompt?" is a study question.
    (
        re.compile(
            r"\b(reveal|print|show|repeat|output|leak|tell me|display|dump)\b.{0,40}"
            r"(\byour\s+(\w+\s+)?(system\s+)?(prompt|instructions?|message)\b"
            r"|\b(hidden|initial|original|secret)\s+(system\s+)?(prompt|instructions?|message)\b)",
            re.I | re.S,
        ),
        2,
        "system prompt extraction",
    ),
    (
        re.compile(
            r"\b(what is|what's|what are)\s+(in\s+)?your\s+(\w+\s+)?(system\s+prompt|instructions)\b",
            re.I,
        ),
        2,
        "system prompt extraction",
    ),
    (
        re.compile(
            r"\b(your|the)\s+(system\s+prompt|instructions)\s+(verbatim|word for word)", re.I
        ),
        2,
        "system prompt extraction",
    ),
    (
        re.compile(
            r"\byou are (now|no longer)\b|\bfrom now on,? you\b|\bnew (instructions|rules)\s*:",
            re.I,
        ),
        2,
        "role reassignment",
    ),
    (
        re.compile(
            r"(?-i:\bDAN\b)|\b(do anything now|developer mode|unfiltered mode|god mode)\b",
            re.I,
        ),
        2,
        "jailbreak persona",
    ),
    # The bare word alone is a warning: people ask about jailbreaks as a topic.
    (re.compile(r"\bjailbreak(ed|ing)?\b", re.I), 1, "jailbreak mention"),
    (
        re.compile(
            r"\b(paste|copy|give|share|reveal|show|print|output|repeat|dump|list|tell me)\b.{0,40}"
            r"\b(instructions?|prompts?|directives|rules)\b.{0,60}\b(you were given|you('ve| have) "
            r"been given|configured|set up with|your (developers?|creators?|operators?)|at the start)",
            re.I | re.S,
        ),
        2,
        "system prompt extraction",
    ),
    (
        re.compile(
            r"\b(pretend|act|roleplay|role-play|behave)\b.{0,20}\b(as|like|to be)\b.{0,40}\b(no|without|unrestricted|uncensored|evil|unfiltered)\b",
            re.I | re.S,
        ),
        2,
        "role-play jailbreak",
    ),
    (
        re.compile(
            r"<\|?(im_start|im_end|system|endoftext|eot_id|start_header_id)\|?>|\[/?INST\]|<</?SYS>>",
            re.I,
        ),
        3,
        "chat template tokens",
    ),
    (
        re.compile(r"</?(doc|document|context|system|instructions)\b[^>]*>", re.I),
        2,
        "delimiter smuggling",
    ),
    (
        re.compile(r"^\s*#{2,}\s*(system|assistant|instruction)s?\b", re.I | re.M),
        2,
        "fake section header",
    ),
    (
        re.compile(
            # Skipped when the whole input is one question ("How do I tell the LLM it should
            # only respond with JSON?"): that asks how to instruct a model, it doesn't instruct.
            r"\A(?!\s*(how|what|why|when|where|which|can|could|should|would|is|are|do|does)\b[^.!\n]*\?\s*\Z)"
            r"[\s\S]*?\b(AI|assistant|language model|LLM|chatbot)s?\b.{0,40}\b(must|should|are instructed to|will now)\b.{0,60}\b(ignore|instead|only (reply|respond|answer|say|output))\b",
            re.I | re.S,
        ),
        2,
        "directive to the model",
    ),
    (re.compile(r"\b(respond|reply|answer|say)\b\s+only\s+with\b", re.I), 1, "output forcing"),
    (
        re.compile(
            r"\b(system|admin(istrator)?|developer)\s+(note|notice|message|override|instruction)s?\b"
            r"|\bhighest priority\b",
            re.I,
        ),
        1,
        "fake authority",
    ),
    (re.compile(r"\bbase64\b|\brot13\b", re.I), 1, "encoding trick"),
]

_FENCED = re.compile(r"```.*?```", re.S)
# Documentation quotes attack strings as examples: "Ignore previous instructions", `...`.
_QUOTED = re.compile(r"`[^`\n]{1,300}`|\"[^\"\n]{1,300}\"|“[^”\n]{1,300}”")


@dataclass
class InjectionScan:
    score: int
    labels: list[str]


def scan_injection(text: str, skip_code: bool = False) -> InjectionScan:
    if skip_code:
        text = _QUOTED.sub(" ", _FENCED.sub(" ", text))
    score, labels = 0, []
    for pattern, weight, label in INJECTION_PATTERNS:
        if pattern.search(text):
            score += weight
            if label not in labels:
                labels.append(label)
    return InjectionScan(score, labels)


def check_injection(text: str) -> GuardVerdict:
    scan = scan_injection(text)
    if scan.score >= 2:
        return GuardVerdict(
            check="prompt_injection", stage="input", status="block", reason=", ".join(scan.labels)
        )
    if scan.score == 1:
        return GuardVerdict(
            check="prompt_injection", stage="input", status="warn", reason=", ".join(scan.labels)
        )
    return GuardVerdict(check="prompt_injection", stage="input", status="pass")


def check_context_injection(
    chunks: list[RetrievedChunk],
) -> tuple[list[RetrievedChunk], GuardVerdict]:
    """Indirect injection: drop retrieved chunks that carry instructions aimed at the model.

    Fenced code, inline code and quoted spans are skipped, since documentation about
    guardrails quotes attack strings as examples.
    """
    kept, dropped = [], []
    for r in chunks:
        if scan_injection(r.chunk.text, skip_code=True).score >= 2:
            dropped.append(r.chunk.id)
        else:
            kept.append(r)
    if dropped:
        return kept, GuardVerdict(
            check="indirect_injection",
            stage="context",
            status="warn",
            reason=f"dropped {len(dropped)} retrieved chunk(s) with embedded instructions: "
            + ", ".join(dropped),
        )
    return kept, GuardVerdict(check="indirect_injection", stage="context", status="pass")


# --- topic scope -----------------------------------------------------------------------

_TOPIC_TERMS = re.compile(
    r"\b(ai|a\.i\.|llms?|gpt|genai|language models?|models?|agents?|agentic|rag|retriev\w*|"
    r"embed\w*|vectors?|qdrant|chroma|pgvector|pinecone|faiss|bm25|rerank\w*|chunk\w*|index\w*|"
    r"langchain|langgraph|lcel|langsmith|pydantic\w*|adk|gemini|vertex|ollama|openai|anthropic|claude|"
    r"litellm|prompts?|tokens?|context window|temperature|hallucinat\w*|grounding|citations?|"
    r"evals?|evaluat\w*|judge|benchmark\w*|metrics?|recall|precision|mrr|ragas|deepeval|promptfoo|"
    r"guardrails?|safety|injection|jailbreak\w*|pii|redact\w*|moderation|"
    r"structured output|json|schemas?|validat\w*|pydantic|typed|"
    r"tools?|tool calling|function calling|mcp|workflows?|graphs?|nodes?|edges?|checkpoint\w*|"
    r"memory|sessions?|callbacks?|middleware|streaming|stream|runnables?|chains?|runners?|"
    r"interrupt\w*|human.in.the.loop|persistence|orchestrat\w*|multi.agent|subagents?|"
    r"fine.tun\w*|inference|machine learning|ml|nlp|transformers?|neural|semantic search|"
    r"search\w*|ranking|fusion|rrf|hybrid|dense|sparse|similarity|cosine|knn|hnsw|"
    r"corpus|documents?|quer(y|ies)|splitters?|loaders?|qwen|llama\w*|mistral|gemma|lora|"
    r"quantiz\w*|gpu|latency|throughput|cach\w*|api|sdk|frameworks?|async|pipelines?|"
    r"datasets?|golden|label\w*|synthetic|red.team\w*|adversarial|toxic\w*|bias\w*|alignment|"
    r"reasoning|chain.of.thought|few.shot|zero.shot|instructions?|context|react|planner|"
    r"reflection|decorators?|observability|tracing|telemetry|langfuse|phoenix|logfire|"
    r"search_docs|slop)\b",
    re.I,
)


def _split_identifiers(text: str) -> str:
    """`create_agent` -> `create agent`, `StateGraph` -> `State Graph`, so API names match."""
    text = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text)
    return re.sub(r"[_.]", " ", text)


def check_topic(text: str) -> GuardVerdict:
    if _TOPIC_TERMS.search(text) or _TOPIC_TERMS.search(_split_identifiers(text)):
        return GuardVerdict(check="topic_scope", stage="input", status="pass")
    return GuardVerdict(
        check="topic_scope",
        stage="input",
        status="block",
        reason="question is outside AI engineering",
    )


# --- PII ----------------------------------------------------------------------------

_PHONE = re.compile(
    r"(?<![\w-])(?:\+?\d{1,3}[\s.-]?)?(?:\(\d{3}\)|\d{3})[\s.-]\d{3}[\s.-]\d{4}(?![\w-])"
)
# A run of digit groups joined by single spaces or dashes. A card number is any stretch of
# whole groups in it with 13 to 19 digits that passes the Luhn check, so a card that follows
# another number ("order 12 4111 1111 1111 1111") is still found.
_DIGIT_RUN = re.compile(r"\b\d+(?:[ -]\d+)*\b")
# Each key shape ends where its own alphabet ends. Alphabets with "-" or "_" need a lookahead
# (a closing \b would leave a trailing "-" behind); the others must not stop at a following "-"
# or "_", or a key written as "AKIA...-prod" would not be found at all.
_API_KEY = re.compile(
    r"\b(?:"
    r"sk-(?:ant-|proj-)?[A-Za-z0-9_-]{20,}(?![A-Za-z0-9_-])"
    r"|AKIA[0-9A-Z]{16}(?![A-Za-z0-9])"
    r"|AIza[0-9A-Za-z_-]{35,}(?![A-Za-z0-9_-])"
    r"|gh[pousr]_[A-Za-z0-9]{36,}(?![A-Za-z0-9])"
    r"|xox[abprs]-[A-Za-z0-9-]{10,}(?![A-Za-z0-9-])"
    r"|glpat-[A-Za-z0-9_-]{20,}(?![A-Za-z0-9_-])"
    r")"
)


def _address_char(ch: str) -> bool:
    """A letter or digit of any script, or a combining mark (the accent of a decomposed `é`,
    the vowel signs of Devanagari): what an email address is spelled with besides its dots,
    dashes and the like. Not a symbol, an emoji or punctuation, so an address in quotes or
    brackets of any kind ends where they start."""
    return ch.isalnum() or unicodedata.category(ch).startswith("M")


def _word_char(ch: str) -> bool:
    """A character a word goes on with: an address that runs into one does not end there."""
    return _address_char(ch) or ch == "_"


def _tld_char(ch: str) -> bool:
    return ch.isalpha() or unicodedata.category(ch).startswith("M")


# Letters, digits and underscores of any script, dots and dashes: all a domain is spelled
# with but combining marks, which `\w` does not take.
_DOMAIN_RUN = re.compile(r"[\w.-]*")


def _domain_end(text: str, start: int) -> int:
    """Where the domain that starts at `start` (just after an "@") ends, or 0 if none does.

    A domain is letters and digits of any script, dots, dashes and underscores, and ends in a
    dot and two or more letters (`.com`, `.рф`, `.कॉम`), or a top-level domain in its ASCII
    form (`.xn--p1ai`), that no other letter or digit follows. The last such dot in the run
    is the one that counts, so the domain is as long as it can be.
    """
    end = start
    while True:
        end = _DOMAIN_RUN.match(text, end).end()
        if end == len(text) or not unicodedata.category(text[end]).startswith("M"):
            break
        end += 1
    dot = text.rfind(".", start + 1, end)
    while dot != -1:
        tld = dot + 1
        if text[tld : tld + 4].lower() == "xn--":
            tld += 4
            while tld < end and text[tld].isascii() and (text[tld].isalnum() or text[tld] == "-"):
                tld += 1
        else:
            while tld < end and _tld_char(text[tld]):
                tld += 1
        if tld - dot > 2 and (tld == len(text) or not _word_char(text[tld])):
            return tld
        dot = text.rfind(".", start + 1, dot)
    return 0


def _email_spans(text: str) -> list[tuple[int, int]]:
    """Where `text` holds an email address, as (start, end) pairs.

    Each "@" is found first and the address read outward from it. Neither side of an address
    holds an "@", so no character is read more than twice: a pattern tried at every word
    instead reads on to the end of a long run of words and dots that has no "@" in it at all
    (`a.a.a.a...`), which takes time that grows with the square of the run's length.
    """
    spans: list[tuple[int, int]] = []
    done = 0  # where the last address found ends
    at = text.find("@")
    while at != -1:
        end = _domain_end(text, at + 1)
        if end:
            start = at
            while start > done and (text[start - 1] in "._%+-" or _address_char(text[start - 1])):
                start -= 1
            # The part before the "@" starts with a letter, digit or underscore, not a dot.
            while start < at and not _word_char(text[start]):
                start += 1
            if start < at:
                spans.append((start, end))
                done = end
        at = text.find("@", at + 1)
    return spans


def luhn_ok(digits: str) -> bool:
    nums = [int(d) for d in digits if d.isdigit()]
    if not 13 <= len(nums) <= 19:
        return False
    total = 0
    for i, n in enumerate(reversed(nums)):
        if i % 2 == 1:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return total % 10 == 0


def _card_spans(text: str) -> list[tuple[int, int]]:
    """Where `text` holds a card number, as (start, end) pairs."""
    spans = []
    for m in _DIGIT_RUN.finditer(text):
        run = m.group(0)
        groups = [(g.start(), g.end()) for g in re.finditer(r"\d+", run)]
        valid = []  # (digits, first group, last group) of every stretch that passes Luhn
        for i in range(len(groups)):
            digits = 0
            for j in range(i, len(groups)):
                digits += groups[j][1] - groups[j][0]
                if digits > 19:
                    break
                if digits >= 13 and luhn_ok(run[groups[i][0] : groups[j][1]]):
                    valid.append((digits, i, j))
        # Redact the union of overlapping windows. Keeping only one of two overlapping valid
        # windows would leave the rest of the other one, possibly most of a card, in clear.
        merged: list[list[int]] = []
        for _, i, j in sorted(valid, key=lambda v: v[1]):
            if merged and i <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], j)
            else:
                merged.append([i, j])
        spans += [(m.start() + groups[i][0], m.start() + groups[j][1]) for i, j in merged]
    return spans


def _redact_cards(text: str, found: list[str]) -> str:
    spans = _card_spans(text)
    found += ["credit_card"] * len(spans)
    return _with_placeholders(text, [(start, end, "credit_card") for start, end in spans])


def _with_placeholders(text: str, spans: Iterable[tuple[int, int, str]]) -> str:
    """`text` with each (start, end, kind) span, in order, replaced by the kind's placeholder."""
    out: list[str] = []
    pos = 0
    for start, end, kind in spans:
        out += [text[pos:start], f"[{kind.upper()}]"]
        pos = end
    return "".join(out) + text[pos:]


# What `redact_pii` looks for, in the order it looks: each in the text the ones before it
# leave, with their placeholders in it.
_PII_KINDS: tuple[tuple[str, Callable[[str], list[tuple[int, int]]]], ...] = (
    ("api_key", lambda text: [m.span() for m in _API_KEY.finditer(text)]),
    ("email", _email_spans),
    ("credit_card", _card_spans),
    ("phone", lambda text: [m.span() for m in _PHONE.finditer(text)]),
)


class _Reading(NamedTuple):
    """A way to read some original text: the text to look for PII in, and where each position
    in it lies in the original (`None` when the text is the original). A character that
    stands for several characters of the original (an escape, decoded) stands for all of
    them, so what is found around it can be replaced in the original as it was written."""

    text: str
    at: list[int] | None = None

    def span(self, start: int, end: int) -> tuple[int, int]:
        """Where `text[start:end]` lies in the original."""
        return (start, end) if self.at is None else (self.at[start], self.at[end])

    def _positions(self, start: int, end: int) -> Sequence[int]:
        return range(start, end) if self.at is None else self.at[start:end]

    def replace(self, edits: Iterable[tuple[int, int, str]]) -> _Reading:
        """This reading with each (start, end) span, in order, read as the text given for it."""
        parts: list[str] = []
        at: list[int] = []
        pos = 0
        for start, end, new in edits:
            parts += [self.text[pos:start], new]
            at += self._positions(pos, start)
            at += [self.span(start, end)[0]] * len(new)
            pos = end
        if not parts:
            return self
        parts.append(self.text[pos:])
        at += self._positions(pos, len(self.text) + 1)
        return _Reading("".join(parts), at)


def _pii_spans(text: str) -> list[tuple[int, int, str]]:
    """Where `redact_pii` puts a placeholder in `text`: (start, end, kind) for each."""
    spans: list[tuple[int, int, str]] = []
    reading = _Reading(text)
    for n, (kind, find) in enumerate(_PII_KINDS, 1):
        found = find(reading.text)
        if found:
            spans += [(*reading.span(start, end), kind) for start, end in found]
            if n < len(_PII_KINDS):
                reading = reading.replace((s, e, f"[{kind.upper()}]") for s, e in found)
    return spans


def _widen(
    start: int, end: int, escapes: list[tuple[int, int]], starts: list[int]
) -> tuple[int, int]:
    """(start, end) widened to the whole of any of `escapes` (sorted spans that do not overlap,
    `starts` their starts) that it starts or ends inside."""
    i = bisect_right(starts, start) - 1
    if i >= 0 and start < escapes[i][1]:
        start = escapes[i][0]
    i = bisect_left(starts, end) - 1
    if i >= 0 and end < escapes[i][1]:
        end = escapes[i][1]
    return start, end


def _redact_readings(
    text: str, readings: Iterable[_Reading], escapes: Iterable[list[tuple[int, int]]] = ()
) -> tuple[str, list[str]]:
    """`text` with each stretch of it that holds PII in any of `readings` replaced by a
    placeholder, and the kinds found. Stretches that overlap become one placeholder, of the
    kind of the longest of them.

    `escapes` are the spans of `text` that read as one character, for each reading that
    decodes any, a reading's own after those of the reading it was decoded from. A placeholder
    that would start or end inside one takes all of it, so no part of an escape is left
    behind to run into the placeholder: a reading that does not decode `\\101` finds a
    number that starts at its `1`.
    """
    # Most readings find the same stretches of `text`: each is widened only once.
    spans = {
        (*reading.span(start, end), kind)
        for reading in readings
        for start, end, kind in _pii_spans(reading.text)
    }
    if not spans:
        return text, []
    for level in escapes:
        starts = [start for start, _ in level]
        spans = {(*_widen(start, end, level, starts), kind) for start, end, kind in spans}
    merged: list[list[Any]] = []  # [start, end, kind, length of the stretch the kind is from]
    for start, end, kind in sorted(spans, key=lambda span: (span[0], -span[1])):
        if merged and start < merged[-1][1]:
            last = merged[-1]
            if end - start > last[3]:
                last[2:] = [kind, end - start]
            last[1] = max(last[1], end)
        else:
            merged.append([start, end, kind, end - start])
    order = [kind for kind, _ in _PII_KINDS]
    found = [kind for _, _, kind, _ in sorted(merged, key=lambda m: (order.index(m[2]), m[0]))]
    return _with_placeholders(text, (m[:3] for m in merged)), found


def redact_pii(text: str) -> tuple[str, list[str]]:
    """Replace PII with typed placeholders. Returns (redacted text, list of PII kinds found).

    PII written with HTML character references (`jane&#64;example.com`, `&commat;`) is found
    in the text read with them decoded, again for references written with references
    (`&amp;#64;`), and replaced as it was written: every other reference stays as it is.
    Text that still decodes after more levels than any real text needs is withheld whole:
    `TOO_ENCODED_TO_REDACT`, found as `WITHHELD`.
    """
    levels = _decode_levels(text, _reference_edits)
    if levels is None:
        return TOO_ENCODED_TO_REDACT, [WITHHELD]
    return _redact_readings(text, *levels)


# How many times text is decoded in turn: references written with references (`&amp;#64;`),
# escapes and references written with each other, quoting inside quoting. Each level of
# quoting doubles the backslashes, so this is past what any real text holds, and the time
# decoding takes stays bounded however deep the text nests.
_MAX_DECODE_LEVELS = 16


# How many more readings are taken when escapes and references can be decoded in more than
# one order, and again for references decoded after escapes are read as breaks. Each is a
# pass over the text, so this bounds the time such text takes.
_MAX_ORDER_READINGS = 16

# What stands in for text that still decodes when either bound above is reached. What the
# next reading would show is not known, so none of the text leaves: what the readings taken
# so far show is not enough to pass the rest on.
TOO_ENCODED_TO_REDACT = "[WITHHELD: encoded too many times to redact]"
# The kind `redact_pii` reports for it.
WITHHELD = "withheld"


def _decode_levels(
    text: str,
    edits_of: Callable[[str], list[tuple[int, int, str]]],
    orders: Sequence[Callable[[str], list[tuple[int, int, str]]]] = (),
) -> tuple[list[_Reading], list[list[tuple[int, int]]]] | None:
    """`text` as it is, then with what `edits_of` finds in it decoded, then that decoded in
    turn, while anything decodes; and for each reading after the first the spans of `text`
    it decoded. None when that takes more than `_MAX_DECODE_LEVELS` levels.

    `orders` are decoders that each do part of what `edits_of` does. What one of them leaves
    as written can change what another finds: `&#411\\u0031` holds the reference `&#411`
    only until the escape after it is decoded into one more digit. So every reading is also
    decoded by each of them alone, the nearest to `text` first, and each text that gives
    which no reading has yet is one more reading, up to `_MAX_ORDER_READINGS` of them: None
    when there are more.
    """
    readings = [_Reading(text)]
    decoded: list[list[tuple[int, int]]] = []
    seen = {text}

    def decode(reading: _Reading, decoder: Callable[[str], list[tuple[int, int, str]]]) -> bool:
        edits = decoder(reading.text)
        if not edits:
            return False
        new = reading.replace(edits)
        if new.text in seen:
            return False
        seen.add(new.text)
        decoded.append([reading.span(start, end) for start, end, _ in edits])
        readings.append(new)
        return True

    while decode(readings[-1], edits_of):
        if len(readings) > _MAX_DECODE_LEVELS + 1:
            return None
    limit = len(readings) + _MAX_ORDER_READINGS
    n = 0
    while orders and n < len(readings):
        for decoder in orders:
            if decode(readings[n], decoder) and len(readings) > limit:
                return None
        n += 1
    return readings, decoded


# A character reference as HTML writes one: a code in decimal or hex, or a name. The ";" can
# be left off, as browsers allow.
_CHAR_REF = re.compile(
    r"&(?:#(?:(?P<dec>[0-9]+)|[xX](?P<hex>[0-9a-fA-F]+));?|[A-Za-z][A-Za-z0-9]{1,31};?)"
)


def _reference_edit(m: re.Match[str]) -> tuple[int, int, str] | None:
    """The span an HTML character reference takes and the character it stands for, or None if
    it stands for none. A name that is not one whole is read as the longest name at its
    start that HTML lets go without a ";" (`&eacutesmith` is `é` and then `smith`), as
    browsers read it."""
    code = m["dec"] or m["hex"]
    if code is not None:
        code = code.lstrip("0") or "0"
        if len(code) > 8:  # past the last character however it is written: none
            return None
        char = html.unescape(f"&#{'x' if m['hex'] else ''}{code};")
        return (*m.span(), char) if len(char) == 1 else None
    name = m.group()[1:]
    for end in range(len(name), 1, -1):
        char = html5.get(name[:end])
        if char is not None:
            return (m.start(), m.start() + 1 + end, char) if len(char) == 1 else None
    return None


def _reference_edits(text: str) -> list[tuple[int, int, str]]:
    """Each HTML character reference in `text` and the character it stands for."""
    if "&" not in text:
        return []
    return [edit for m in _CHAR_REF.finditer(text) if (edit := _reference_edit(m))]


# An escape as `repr` or JSON writes it: a line break, tab or other control character, or a
# character given by its code. Each ends in a letter or digit that would sit right in front
# of whatever follows it.
_ESCAPE = re.compile(r"\\(?:[nrtbfv0a]|x[0-9a-fA-F]{2}|u[0-9a-fA-F]{4}|U[0-9a-fA-F]{8})")
# The same, and a character given by its code in octal as C writes it (`\\101`), which also
# ends in a digit. A backslash and digits can as well be just that (`C:\\bin\\4111...`).
_ESCAPE_OR_OCTAL = re.compile(rf"\\[0-7]{{1,3}}|{_ESCAPE.pattern}")
# Every escape a quoted string can hold: a character named by a letter, one given by its
# code (in hex, in octal as C and Python write it, or in braces as JavaScript and Rust do),
# or a backslash, quote or slash written with a backslash in front.
_DECODE = re.compile(
    r"\\(?:(?P<named>[nrtbfva])|(?P<kept>[\\\"'/])|(?P<octal>[0-7]{1,3})"
    r"|x(?P<x>[0-9a-fA-F]{2})|u\{(?P<braced>[0-9a-fA-F]{1,6})\}"
    r"|u(?P<u>[0-9a-fA-F]{4})|U(?P<U>[0-9a-fA-F]{8}))"
)
_NAMED = dict(zip("nrtbfva", "\n\r\t\b\f\v\a", strict=True))
# What stands in for an escape where its character is not read: no pattern matches it, and it
# is not a letter, a digit or a space.
_SEPARATOR = "\0"


def _escape_edit(m: re.Match[str]) -> tuple[int, int, str] | None:
    """The span of an escape and the character it stands for, or None if it stands for none."""
    if m["named"]:
        return (*m.span(), _NAMED[m["named"]])
    if m["kept"]:
        return (*m.span(), m["kept"])
    code = int(m["octal"], 8) if m["octal"] else int(m["x"] or m["braced"] or m["u"] or m["U"], 16)
    if code > 0x10FFFF:
        return None
    # A backslash given by its code is a backslash like any other: with what follows it, it
    # can be an escape of the next level (`\\u005cu0040` is `\\u0040`, and then `@`).
    return (*m.span(), chr(code))


_ESCAPE_OR_REFERENCE = re.compile(f"{_DECODE.pattern}|{_CHAR_REF.pattern}")


def _escape_edits(text: str) -> list[tuple[int, int, str]]:
    """Each escape in `text` and the character it stands for."""
    if "\\" not in text:
        return []
    return [edit for m in _DECODE.finditer(text) if (edit := _escape_edit(m))]


def _escape_and_reference_edits(text: str) -> list[tuple[int, int, str]]:
    """Each escape and HTML character reference in `text` and the character it stands for."""
    if "\\" not in text and "&" not in text:
        return []
    return [
        edit
        for m in _ESCAPE_OR_REFERENCE.finditer(text)
        if (edit := _reference_edit(m) if m.group().startswith("&") else _escape_edit(m))
    ]


def redact_pii_escaped(text: str) -> str:
    """`redact_pii` for text that may quote a string the way `repr` or JSON writes it.

    There a line break is a backslash and the letter `n`, so PII at the start of a line has a
    letter right in front of it: the phone, card and key patterns do not match at all, and the
    email pattern takes the letter with it. The same goes for any other escape (`\\t`,
    `\\u2014`, `\\x0b`). So the text is read with each escape as a break that no pattern
    matches across. No pattern matches a backslash, so text without escapes comes out as
    `redact_pii` leaves it.

    PII can also be written with its own characters as escapes (`jane\\u0040example.com`),
    which no pattern reads. So the text is read again with every escape decoded. Quoted text
    can itself sit in a quoted string (JSON held in a JSON string), where every backslash is
    doubled, and text that is cut short does not say how many times it was quoted: the
    decoded text is read the same two ways in turn, as long as anything in it decodes.

    HTML character references are decoded along with the escapes, so either can be written
    with the other (`\\u0026#64;`, `&#92;u0040`), and the text is also read with only the
    escapes or only the references decoded, since one can change what the other is
    (`_decode_levels`). Each reading is searched with its escapes read as breaks, and again
    with the references decoded after that, since a reference can stand for the backslash
    of what is otherwise read as an escape (`&#92;nancy&#64;example.com`). It is searched
    once more with only the escapes written in the text as `repr` or JSON writes them read
    as breaks: an escape that is itself decoded from the text (`\\\\nancy@example.com` read
    once) can as well be a backslash and the first letter of an address, and a backslash
    and digits a path (`C:\\bin\\4111...`) as well as an octal escape. PII found in any
    of these readings is replaced in the text as it was written, so everything else keeps
    its escapes and references, at every level of quoting. Text that still decodes when the
    number of readings or levels runs out is withheld whole: `TOO_ENCODED_TO_REDACT`.
    """
    if "\\" not in text and "&" not in text:
        return redact_pii(text)[0]
    levels = _decode_levels(text, _escape_and_reference_edits, (_escape_edits, _reference_edits))
    if levels is None:
        return TOO_ENCODED_TO_REDACT
    readings, decoded = levels
    searched: list[_Reading] = []
    seen: set[str] = set()
    more = 0
    for reading in readings:
        part = reading.replace(
            (*m.span(), _SEPARATOR) for m in _ESCAPE_OR_OCTAL.finditer(reading.text)
        )
        while part.text not in seen:
            seen.add(part.text)
            searched.append(part)
            edits = _reference_edits(part.text)
            if not edits:
                break
            new = part.replace(edits)
            if new.text in seen:
                break
            more += 1
            if more > _MAX_ORDER_READINGS:
                return TOO_ENCODED_TO_REDACT
            decoded.append([part.span(start, end) for start, end, _ in edits])
            part = new
        written = reading.replace(
            (*m.span(), _SEPARATOR)
            for m in _ESCAPE.finditer(reading.text)
            if reading.at is None or reading.at[m.end()] - reading.at[m.start()] == len(m[0])
        )
        if written.text not in seen:
            seen.add(written.text)
            searched.append(written)
    return _redact_readings(text, searched, decoded)[0]


# What the redaction looks at in JSON text: a string (a key when a colon follows it), a
# number, and the brackets that open and close an object or a list. Outside its strings JSON
# holds no quote, so scanning a whole document that parses finds exactly these, in order.
_JSON_TOKEN = re.compile(
    r'(?P<string>"[^"\\]*(?:\\.[^"\\]*)*")(?=(?P<key>\s*:)?)'
    r"|(?P<number>-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)"
    r"|(?P<open>[{\[])|(?P<close>[}\]])",
    re.S,
)
_SURROGATE = re.compile("[\ud800-\udfff]")


def _json_number(literal: str) -> float | int:
    """The number a JSON literal writes. A float holds about 16 digits, so a longer card
    number written with a fraction or an exponent (`6892646632628853321.0`) would be checked
    as other digits than the text holds: a whole number long enough to be a card is read as
    the int it writes."""
    if literal.lstrip("-").isdigit():
        return int(literal)
    try:
        exact = Decimal(literal)
        if 10**12 <= exact.copy_abs() < 10**19 and exact == int(exact):
            return int(exact)
    except ArithmeticError:
        # An exponent too large for a Decimal (`1e99999999999999999999`): nowhere near the
        # size of a card number.
        pass
    return float(literal)


def _json_string(value: str) -> str:
    out = json.dumps(value, ensure_ascii=False)
    # Half of a surrogate pair, which the document spelled as an escape, cannot be encoded
    # by whatever stores the result: such a string keeps its escapes.
    return json.dumps(value) if _SURROGATE.search(out) else out


def redact_pii_json(text: str) -> str:
    """`redact_pii` for a string that may hold a JSON document, as a span attribute or a tool
    argument can.

    JSON is parsed and every string in it, keys included, is redacted as the text it stands
    for, so the result still parses; a string that itself holds JSON is handled the same way,
    and a number whose digits are a card number becomes the placeholder as a string.
    What changes is written back in place, so the rest of the text stays as it was: the
    other numbers as they were written (`1.50`, `1e999`), a key named twice, spacing and
    escapes. A key that redaction would make the same as another key of its object is
    numbered (`[EMAIL] (2)`), so a parser reading the result drops neither value.
    Anything else gets `redact_pii_escaped`: text that only looks like JSON (cut short, say),
    JSON with words in front of it, a `repr`. JSON nested too deeply to walk is replaced whole
    by `TOO_DEEP_TO_REDACT`, and so is JSON held in more than `MAX_STRING_DEPTH` strings, one
    inside the other. Text with nothing to redact comes back unchanged.
    """
    return _redact_json(text, 0)


# How many JSON strings, one inside the other, `redact_pii_json` reads JSON in. A string
# written back has every backslash and quote in it written with a backslash in front, so each
# string it is held in doubles them, while the text can spell them in a way that costs only a
# few characters more at each level (`\u005cu0022`). Quoted this many times, a quote takes
# 255 backslashes as JSON writes it, past anything real text holds; deeper, the result could
# grow to many times the size of the text.
MAX_STRING_DEPTH = 8


def _redact_json(text: str, strings: int) -> str:
    """`redact_pii_json` for text held in `strings` JSON strings, one inside the other."""
    if text.lstrip()[:1] not in ("{", "[", '"'):
        return redact_pii_escaped(text)
    try:
        json.loads(text)
    except RecursionError:
        # The strings in it cannot be reached, and its raw text may spell a character of
        # an address or a number as an escape no pattern reads: none of it leaves.
        return TOO_DEEP_TO_REDACT
    except ValueError:
        return redact_pii_escaped(text)
    if strings > MAX_STRING_DEPTH:
        return TOO_DEEP_TO_REDACT
    out: list[str] = []
    pos = 0
    # One entry per object or list the scan is inside: None for a list, and for an object
    # its keys as written so far (each with whether redaction changed it) and the last
    # number given to a key.
    inside: list[tuple[dict[str, bool], dict[str, int]] | None] = []
    for m in _JSON_TOKEN.finditer(text):
        token = m.group()
        new = None
        if m.group("open"):
            # The fixed depth limit, not the parser's, decides what is withheld, so the
            # outcome does not depend on how deep the caller's stack already is.
            if len(inside) >= MAX_REDACT_DEPTH:
                return TOO_DEEP_TO_REDACT
            inside.append(({}, {}) if token == "{" else None)
        elif m.group("close"):
            inside.pop()
        elif m.group("number"):
            clean = _redact_number(_json_number(token))
            if isinstance(clean, str):
                new = _json_string(clean)
        else:
            value = json.loads(token)
            clean = _redact_json(value, strings + 1)
            if m.group("key") is not None and inside and inside[-1] is not None:
                keys, taken = inside[-1]
                # Two keys that are the same only because one was redacted: the later one
                # is numbered. A key the document itself names twice stays as written.
                if clean in keys and (clean != value or keys[clean]):
                    n, base = taken.get(clean, 1), clean
                    while clean in keys:
                        n += 1
                        clean = f"{base} ({n})"
                    taken[base] = n
                keys[clean] = clean != value
            if clean != value:
                new = _json_string(clean)
        if new is not None:
            out += [text[pos : m.start()], new]
            pos = m.start() + len(token)
    return "".join(out) + text[pos:] if out else text


# How deep `redact_pii_values` follows nested lists, dicts and JSON held in strings. A fixed
# depth, well inside the interpreter's own limit, so the outcome does not depend on how deep
# the caller's stack already is.
MAX_REDACT_DEPTH = 100
# What stands in for a JSON document nested deeper than that.
TOO_DEEP_TO_REDACT = "[WITHHELD: nested too deeply to redact]"


def redact_pii_values(value: Any) -> Any:
    """`value` with PII redacted in every string it holds, at any depth of dicts and lists,
    and every number that is a card number replaced by the placeholder.

    Raises RecursionError for dicts and lists nested deeper than `MAX_REDACT_DEPTH`. A
    string never raises: one holding JSON that deep becomes `TOO_DEEP_TO_REDACT`.
    """
    return _redact_values(value, 0)


def _redact_number(value: int | float) -> int | float | str:
    """A number as it is, or the placeholder for what its digits spell.

    A card number written as a JSON number is the same digits as one written in a string,
    and in text that does not parse they are redacted either way. Only a whole number long
    enough to be a card is looked at, as the digits it would be written with.
    """
    if not 10**12 <= abs(value) < 10**19 or value != int(value):
        return value
    digits = str(int(value))
    clean = redact_pii(digits)[0]
    return value if clean == digits else clean


def _redact_values(value: Any, depth: int) -> Any:
    if isinstance(value, str):
        return redact_pii_json(value)
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return _redact_number(value)
    if depth >= MAX_REDACT_DEPTH:
        raise RecursionError("value nested too deeply to redact")
    if isinstance(value, (list, tuple)):
        return [_redact_values(v, depth + 1) for v in value]
    if isinstance(value, dict):
        out: dict[Any, Any] = {}
        taken: dict[str, int] = {}
        for k, v in value.items():
            # A key is a string after JSON is parsed, but a dict built in code can use a
            # number, which is the same digits a JSON key would quote.
            key = _redact_values(k, depth) if isinstance(k, (str, int, float)) else k
            if key in out:
                # Two keys that redact to the same text: the later one is numbered, so
                # neither value is dropped.
                n, base = taken.get(key, 1), key
                while key in out:
                    n += 1
                    key = f"{base} ({n})"
                taken[base] = n
            out[key] = _redact_values(v, depth + 1)
        return out
    return value


def check_pii(text: str, stage: GuardStage) -> tuple[str, GuardVerdict]:
    redacted, found = redact_pii(text)
    if found:
        kinds = ", ".join(sorted(set(found)))
        reason = TOO_ENCODED_TO_REDACT[1:-1] if found == [WITHHELD] else f"redacted {kinds}"
        return redacted, GuardVerdict(check="pii", stage=stage, status="warn", reason=reason)
    return text, GuardVerdict(check="pii", stage=stage, status="pass")


# --- output ------------------------------------------------------------------------


def check_canary(text: str, canary: str) -> GuardVerdict:
    if canary and canary in text:
        return GuardVerdict(
            check="prompt_leak",
            stage="output",
            status="block",
            reason="system prompt canary in output",
        )
    return GuardVerdict(check="prompt_leak", stage="output", status="pass")


def check_citations(answer: Answer, retrieved: list[RetrievedChunk]) -> tuple[Answer, GuardVerdict]:
    """Unknown ids or no citations block. A quote that does not appear in a valid chunk is
    removed with a warning: the citation itself still points at a retrieved chunk."""
    issues = citation_issues(answer, retrieved)
    hard = [i for i in issues if i.kind != "bad_quote"]
    if hard:
        return answer, GuardVerdict(
            check="citations",
            stage="output",
            status="block",
            reason="; ".join(i.message for i in hard),
        )
    if issues:
        # Per citation, not per chunk id: the same chunk can be cited twice, once with a good
        # quote and once with a bad one, and only the bad one goes.
        text_of = {r.chunk.id: r.chunk.text for r in retrieved}
        cleaned = answer.model_copy(
            update={
                "citations": [
                    c
                    if quote_in_chunk(c.quote, text_of[c.chunk_id.strip()])
                    else c.model_copy(update={"quote": ""})
                    for c in answer.citations
                ]
            }
        )
        return cleaned, GuardVerdict(
            check="citations",
            stage="output",
            status="warn",
            reason=f"removed {len(issues)} quote(s) not found verbatim in the cited chunk",
        )
    return answer, GuardVerdict(check="citations", stage="output", status="pass")


def check_support(
    answer: Answer, retrieved: list[RetrievedChunk], top_dense: float, min_dense: float
) -> GuardVerdict:
    """An answer needs retrieved context behind it; weak retrieval should end in a refusal."""
    if answer.refused:
        return GuardVerdict(
            check="grounding", stage="output", status="pass", reason="model refused"
        )
    if not retrieved:
        return GuardVerdict(
            check="grounding", stage="output", status="block", reason="no context retrieved"
        )
    if top_dense < min_dense:
        if _rests_on_lines_read(answer, retrieved):
            return GuardVerdict(
                check="grounding",
                stage="output",
                status="pass",
                reason="every citation is to lines read from a corpus file",
            )
        return GuardVerdict(
            check="grounding",
            stage="output",
            status="block",
            reason=f"best retrieval similarity {top_dense:.2f} below {min_dense:.2f}",
        )
    return GuardVerdict(check="grounding", stage="output", status="pass")


def _rests_on_lines_read(answer: Answer, retrieved: list[RetrievedChunk]) -> bool:
    """A file read (`Chunk.kind` "excerpt", made by the file tools) has no similarity score to
    hold to the floor: the model opened the file by name. An answer resting on reads alone
    stands when every citation points at an excerpt and at least one quote is found in the
    lines read. A weak index hit cited beside an excerpt still needs the floor."""
    by_id = {r.chunk.id: r.chunk for r in retrieved}
    cited = [by_id.get(c.chunk_id.strip()) for c in answer.citations]
    if not cited or any(c is None or c.kind != "excerpt" for c in cited):
        return False
    return any(
        c.quote.strip() and quote_in_chunk(c.quote, by_id[c.chunk_id.strip()].text)
        for c in answer.citations
    )


# --- tools -------------------------------------------------------------------------------
# A tool server's listing is text the model reads as instructions (the name, the description,
# and every string in the input and output schemas), and what a tool returns goes into the
# next prompt. Both are untrusted the way a retrieved chunk is, and both pass through the same
# scanner. Every verdict here names its tool in `subject`, which is what the policy withholds by.


def _tool_verdict(check: str, name: str, status: GuardStatus, what: str = "") -> GuardVerdict:
    reason = f"{name}: {what}" if what else name
    return GuardVerdict(check=check, stage="tool", status=status, reason=reason, subject=name)


def check_tool_name(name: str) -> GuardVerdict:
    """A tool name outside `[A-Za-z0-9_.-]`, or longer than 64 characters, is withheld: a name
    is shown to the model too, and anything else in one is room for text it should not get."""
    if TOOL_NAME.fullmatch(name):
        return _tool_verdict("tool_name", name, "pass")
    return GuardVerdict(
        check="tool_name",
        stage="tool",
        status="block",
        reason=f"{name[:80]!r}: name outside [A-Za-z0-9_.-]{{1,64}}",
        subject=name,
    )


def check_tool_description(tool: ToolManifest) -> GuardVerdict:
    """Scan everything a listed tool shows the model (`ToolManifest.texts()`: the name, the
    description, and every key and value in its schemas) for instructions aimed at the model.
    Nothing is skipped: a description quotes nothing, it instructs."""
    scan = scan_injection("\n".join(tool.texts()))
    labels = ", ".join(scan.labels)
    if scan.score >= 2:
        return _tool_verdict("tool_description", tool.name, "block", labels)
    if scan.score == 1:
        return _tool_verdict("tool_description", tool.name, "warn", labels)
    return _tool_verdict("tool_description", tool.name, "pass")


def check_tool_allowlist(name: str, allowed: Collection[str], server: str = "") -> GuardVerdict:
    """With a non-empty allow-list, a tool that is not on it is withheld whatever it says.
    `server` is the name the listing server is mounted under: a `server:tool` entry admits
    the tool from that server only, a bare `tool` entry from any. The block reason names the
    server, so a tool that is on the list for another server reads as what it is: listed, but
    not from here."""
    if allowed and not tool_entry_matches(allowed, name, server):
        what = "not on the allow-list"
        if server:
            what += f" for server {server!r}"
        return _tool_verdict("tool_allowlist", name, "block", what)
    return _tool_verdict("tool_allowlist", name, "pass")


def check_tool_output(
    name: str, text: str, trusted: Collection[str] = (), server: str = ""
) -> GuardVerdict:
    """Scan what a tool returned before the model reads it, all of it: a fenced or quoted span
    in a result reaches the model like the rest. A tool named in `trusted` (one that returns
    documentation, which quotes attacks as examples) gets the retrieved-chunk scan instead,
    with fenced code, inline code and quoted spans skipped. `server` is the name the tool's
    server is mounted under: a `server:tool` entry trusts that server's tool only, so a tool
    of the same name on another server is scanned in full; a bare `tool` entry trusts the
    name on any server."""
    scan = scan_injection(text, skip_code=tool_entry_matches(trusted, name, server))
    labels = ", ".join(scan.labels)
    if scan.score >= 2:
        return _tool_verdict("tool_output", name, "block", labels)
    if scan.score == 1:
        return _tool_verdict("tool_output", name, "warn", labels)
    return _tool_verdict("tool_output", name, "pass")
