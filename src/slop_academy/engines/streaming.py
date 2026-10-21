"""Pieces every engine's `stream()` shares: the answer tap that turns raw model output into
readable answer text, a streamer for LangChain structured output, and a bridge that drives a
framework's async event stream from synchronous code."""

from __future__ import annotations

import asyncio
import contextlib
import threading
from collections.abc import AsyncIterator, Generator, Iterator
from typing import TYPE_CHECKING, Any

from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import PydanticOutputParser

if TYPE_CHECKING:
    from langchain_core.runnables import Runnable
    from pydantic import BaseModel

    from .common import RunState

_ESCAPES = {'"': '"', "\\": "\\", "/": "/", "b": "\b", "f": "\f", "n": "\n", "r": "\r", "t": "\t"}


class AnswerTap:
    """Extracts the readable answer from model output as it streams in.

    Engines ask the model for a JSON `Answer`, so the raw tokens are JSON and the text worth
    showing is the `answer` string inside it. Feed every delta in; `feed` returns whatever answer
    text that delta completed, decoded, so a reader sees prose and never a half-written escape.
    The first non-blank character decides the mode: `{` (after an optional code fence) is JSON,
    and only the top-level "answer" value comes out; anything else is prose and passes through
    unchanged. Once the answer string closes nothing more comes out, so the citations and the
    `refused` flag never show up as text.
    """

    def __init__(self) -> None:
        self._mode: str | None = None  # undecided, then "json" or "prose"
        self._held = ""  # text buffered while the mode is undecided
        self._depth = 0
        self._in_string = False
        self._escape = ""  # the escape sequence being read, from its backslash
        self._role = ""  # what the open string is: "key", "answer" or "skip"
        self._key = ""
        self._last_key = ""
        self._expect_key = False  # at depth 1, the next string is a key
        self._high = ""  # a high surrogate waiting for its other half
        self.done = False  # the answer string has closed

    def feed(self, delta: str) -> str:
        if not delta or self.done:
            return ""
        if self._mode == "prose":
            return delta
        if self._mode is None:
            self._held += delta
            mode = _decide(self._held)
            if mode is None:
                return ""
            self._mode = mode
            delta, self._held = self._held, ""
            if mode == "prose":
                return delta
        return self._json(delta)

    def _json(self, delta: str) -> str:
        out: list[str] = []
        for ch in delta:
            if self.done:
                break
            if self._in_string:
                self._string_char(ch, out)
            elif ch == '"':
                self._in_string = True
                self._key = ""
                if self._depth == 1 and self._expect_key:
                    self._role = "key"
                elif self._depth == 1 and self._last_key == "answer":
                    self._role = "answer"
                else:
                    self._role = "skip"
            elif ch in "{[":
                self._depth += 1
                if self._depth == 1:
                    self._expect_key = True
            elif ch in "}]":
                self._depth -= 1
            elif ch == "," and self._depth == 1:
                self._expect_key, self._last_key = True, ""
            elif ch == ":" and self._depth == 1:
                self._expect_key = False
        return "".join(out)

    def _string_char(self, ch: str, out: list[str]) -> None:
        if self._escape:
            self._escape += ch
            decoded = _decode_escape(self._escape)
            if decoded is None:
                return  # still inside a \uXXXX sequence
            self._escape = ""
            self._emit(decoded, out)
        elif ch == "\\":
            self._escape = "\\"
        elif ch == '"':
            self._in_string = False
            if self._role == "answer":
                self.done = True
            elif self._role == "key":
                self._last_key = self._key
        else:
            self._emit(ch, out)

    def _emit(self, ch: str, out: list[str]) -> None:
        if self._role == "key":
            self._key += ch
            return
        if self._role != "answer":
            return
        if self._high:
            pair = self._high + ch
            self._high = ""
            if "\udc00" <= ch <= "\udfff":
                out.append(pair.encode("utf-16", "surrogatepass").decode("utf-16"))
                return
            out.append(pair[0])
        if "\ud800" <= ch <= "\udbff":
            self._high = ch  # an emoji escaped as a surrogate pair arrives in two halves
            return
        out.append(ch)


def _decide(text: str) -> str | None:
    """JSON or prose, from the start of the output; None while there is not enough to say."""
    stripped = text.lstrip()
    if not stripped:
        return None
    if stripped.startswith("`"):
        fence_end = stripped.find("\n")
        if fence_end < 0:
            return None if len(stripped) < 16 else "prose"
        return _decide(stripped[fence_end + 1 :])
    return "json" if stripped[0] == "{" else "prose"


def _decode_escape(seq: str) -> str | None:
    """The character a JSON escape stands for, or None while the sequence is incomplete."""
    if len(seq) < 2:
        return None
    kind = seq[1]
    if kind != "u":
        return _ESCAPES.get(kind, kind)
    if len(seq) < 6:
        return None
    try:
        return chr(int(seq[2:6], 16))
    except ValueError:
        return seq[2:6]


# --- LangChain structured output --------------------------------------------------------------


def stream_structured(
    run: RunState, runnable: Runnable, input: Any, schema: type[BaseModel]
) -> Generator[tuple[str, str], None, tuple[Any, BaseModel | None, Exception | None]]:
    """Stream a runnable whose model is bound to `format=<schema>`, yielding the answer text as
    it arrives, and return the `(raw, parsed, parsing_error)` triple that
    `with_structured_output(include_raw=True)` would have produced.

    That runnable cannot stream: its parser is wrapped in `with_fallbacks`, which has no
    streaming transform and buffers the whole model output. Binding the schema and parsing
    after the stream is the same model call with the parse moved to the end."""
    raw = None
    tap = AnswerTap()
    for chunk in runnable.stream(input):
        raw = chunk if raw is None else raw + chunk
        if isinstance(chunk.content, str) and (text := tap.feed(chunk.content)):
            yield run.token(text)
    if raw is None:
        return None, None, OutputParserException("the model returned nothing")
    return raw, *parse_structured(raw, schema)


def parse_structured(
    raw: Any, schema: type[BaseModel]
) -> tuple[BaseModel | None, Exception | None]:
    """Parse a model message into `schema`, keeping a parse error as data instead of raising."""
    try:
        return PydanticOutputParser(pydantic_object=schema).invoke(raw), None
    except OutputParserException as exc:
        return None, exc


# --- async frameworks from sync code -----------------------------------------------------------

_local = threading.local()


def event_loop() -> asyncio.AbstractEventLoop:
    """One event loop per thread, kept open between calls and installed as the thread's loop.

    HTTP clients pool their connections per loop, so a loop closed after every answer (what
    `asyncio.run` does) leaves the next call with dead connections; and installing it means a
    framework that runs its own coroutines in this thread shares it instead of making another.
    """
    loop = getattr(_local, "loop", None)
    if loop is None or loop.is_closed():
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        _local.loop = loop
    return loop


class _Failure:
    def __init__(self, exc: BaseException) -> None:
        self.exc = exc


def drive[T](events: AsyncIterator[T]) -> Iterator[T]:
    """Consume an async iterator from synchronous code, one item at a time.

    The iterator runs in a single task on the thread's loop and hands each item over a
    one-slot queue, so it is never more than one item ahead of the caller. One task matters:
    the frameworks attach and detach OpenTelemetry context around their spans, and those
    tokens cannot cross task boundaries, so advancing the iterator with a fresh
    `run_until_complete(__anext__())` per item would reset them in the wrong context. A
    caller that stops early (a cancelled job) cancels the task, which is where the frameworks
    cancel their run. Must be called from a thread with no running event loop, as `run_sync`
    and `asyncio.run` must.
    """
    loop = event_loop()
    queue: asyncio.Queue[Any] = asyncio.Queue(maxsize=1)
    end = object()

    async def pump() -> None:
        try:
            async for item in events:
                await queue.put(item)
        except asyncio.CancelledError:
            raise
        except BaseException as exc:  # re-raised in the caller, with its type intact
            await queue.put(_Failure(exc))
            return
        await queue.put(end)

    task = loop.create_task(pump())
    try:
        while True:
            item = loop.run_until_complete(queue.get())
            if item is end:
                return
            if isinstance(item, _Failure):
                raise item.exc
            yield item
    finally:
        if not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                loop.run_until_complete(task)
        aclose = getattr(events, "aclose", None)
        if aclose is not None:
            loop.run_until_complete(aclose())
