"""Count model usage for the caller that started a unit of work, however the work ends.

Every engine run keeps its own `Usage`, which travels in the `EngineResult`; the screener has
no result object to put one on; and a job that fails part way returns nothing at all. A meter
opened with `meter()` sees all of it: every `RunState` created inside the scope hands over its
`Usage` (so counts added to it later, even from another thread, are included), and code that
keeps no `Usage` of its own reports one call at a time through `record()`. The web app charges
a session's token budget from the meter when the job ends, so a run that raised after three
model calls still pays for three model calls.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

from .schemas import Usage


class Meter:
    def __init__(self) -> None:
        self._direct = Usage()
        self._usages: list[Usage] = [self._direct]

    def track(self, usage: Usage) -> None:
        """Count this `Usage`, including whatever is added to it from now on."""
        self._usages.append(usage)

    def record(self, inp: int | None, out: int | None) -> None:
        """One model call that has no `Usage` to live on."""
        self._direct.llm_calls += 1
        self._direct.add_tokens(inp, out)

    @property
    def llm_calls(self) -> int:
        return sum(u.llm_calls for u in self._usages)

    @property
    def input_tokens(self) -> int:
        return sum(u.input_tokens or 0 for u in self._usages)

    @property
    def output_tokens(self) -> int:
        return sum(u.output_tokens or 0 for u in self._usages)


_current: ContextVar[Meter | None] = ContextVar("slop_meter", default=None)


@contextmanager
def meter(existing: Meter | None = None) -> Iterator[Meter]:
    """Open a metering scope for the current thread (and the tasks and context-copying pools it
    starts). The meter keeps its counts after the scope ends or its code raises."""
    m = existing or Meter()
    token = _current.set(m)
    try:
        yield m
    finally:
        _current.reset(token)


def track(usage: Usage) -> None:
    """Hand a run's `Usage` to the active meter, if there is one."""
    m = _current.get()
    if m is not None:
        m.track(usage)


def record(inp: int | None, out: int | None) -> None:
    """Report one model call's token counts to the active meter, if there is one."""
    m = _current.get()
    if m is not None:
        m.record(inp, out)
