"""Crash injection: kill the process at a named point, the way a real crash does.

`crash_point(name)` does nothing unless `SLOP_CRASH_AT` names that point. When it does, the
process sends itself SIGKILL: no `finally` block runs, no `atexit` hook, no buffered file is
flushed, and no checkpointer gets a last chance to save. That is the crash a durable agent has
to survive (the kernel's OOM killer, a pulled plug, an evicted pod), and it is not what an
exception or Ctrl-C does: those unwind the stack and run every cleanup on the way out, so a
test that raises instead of killing proves less than it seems to.

`SLOP_CRASH_AT` is a comma-separated list of points. `name` kills the first time the point is
reached, `name#3` the third time (the third pass through a loop, the third tool call). Counts
are per process: a resumed run counts from one again, so a point that kills the first run
kills the resume too unless the driver clears the variable for it.

`SLOP_CRASH_TRACE` names a file that every point reached is appended to, one `name#n` line
each, written and synced before a kill. A clean run with the trace on lists every kill point
in order, in the form `SLOP_CRASH_AT` takes (`read_trace()` reads it back); a killed run and
its resume appending to the same file show what ran twice.

Both variables are read from the environment only (not `.env` or `slop.toml`), on every call,
so a driver sets them per child process. Lab 15's second part places the points and drives a
kill-and-resume loop over them.
"""

from __future__ import annotations

import os
import signal
from collections import Counter
from pathlib import Path

# Read with literal names below, so a search for the variables finds where they are read.
CRASH_AT = "SLOP_CRASH_AT"
CRASH_TRACE = "SLOP_CRASH_TRACE"

# Windows has no SIGKILL; os.kill() with SIGTERM there is TerminateProcess, just as abrupt.
KILL_SIGNAL = getattr(signal, "SIGKILL", signal.SIGTERM)

_hits: Counter[str] = Counter()


def _check_name(name: str) -> str:
    if not name or any(c in ",#" or c.isspace() for c in name):
        raise ValueError(f"crash point name {name!r}: use a non-empty name without , # or spaces")
    return name


def parse_crash_at(value: str | None) -> dict[str, int]:
    """`"plan, record#3"` -> `{"plan": 1, "record": 3}`: the hit of each point that kills."""
    targets: dict[str, int] = {}
    for item in (value or "").split(","):
        item = item.strip()
        if not item:
            continue
        name, sep, count = item.partition("#")
        name = _check_name(name.strip())
        try:
            n = int(count) if sep else 1
        except ValueError:
            raise ValueError(f"{CRASH_AT}: {item!r} needs a whole number after #") from None
        if n < 1:
            raise ValueError(f"{CRASH_AT}: {item!r} counts hits from 1")
        targets[name] = n
    return targets


def crash_point(name: str) -> None:
    """Count a hit of `name`, trace it if tracing is on, and kill the process if it is the
    hit `SLOP_CRASH_AT` names."""
    _hits[_check_name(name)] += 1
    n = _hits[name]
    trace = os.environ.get("SLOP_CRASH_TRACE")
    if trace:
        with open(trace, "a", encoding="utf-8") as f:
            f.write(f"{name}#{n}\n")
            f.flush()
            os.fsync(f.fileno())
    if parse_crash_at(os.environ.get("SLOP_CRASH_AT")).get(name) == n:
        os.kill(os.getpid(), KILL_SIGNAL)


def hits() -> dict[str, int]:
    """How many times each point has been reached in this process."""
    return dict(_hits)


def reset() -> None:
    """Forget the hit counts (for a test that drives several runs in one process)."""
    _hits.clear()


def read_trace(path: str | Path) -> list[str]:
    """The points a traced run reached, in order, as `name#n` (a value `SLOP_CRASH_AT` takes).

    A missing file reads as no points; a torn last line from a kill mid-write is dropped."""
    p = Path(path)
    if not p.exists():
        return []
    text = p.read_text(encoding="utf-8")
    lines = text.splitlines()
    if lines and not text.endswith("\n"):
        lines.pop()
    return [line for line in lines if line]


def killed(returncode: int | None) -> bool:
    """Whether a child process's return code says it died of the crash signal."""
    return returncode == -KILL_SIGNAL
