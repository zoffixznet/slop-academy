"""A side-effect fixture: an append-only ledger file standing in for an external system.

An agent's tool call can change something outside the process: a payment, an email, a ticket,
a row in someone else's database. A crash test needs such an effect it can count afterwards.
`Ledger.append()` writes one JSON line and syncs it to disk before it returns, so once the call
returns the effect has happened, whatever the process does next, like a request the remote
system has acknowledged. A kill between that return and the checkpoint that records the step
is the window in which a resumed run repeats the effect; a kill before it is one in which the
effect may never happen at all.

The ledger keeps every append. It does not deduplicate by an idempotency key, like a receiver
that has never heard of one: choosing a key that survives a replay, and deciding where the
duplicate check lives, is the exercise (lab 15, part 2). Records carry whatever fields the
caller gives them. `tally()` compares the effects recorded against the effects one clean run
makes and counts the duplicates, the lost and the unexpected.
"""

from __future__ import annotations

import json
import os
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


class Ledger:
    """An append-only JSON-lines file. Every append is durable when it returns."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def append(self, record: Mapping[str, Any]) -> None:
        line = (json.dumps(dict(record), sort_keys=True) + "\n").encode("utf-8")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # One write() on an O_APPEND descriptor: concurrent writers do not interleave lines.
        fd = os.open(self.path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
        try:
            os.write(fd, line)
            os.fsync(fd)
        finally:
            os.close(fd)

    def read(self) -> tuple[list[dict[str, Any]], int]:
        """The records, and how many lines were torn (cut off by a kill mid-write) or not
        JSON objects. A missing file is an empty ledger."""
        if not self.path.exists():
            return [], 0
        records: list[dict[str, Any]] = []
        torn = 0
        for line in self.path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                torn += 1
                continue
            if isinstance(record, dict):
                records.append(record)
            else:
                torn += 1
        return records, torn

    def records(self) -> list[dict[str, Any]]:
        return self.read()[0]

    def clear(self) -> None:
        self.path.unlink(missing_ok=True)


@dataclass(frozen=True)
class Tally:
    """Recorded effects against expected ones. Each mapping is effect -> count."""

    expected: int
    recorded: int
    duplicates: dict[str, int] = field(default_factory=dict)  # extra copies of expected effects
    lost: dict[str, int] = field(default_factory=dict)  # expected effects missing
    unexpected: dict[str, int] = field(default_factory=dict)  # effects a clean run never makes
    torn: int = 0
    unkeyed: int = 0  # records without the field the tally keys on

    @property
    def exactly_once(self) -> bool:
        return not (self.duplicates or self.lost or self.unexpected or self.torn or self.unkeyed)

    def row(self) -> dict[str, int]:
        """Counts for one line of a results table."""
        return {
            "expected": self.expected,
            "recorded": self.recorded,
            "duplicated": sum(self.duplicates.values()),
            "lost": sum(self.lost.values()),
            "unexpected": sum(self.unexpected.values()),
            "torn": self.torn,
            "unkeyed": self.unkeyed,
        }


def tally(
    records: Iterable[Mapping[str, Any]],
    expected: Iterable[str],
    *,
    key: str = "effect",
    torn: int = 0,
) -> Tally:
    """Compare `records` (keyed by their `key` field) with the effects a clean run makes.

    `expected` is a list, not a set: an effect a clean run makes twice is expected twice."""
    want = Counter(expected)
    got: Counter[str] = Counter()
    unkeyed = 0
    for record in records:
        value = record.get(key)
        if value is None:
            unkeyed += 1
        else:
            got[str(value)] += 1
    return Tally(
        expected=sum(want.values()),
        recorded=sum(got.values()) + unkeyed,
        duplicates={k: got[k] - n for k, n in want.items() if got[k] > n},
        lost={k: n - got[k] for k, n in want.items() if got[k] < n},
        unexpected={k: n for k, n in got.items() if k not in want},
        torn=torn,
        unkeyed=unkeyed,
    )
