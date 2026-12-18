"""The ledger fixture keeps every durable append, survives a torn line, and tallies duplicates,
lost and unexpected effects against a clean run."""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap

import pytest

from slop_academy.faults import killed
from slop_academy.ledger import Ledger, tally


def test_append_and_read_back(tmp_path):
    ledger = Ledger(tmp_path / "nested" / "ledger.jsonl")
    assert ledger.read() == ([], 0)
    ledger.append({"effect": "note:t1:0", "text": "first"})
    ledger.append({"effect": "note:t1:0", "text": "first"})  # no dedup: both are kept
    ledger.append({"effect": "note:t1:1"})
    assert [r["effect"] for r in ledger.records()] == ["note:t1:0", "note:t1:0", "note:t1:1"]
    ledger.clear()
    assert ledger.records() == []


def test_torn_and_non_object_lines_are_counted_not_raised(tmp_path):
    path = tmp_path / "ledger.jsonl"
    path.write_text('{"effect": "a"}\n[1, 2]\n\n{"effect": "b"}\n{"effe', encoding="utf-8")
    records, torn = Ledger(path).read()
    assert [r["effect"] for r in records] == ["a", "b"]
    assert torn == 2


@pytest.mark.slow  # runs a child process
def test_an_append_is_on_disk_when_it_returns_even_if_the_process_is_killed(tmp_path):
    path = tmp_path / "ledger.jsonl"
    child = textwrap.dedent(
        """
        import sys
        from slop_academy.faults import crash_point
        from slop_academy.ledger import Ledger
        Ledger(sys.argv[1]).append({"effect": "sent"})
        crash_point("after_effect")
        """
    )
    env = {**os.environ, "SLOP_CRASH_AT": "after_effect"}
    env.pop("SLOP_CRASH_TRACE", None)
    done = subprocess.run(
        [sys.executable, "-c", child, str(path)], env=env, capture_output=True, timeout=60
    )
    assert killed(done.returncode)
    assert Ledger(path).records() == [{"effect": "sent"}]


def test_tally_counts_duplicates_lost_and_unexpected():
    records = [{"effect": e} for e in ["a", "a", "a", "c", "x"]] + [{"other": 1}]
    t = tally(records, ["a", "b", "c", "c"], torn=1)
    assert t.duplicates == {"a": 2}
    assert t.lost == {"b": 1, "c": 1}
    assert t.unexpected == {"x": 1}
    assert t.unkeyed == 1
    assert not t.exactly_once
    assert t.row() == {
        "expected": 4,
        "recorded": 6,
        "duplicated": 2,
        "lost": 2,
        "unexpected": 1,
        "torn": 1,
        "unkeyed": 1,
    }


def test_tally_of_a_clean_run_is_exactly_once_and_keys_on_any_field():
    records = [{"key": "k1"}, {"key": "k2"}, {"key": "k2"}]
    t = tally(records, ["k1", "k2", "k2"], key="key")
    assert t.exactly_once
    assert t.row()["duplicated"] == t.row()["lost"] == 0
    assert not tally([], ["k1"]).exactly_once
