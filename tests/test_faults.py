"""Crash points kill the process outright at the named hit, trace every hit, and do nothing
when unset."""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap

import pytest

from slop_academy import faults

# A child that reaches three points, one of them twice, with a `finally` and a buffered write
# that a real kill must skip.
CHILD = textwrap.dedent(
    """
    import sys
    from slop_academy.faults import crash_point
    out = open(sys.argv[1], "a", encoding="utf-8")
    try:
        crash_point("start")
        for _ in range(2):
            crash_point("step")
        out.write("buffered\\n")
        crash_point("end")
        print("finished", flush=True)
    finally:
        print("cleanup", flush=True)
    """
)


def run_child(tmp_path, **env):
    full = {k: v for k, v in os.environ.items() if k not in (faults.CRASH_AT, faults.CRASH_TRACE)}
    full.update(env)
    return subprocess.run(
        [sys.executable, "-c", CHILD, str(tmp_path / "out.txt")],
        env=full,
        capture_output=True,
        text=True,
        timeout=60,
    )


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    monkeypatch.delenv(faults.CRASH_AT, raising=False)
    monkeypatch.delenv(faults.CRASH_TRACE, raising=False)
    faults.reset()
    yield
    faults.reset()


@pytest.mark.slow  # runs a child process
def test_unset_runs_to_the_end(tmp_path):
    done = run_child(tmp_path)
    assert done.returncode == 0, done.stderr
    assert done.stdout.split() == ["finished", "cleanup"]
    assert not faults.killed(done.returncode)


@pytest.mark.slow  # runs a child process
def test_a_named_point_kills_without_cleanup_or_flush(tmp_path):
    done = run_child(tmp_path, SLOP_CRASH_AT="end")
    assert faults.killed(done.returncode)
    assert done.stdout == ""  # neither the rest of the run nor the `finally` ran
    assert (tmp_path / "out.txt").read_text(encoding="utf-8") == ""  # the buffer was lost


@pytest.mark.slow  # runs a child process
def test_the_nth_hit_and_lists(tmp_path):
    trace = tmp_path / "trace.txt"
    done = run_child(tmp_path, SLOP_CRASH_AT="nowhere, step#2", SLOP_CRASH_TRACE=str(trace))
    assert faults.killed(done.returncode)
    assert faults.read_trace(trace) == ["start#1", "step#1", "step#2"]


@pytest.mark.slow  # runs a child process
def test_a_clean_traced_run_lists_every_kill_point(tmp_path):
    trace = tmp_path / "trace.txt"
    assert run_child(tmp_path, SLOP_CRASH_TRACE=str(trace)).returncode == 0
    points = faults.read_trace(trace)
    assert points == ["start#1", "step#1", "step#2", "end#1"]
    # each listed point, given back as SLOP_CRASH_AT, kills a run at exactly that point
    for i, point in enumerate(points):
        replay = tmp_path / f"replay-{i}.txt"
        done = run_child(tmp_path, SLOP_CRASH_AT=point, SLOP_CRASH_TRACE=str(replay))
        assert faults.killed(done.returncode), point
        assert faults.read_trace(replay) == points[: i + 1]


def test_in_process_counts_and_no_kill_when_unset(monkeypatch):
    faults.crash_point("a")
    faults.crash_point("a")
    faults.crash_point("b")
    assert faults.hits() == {"a": 2, "b": 1}
    monkeypatch.setenv(faults.CRASH_AT, "a#1")  # already past the first hit: no kill
    faults.crash_point("a")
    assert faults.hits()["a"] == 3
    faults.reset()
    assert faults.hits() == {}


def test_parse_crash_at():
    assert faults.parse_crash_at(None) == {}
    assert faults.parse_crash_at(" plan , record#3,") == {"plan": 1, "record": 3}


@pytest.mark.parametrize(
    "value, message",
    [("step#x", "whole number"), ("step#0", "from 1"), ("#2", "name"), ("a b", "name")],
)
def test_parse_crash_at_rejects_bad_values(value, message):
    with pytest.raises(ValueError, match=message):
        faults.parse_crash_at(value)


@pytest.mark.parametrize("name", ["", "a,b", "a#1", " a"])
def test_point_names_must_round_trip_through_the_variable(name):
    with pytest.raises(ValueError, match="crash point name"):
        faults.crash_point(name)


def test_read_trace_drops_a_torn_last_line(tmp_path):
    trace = tmp_path / "trace.txt"
    assert faults.read_trace(trace) == []
    trace.write_text("start#1\nstep#1\nste", encoding="utf-8")
    assert faults.read_trace(trace) == ["start#1", "step#1"]


def test_killed_reads_the_signal_return_code():
    assert faults.killed(-faults.KILL_SIGNAL)
    assert not faults.killed(0)
    assert not faults.killed(1)
    assert not faults.killed(None)
