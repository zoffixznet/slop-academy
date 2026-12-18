"""Lab 15 part 2's crash agent and driver (scripts/lab15_crash_*.py)."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from slop_academy.faults import killed, read_trace
from slop_academy.ledger import Ledger, tally

ROOT = Path(__file__).resolve().parents[1]
AGENT_PATH = ROOT / "scripts" / "lab15_crash_agent.py"
_spec = importlib.util.spec_from_file_location("lab15_crash_agent", AGENT_PATH)
agent = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = agent  # LangGraph resolves the State annotations through it
_spec.loader.exec_module(agent)


def test_parse_questions_strips_numbering_and_pads_to_three():
    assert agent.parse_questions("1. What is BM25?\n- Why fuse?\n", "retrieval") == [
        "What is BM25?",
        "Why fuse?",
        "What is one key idea of retrieval (part 3)?",
    ]
    assert len(agent.parse_questions("a\nb\nc\nd", "x")) == 3


def test_effect_key_is_the_same_when_a_replay_recomputes_it():
    assert agent.effect_key("t", "card", 2) == agent.effect_key("t", "card", 2) == "t:card:2"


@pytest.mark.parametrize(
    ("values", "next_", "tasks", "action"),
    [
        ({}, (), (), "start"),
        ({"topic": "x"}, ("answer",), (object(),), "resume"),
        # every task of the step saved its writes, the step's checkpoint did not get written
        ({"topic": "x"}, (), (object(),), "resume"),
        ({"topic": "x"}, (), (), "done"),
    ],
)
def test_thread_action(values, next_, tasks, action):
    state = SimpleNamespace(values=values, next=next_, tasks=tasks)
    assert agent.thread_action(state) == action


def test_receiver_refuses_a_key_it_holds(tmp_path):
    ledger = Ledger(tmp_path / "l.jsonl")
    assert agent.receive(ledger, {"effect": "card:1", "idempotency_key": "k"})
    assert not agent.receive(ledger, {"effect": "card:1", "idempotency_key": "k"})
    assert len(ledger.records()) == 1


@pytest.mark.parametrize("keys", ["receiver", "caller"])
def test_keyed_senders_deliver_each_card_once(tmp_path, keys):
    sender = agent.Sender(tmp_path, keys)
    assert sender.send(1, {"effect": "card:1"})
    assert not sender.send(1, {"effect": "card:1"})
    assert sender.send(2, {"effect": "card:2"})
    assert [r["effect"] for r in sender.ledger.records()] == ["card:1", "card:2"]


def test_uuid_keys_dedup_nothing(tmp_path):
    sender = agent.Sender(tmp_path, "uuid")
    assert sender.send(1, {"effect": "card:1"}) and sender.send(1, {"effect": "card:1"})
    assert len(sender.ledger.records()) == 2


def test_unknown_keys_choice_is_refused(tmp_path):
    with pytest.raises(ValueError):
        agent.Sender(tmp_path, "maybe")


def test_clean_fake_run_makes_three_effects_and_four_calls(tmp_path, monkeypatch):
    monkeypatch.delenv("SLOP_CRASH_AT", raising=False)
    monkeypatch.delenv("SLOP_CRASH_TRACE", raising=False)
    result = agent.run(tmp_path, "sync", "receiver", "fake", "retrieval")
    assert result["action"] == "start" and result["filed"] == [1, 2, 3]
    assert [r["effect"] for r in Ledger(tmp_path / "ledger.jsonl").records()] == [
        "card:1",
        "card:2",
        "card:3",
    ]
    again = agent.run(tmp_path, "sync", "receiver", "fake", "retrieval")
    assert again["action"] == "done"
    assert len(Ledger(tmp_path / "ledger.jsonl").records()) == 3


def _child(directory: Path, keys: str, crash_at: str | None = None):
    env = {k: v for k, v in os.environ.items() if not k.startswith("SLOP_CRASH_")}
    env["SLOP_CRASH_TRACE"] = str(directory / "trace")
    if crash_at:
        env["SLOP_CRASH_AT"] = crash_at
    cmd = [sys.executable, str(AGENT_PATH), str(directory), "--mode", "sync", "--keys", keys]
    return subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=120)


@pytest.mark.slow
@pytest.mark.parametrize(
    ("keys", "point", "duplicated", "lost"),
    [
        ("none", "file_card:effect#2", 1, 0),  # effect done, step not recorded: sent again
        ("receiver", "file_card:effect#2", 0, 0),  # the receiver refuses the replayed key
        ("caller", "file_card:marked#2", 0, 1),  # marked sent before sending: never sent
    ],
)
def test_kill_and_resume_under_sync(tmp_path, keys, point, duplicated, lost):
    first = _child(tmp_path, keys, crash_at=point)
    assert killed(first.returncode), first.stderr
    resume = _child(tmp_path, keys)
    assert resume.returncode == 0, resume.stderr
    assert json.loads(resume.stdout)["action"] == "resume"
    records, torn = Ledger(tmp_path / "ledger.jsonl").read()
    row = tally(records, ["card:1", "card:2", "card:3"], torn=torn).row()
    assert (row["duplicated"], row["lost"]) == (duplicated, lost)
    # the killed node ran again on resume: its start shows up twice in the trace
    node = point.split(":")[0]
    assert read_trace(tmp_path / "trace").count(f"{node}:start#1") == 2


_dspec = importlib.util.spec_from_file_location(
    "lab15_crash_driver", ROOT / "scripts" / "lab15_crash_driver.py"
)
driver = importlib.util.module_from_spec(_dspec)
_dspec.loader.exec_module(driver)


def test_driver_refuses_an_out_directory_holding_an_earlier_sweep(tmp_path, monkeypatch, capsys):
    def no_runs(*args):
        raise AssertionError("the driver started a sweep over an earlier one")

    monkeypatch.setattr(driver, "clean_reference", no_runs)
    (tmp_path / "runs" / "none" / "clean").mkdir(parents=True)
    with pytest.raises(SystemExit) as stop:
        driver.main([str(tmp_path)])
    assert stop.value.code == 2
    assert "earlier sweep" in capsys.readouterr().err


def test_driver_takes_the_keys_variants_in_turn():
    refs = {"none": {"points": ["a#1", "b#1"]}, "receiver": {"points": ["a#1", "b#1"]}}
    jobs = driver.job_order(["none", "receiver"], ["sync", "async"], refs, 2)
    assert [job[0] for job in jobs] == ["none", "receiver"] * 6
    assert jobs[:2] == [("none", "sync", "a#1", 0), ("receiver", "sync", "a#1", 0)]
    assert sorted(jobs) == sorted(
        (keys, mode, point, rep)
        for keys in refs
        for mode in ("sync", "async")
        for point in refs[keys]["points"]
        for rep in range(2 if mode == "async" else 1)
    )
