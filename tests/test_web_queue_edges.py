"""Edge cases of the web app's job queue and its API: history trimming that must keep
unfinished jobs, a worker that is stopped and reused, a comparison cancelled between
engines, event streams resumed past their end, a screener session started for the first
time, and the System API's VRAM report."""

from __future__ import annotations

import threading
import time
from typing import ClassVar

import pytest

import test_web
from slop_academy.engines import base as engines_base
from slop_academy.web.jobs import FINAL, JobManager

client = test_web.client
sse_events = test_web.sse_events
wait = test_web.wait


def until(predicate, timeout=5.0):
    deadline = time.time() + timeout
    while not predicate():
        if time.time() > deadline:
            raise AssertionError("condition not reached")
        time.sleep(0.01)


@pytest.fixture
def jobs():
    manager = JobManager(timeout_s=10)
    yield manager
    manager.shutdown()


# --- the queue ------------------------------------------------------------------------------


def test_trimming_history_never_forgets_a_job_that_has_not_finished(jobs):
    jobs.keep = 1
    release = threading.Event()
    running = jobs.submit("ask", "slow", lambda j: release.wait(5))
    until(lambda: running.status == "running")
    queued = [jobs.submit("ask", f"q{i}", lambda j: None) for i in range(3)]
    # Far more jobs than `keep`, but none of them has finished: all stay visible.
    assert jobs.get(running.id) is running
    assert all(jobs.get(q.id) is q for q in queued)
    assert [j.id for j in jobs.queued()] == [q.id for q in queued]
    assert [jobs.position(q) for q in queued] == [1, 2, 3]
    queued_event = queued[0].events[0]
    assert queued_event["type"] == "queued"
    assert queued_event["data"] == {"position": 1, "behind": "slow"}
    release.set()
    until(lambda: all(q.status in FINAL for q in queued))
    assert jobs.position(queued[-1]) == 0


def test_a_job_submitted_right_after_a_stop_still_runs(jobs):
    # The stop sentinel is already in the queue when the job arrives: the worker must see
    # the job behind it and keep going instead of exiting with work left in the queue.
    jobs._queue.put(None)
    job = jobs.submit("ask", "late", lambda j: "ran")
    until(lambda: job.status in FINAL)
    assert job.status == "done" and job.result == "ran"
    again = jobs.submit("ask", "again", lambda j: "ran too")
    until(lambda: again.status in FINAL)
    assert again.result == "ran too"


def test_a_stopped_manager_starts_a_new_worker_when_used_again():
    manager = JobManager(timeout_s=10)
    first = manager.submit("ask", "one", lambda j: 1)
    until(lambda: first.status in FINAL)
    manager.shutdown(wait_s=2)
    until(lambda: manager._worker is None)
    second = manager.submit("ask", "two", lambda j: 2)
    until(lambda: second.status in FINAL)
    assert second.status == "done" and second.result == 2
    manager.shutdown(wait_s=2)


def test_shutdown_without_a_worker_is_harmless():
    manager = JobManager()
    manager.shutdown(wait_s=1)
    assert manager.current is None and manager.queued() == []


# --- the API --------------------------------------------------------------------------------


def test_a_comparison_cancelled_mid_run_stops_before_the_next_engine(client, monkeypatch):
    entered, release = threading.Event(), threading.Event()
    answered: list[str] = []

    class Blocking(test_web.FakeEngine):
        def answer(self, question):
            answered.append(self.name)
            entered.set()
            release.wait(5)
            return super().answer(question)

    monkeypatch.setattr(
        engines_base, "engine_class", lambda name: type("B", (Blocking,), {"name": name})
    )
    job = client.post(
        "/api/compare", json={"question": "How do I resume a graph?", "engines": ["chain", "adk"]}
    ).json()
    assert job["engines"] == ["chain", "adk"]
    assert entered.wait(5)
    res = client.post(f"/api/jobs/{job['id']}/cancel").json()
    assert res["status"] == "running"  # it only stops between engines
    release.set()
    done = wait(client, job["id"])
    assert done["status"] == "cancelled" and done["html"] is None
    assert answered == ["chain"], "the second engine never starts"
    events = sse_events(client, job["id"])
    kinds = [e for e, _ in events]
    assert kinds.count("column") == 1 and "cancelling" in kinds
    assert [d["engine"] for e, d in events if e == "engine"] == ["chain"]
    assert events[-1][0] == "status" and events[-1][1]["status"] == "cancelled"


def test_an_event_stream_resumed_past_its_end_sends_only_the_greeting(client):
    job = client.post("/api/ask", json={"question": "How do I resume a graph?"}).json()
    wait(client, job["id"])
    with client.stream(
        "GET", f"/api/jobs/{job['id']}/events", headers={"Last-Event-ID": "9999"}
    ) as res:
        body = "".join(res.iter_text())
    assert "event: hello" in body and "event: status" not in body
    assert "id: " not in body


def test_the_greeting_never_carries_the_result(client):
    job = client.post("/api/ask", json={"question": "How do I resume a graph?"}).json()
    wait(client, job["id"])
    hello = sse_events(client, job["id"])[0]
    assert hello[0] == "hello" and hello[1]["status"] == "done" and hello[1]["result"] is None
    final = client.get(f"/api/jobs/{job['id']}").json()
    assert final["result"]["status"] == "answered" and "<" in final["html"]


class FakeSession:
    calls: ClassVar[list[tuple]] = []

    def __init__(self, rt):
        self.rt = rt

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def pending(self, session_id):
        FakeSession.calls.append(("pending", session_id))
        return type("PendingPrompt", (), {})()

    def answer(self, session_id, text):
        FakeSession.calls.append(("answer", session_id, text))
        return type("SessionSummary", (), {})()


def test_a_session_without_a_question_yet_is_started_as_a_job(client, monkeypatch):
    from types import SimpleNamespace

    FakeSession.calls = []
    monkeypatch.setattr("slop_academy.screener.session.ScreenerSession", FakeSession)
    monkeypatch.setattr(
        "slop_academy.screener.session.session_view",
        lambda s, sid: SimpleNamespace(started=False, pending=object()),
    )
    res = client.post("/api/screener/sessions/abcdef0123/start")
    assert res.status_code == 202 and res.json()["session_id"] == "abcdef0123"
    done = wait(client, res.json()["job"]["id"])
    assert done["status"] == "done"
    assert done["result"] == {"session_id": "abcdef0123", "state": "PendingPrompt"}
    res = client.post("/api/screener/sessions/abcdef0123/answer", json={"text": "  my answer \n"})
    done = wait(client, res.json()["job"]["id"])
    assert done["result"]["state"] == "SessionSummary"
    assert FakeSession.calls == [
        ("pending", "abcdef0123"),
        ("answer", "abcdef0123", "my answer"),
    ]


def test_answering_a_session_that_is_not_waiting_is_a_conflict(client, monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setattr(
        "slop_academy.screener.session.session_view",
        lambda s, sid: SimpleNamespace(started=True, pending=None),
    )
    res = client.post("/api/screener/sessions/abc/answer", json={"text": "late"})
    assert res.status_code == 409 and "not waiting for an answer" in res.text


def test_system_api_reports_the_vram_estimate(client, monkeypatch):
    from slop_academy.vram import ModelEstimate, VramReport

    report = VramReport(
        budget_mb=5000,
        models=[
            ModelEstimate("chat:3b", "chat", 2000.4, 300.2, 500.0, 8192, loaded_mb=2700.0),
            ModelEstimate("embed:small", "embed", 600.0, 10.0, 100.0, 2048, error="not pulled"),
        ],
        other_loaded=[("someone-else:7b", 2600.0)],
    )
    monkeypatch.setattr("slop_academy.vram.collect", lambda s: report)
    body = client.get("/api/system").json()
    assert body["vram_error"] is None
    vram = body["vram"]
    assert vram["budget_mb"] == 5000 and vram["estimate_mb"] == 2801
    assert vram["loaded_mb"] == 5300
    assert [m["tag"] for m in vram["models"]] == ["chat:3b", "embed:small"]
    assert vram["models"][0]["estimate_mb"] == 2801
    assert vram["other_loaded"] == [["someone-else:7b", 2600.0]]
    assert any("over the 5000 MB budget" in p for p in vram["problems"])
    assert "embed:small: not pulled" in vram["problems"]
    assert body["checks"], "the doctor checks are listed alongside"


def test_system_api_with_ollama_down_has_no_vram_report(client):
    body = client.get("/api/system").json()
    assert body["vram"] is None and "cannot reach Ollama" in body["vram_error"]
