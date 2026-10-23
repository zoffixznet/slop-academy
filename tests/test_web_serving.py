"""How the web app sits on FastAPI, Starlette and uvicorn: blocking routes off the event loop,
the event stream's lifecycle (unknown jobs, disconnects, server shutdown), the job worker
across lifespans, and who owns tracing while the app runs."""

from __future__ import annotations

import contextlib
import threading
import time

import httpx
import pytest
import uvicorn
from fastapi.testclient import TestClient

from slop_academy import tracing
from slop_academy.web import app as web_app
from slop_academy.web.app import create_app
from slop_academy.web.jobs import FINAL, Job, JobManager


def until(cond, timeout=5.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if cond():
            return
        time.sleep(0.01)
    raise AssertionError("condition not met in time")


# --- routes -------------------------------------------------------------------------------


def test_a_slow_read_does_not_hold_up_the_event_loop(settings, monkeypatch):
    """Routes that read files are plain `def`, so FastAPI runs them in its thread pool and
    the loop keeps answering (job status polls, event streams) meanwhile."""
    entered, release = threading.Event(), threading.Event()

    def slow_runs(s):
        entered.set()
        release.wait(5)
        return []

    monkeypatch.setattr("slop_academy.services.list_eval_runs", slow_runs)
    with TestClient(create_app(settings, JobManager())) as client:
        slow = threading.Thread(target=client.get, args=("/api/evals",))
        slow.start()
        try:
            assert entered.wait(5)
            started = time.monotonic()
            res = client.get("/api/status")
            assert res.status_code == 200 and time.monotonic() - started < 2
        finally:
            release.set()
            slow.join(5)


def test_an_unknown_job_is_a_404_before_any_stream_starts(settings):
    with TestClient(create_app(settings, JobManager())) as client:
        res = client.get("/api/jobs/nope/events")
        assert res.status_code == 404
        assert res.headers["content-type"] == "application/json"
        assert res.json() == {"detail": "no such job"}


# --- the job worker across lifespans ----------------------------------------------------------


def test_the_worker_runs_jobs_submitted_after_a_shutdown():
    jobs = JobManager()
    jobs.shutdown()  # before any worker exists: nothing must be left behind for the next one
    first = jobs.submit("ask", "one", lambda job: 1)
    until(lambda: first.status in FINAL)
    jobs.shutdown(wait_s=5)
    second = jobs.submit("ask", "two", lambda job: 2)
    until(lambda: second.status in FINAL)
    assert (first.status, first.result, second.status, second.result) == ("done", 1, "done", 2)


def test_an_app_started_twice_still_runs_jobs(settings):
    app = create_app(settings, JobManager())
    with TestClient(app):
        pass
    with TestClient(app):
        job = app.state.jobs.submit("ask", "after a restart", lambda job: "ok")
        until(lambda: job.status in FINAL)
    assert job.status == "done" and job.result == "ok"


def test_shutdown_cancels_the_running_job_and_waits_for_it_briefly():
    jobs = JobManager()
    started = threading.Event()

    def polite(job: Job) -> str:
        started.set()
        while not job.cancelled:
            time.sleep(0.01)
        job.check_cancelled()
        return "unreachable"

    job = jobs.submit("ask", "polite", polite)
    assert started.wait(5)
    jobs.shutdown(wait_s=5)
    assert job.status == "cancelled"  # finished before shutdown returned
    assert jobs.queued() == []


# --- tracing ownership ------------------------------------------------------------------------


def test_the_app_leaves_tracing_alone_when_the_cli_set_it_up(settings, monkeypatch):
    calls = []
    monkeypatch.setattr(tracing, "enabled", lambda: True)
    monkeypatch.setattr(tracing, "configure_tracing", lambda s: calls.append("on"))
    monkeypatch.setattr(tracing, "shutdown_tracing", lambda: calls.append("off"))
    monkeypatch.setattr(tracing, "flush", lambda: calls.append("flush"))
    s = settings.model_copy(update={"tracing": "otlp"})
    with TestClient(create_app(s, JobManager())):
        assert calls == []
    assert calls == ["flush"]


# --- a real server over a unix socket -----------------------------------------------------------


@contextlib.contextmanager
def serving(app, sock: str, graceful_s: int):
    server = uvicorn.Server(
        uvicorn.Config(app, uds=sock, log_level="critical", timeout_graceful_shutdown=graceful_s)
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    until(lambda: server.started)
    try:
        yield server, thread
    finally:
        server.should_exit = True
        thread.join(10)


def http(sock: str) -> httpx.Client:
    return httpx.Client(
        transport=httpx.HTTPTransport(uds=sock), base_url="http://localhost", timeout=10
    )


@pytest.fixture
def sock(tmp_path):
    return str(tmp_path / "web.sock")


def blocked_job(jobs: JobManager) -> tuple[Job, threading.Event]:
    gate = threading.Event()
    job = jobs.submit("ask", "waits for the gate", lambda job: gate.wait(20))
    until(lambda: job.status == "running")
    return job, gate


def test_a_closed_event_stream_stops_waiting_for_the_job(settings, sock, monkeypatch):
    monkeypatch.setattr(web_app, "EVENT_WAIT_S", 0.05)
    monkeypatch.setattr(web_app, "SHUTDOWN_WAIT_S", 0.2)
    waits = {"n": 0}
    real = Job.events_after

    def counted(self, seq, timeout):
        waits["n"] += 1
        return real(self, seq, timeout)

    monkeypatch.setattr(Job, "events_after", counted)
    jobs = JobManager()
    job, gate = blocked_job(jobs)
    try:
        with serving(create_app(settings, jobs), sock, graceful_s=1), http(sock) as client:
            with client.stream("GET", f"/api/jobs/{job.id}/events") as res:
                assert res.headers["content-type"].startswith("text/event-stream")
                lines = res.iter_lines()
                assert next(lines) == "event: hello"
                until(lambda: waits["n"] > 3)
            # The client hung up: the stream's loop ends instead of polling the job forever.
            time.sleep(0.3)
            settled = waits["n"]
            time.sleep(0.3)
            assert waits["n"] == settled
    finally:
        gate.set()


def test_the_server_stops_with_a_stream_open_on_a_running_job(settings, sock, monkeypatch):
    monkeypatch.setattr(web_app, "SHUTDOWN_WAIT_S", 0.2)
    jobs = JobManager()
    job, gate = blocked_job(jobs)
    got: list[str] = []

    def listen(client):
        with (
            contextlib.suppress(httpx.HTTPError),
            client.stream("GET", f"/api/jobs/{job.id}/events") as res,
        ):
            got.extend(res.iter_lines())

    try:
        with serving(create_app(settings, jobs), sock, graceful_s=1) as (server, thread):
            client = http(sock)
            listener = threading.Thread(target=listen, args=(client,), daemon=True)
            listener.start()
            until(lambda: "event: hello" in got)
            started = time.monotonic()
            server.should_exit = True
            thread.join(10)
            assert not thread.is_alive()
            # Bounded by the graceful-shutdown limit, not by the job (still waiting on its gate)
            # nor by the stream's thread, which sat in a 5 s wait for job events.
            assert time.monotonic() - started < 3
            assert job.cancelled and not gate.is_set()
            client.close()
    finally:
        gate.set()
