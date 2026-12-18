"""The web app's job queue and its SSE stream: cancellation while queued and while running,
crashes and predictable failures, history trimming, shutdown, progress capture from the log,
Last-Event-ID resume and keep-alives, and the API's error responses."""

from __future__ import annotations

import logging
import threading
import time

import pytest
from fastapi.testclient import TestClient

import test_web
from slop_academy.errors import ModelNotPulled, OllamaUnavailable, SlopError, StoreNotBuilt
from slop_academy.logs import LOGGER_NAME, get_logger, log_event
from slop_academy.web import app as web_app
from slop_academy.web.app import create_app
from slop_academy.web.jobs import FINAL, Job, JobCancelled, JobManager, _short, fix_command

# The fake-engine web client, shared with test_web.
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


# --- JobManager ------------------------------------------------------------------------------


def test_cooperative_cancel_between_steps(jobs):
    started = threading.Event()

    def long_job(job: Job):
        started.set()
        while True:
            job.check_cancelled()
            time.sleep(0.01)

    job = jobs.submit("compare", "long", long_job)
    started.wait(5)
    assert jobs.cancel(job.id) is job
    until(lambda: job.status in FINAL)
    assert job.status == "cancelled"
    assert [e["type"] for e in job.events].count("cancelling") == 1


def test_a_job_that_ignores_cancel_still_ends_cancelled(jobs):
    started, release = threading.Event(), threading.Event()

    def stubborn(job: Job):
        started.set()
        release.wait(5)
        return "finished anyway"

    job = jobs.submit("ask", "stubborn", stubborn)
    started.wait(5)
    jobs.cancel(job.id)
    assert job.cancelled and job.status == "running"
    release.set()
    until(lambda: job.status in FINAL)
    assert job.status == "cancelled" and job.result is None


def test_cancel_unknown_or_finished_jobs(jobs):
    assert jobs.cancel("nope") is None
    job = jobs.submit("ask", "quick", lambda j: 1)
    until(lambda: job.status == "done")
    assert jobs.cancel(job.id) is job and job.status == "done"


def test_a_crash_fails_one_job_and_the_worker_keeps_going(jobs, caplog):
    def crash(job):
        raise RuntimeError("boom")

    bad = jobs.submit("ask", "crash", crash)
    good = jobs.submit("ask", "after", lambda j: "ok")
    until(lambda: good.status in FINAL)
    assert bad.status == "failed" and bad.error == "unexpected error: RuntimeError: boom"
    assert bad.fix is None and good.result == "ok"
    assert bad.events[-1]["data"] == {"status": "failed", "error": bad.error, "fix": None}


def test_predictable_failures_carry_the_fix(jobs):
    def down(job):
        raise OllamaUnavailable("cannot reach Ollama")

    job = jobs.submit("ask", "down", down)
    until(lambda: job.status in FINAL)
    assert (job.status, job.error, job.fix) == ("failed", "cannot reach Ollama", "ollama serve")


def test_fix_command_prefers_the_hint():
    assert fix_command(ModelNotPulled("x", hint="run `make models-cpu`")) == "make models-cpu"
    assert fix_command(ModelNotPulled("x")) == "make models"
    assert fix_command(StoreNotBuilt("x")) == "./slop corpus fetch && ./slop ingest"
    assert fix_command(SlopError("x", hint="no command here")) is None


def test_old_finished_jobs_are_forgotten(jobs):
    jobs.keep = 2
    done = []
    for i in range(4):
        job = jobs.submit("ask", f"j{i}", lambda j: None)
        until(lambda job=job: job.status in FINAL)
        done.append(job)
    assert jobs.get(done[0].id) is None and jobs.get(done[1].id) is None
    assert jobs.get(done[3].id) is done[3]


def test_shutdown_cancels_waiting_and_running_jobs():
    jobs = JobManager(timeout_s=10)
    started = threading.Event()

    def long_job(job):
        started.set()
        while True:
            job.check_cancelled()
            time.sleep(0.01)

    ran = []
    running = jobs.submit("ask", "running", long_job)
    started.wait(5)
    waiting = jobs.submit("ask", "waiting", lambda j: ran.append(j.id))
    jobs.shutdown()
    until(lambda: running.status in FINAL)
    assert running.status == "cancelled"
    assert waiting.status == "cancelled"
    time.sleep(0.05)
    assert ran == []  # a job still waiting at shutdown never starts its work


def test_progress_events_come_from_the_structured_log(jobs, caplog):
    caplog.set_level(logging.INFO, logger=LOGGER_NAME)
    log = get_logger("engine")

    def noisy(job):
        log_event(log, "engine.step", step="retrieve", question="x" * 300, ids=list(range(20)))
        log_event(log, "not.forwarded", step="ignored")
        logging.getLogger("unrelated").warning("not a structured event")
        return "ok"

    job = jobs.submit("ask", "noisy", noisy)
    until(lambda: job.status in FINAL)
    progress = [e["data"] for e in job.events if e["type"] == "progress"]
    assert len(progress) == 1
    assert progress[0]["event"] == "engine.step" and progress[0]["step"] == "retrieve"
    assert len(progress[0]["question"]) == 160 and progress[0]["question"].endswith("...")
    assert progress[0]["ids"] == list(range(10))


def test_short_leaves_small_values_alone():
    assert _short("abc") == "abc" and _short(5) == 5
    assert _short(("a" * 200,)) == ["a" * 157 + "..."]


def test_events_after_returns_at_once_for_a_finished_job(jobs):
    job = jobs.submit("ask", "quick", lambda j: 1)
    until(lambda: job.status in FINAL)
    t0 = time.time()
    last = job.events[-1]["seq"]
    assert job.events_after(last, 5.0) == [] and time.time() - t0 < 1
    assert job.summary()["elapsed_s"] >= 0


def test_job_cancelled_raised_directly_is_a_cancel(jobs):
    def gives_up(job):
        raise JobCancelled()

    job = jobs.submit("ask", "gives up", gives_up)
    until(lambda: job.status in FINAL)
    assert job.status == "cancelled"


# --- SSE ---------------------------------------------------------------------------------------


def test_sse_resumes_after_last_event_id(client):
    job = client.post("/api/ask", json={"question": "How do I resume a graph?"}).json()
    done = wait(client, job["id"])
    assert done["status"] == "done"
    full = sse_events(client, job["id"])
    assert full[0][0] == "hello" and full[-1][0] == "status"

    with client.stream(
        "GET", f"/api/jobs/{job['id']}/events", headers={"Last-Event-ID": "1"}
    ) as res:
        body = "".join(res.iter_text())
    ids = [int(line[4:]) for line in body.splitlines() if line.startswith("id: ")]
    assert ids and min(ids) == 2

    with client.stream(
        "GET", f"/api/jobs/{job['id']}/events", headers={"Last-Event-ID": "garbage"}
    ) as res:
        body = "".join(res.iter_text())
    assert "id: 1\n" in body  # an unreadable id replays everything


def test_sse_sends_keep_alives_while_nothing_happens(client, monkeypatch):
    real = Job.events_after
    calls = {"n": 0}

    def first_quiet(self, seq, timeout):
        calls["n"] += 1
        if calls["n"] == 1:
            time.sleep(0.3)  # a quiet stretch longer than the keep-alive interval
            return []
        return real(self, seq, 0)

    job = client.post("/api/ask", json={"question": "How do I resume a graph?"}).json()
    wait(client, job["id"])
    monkeypatch.setattr(Job, "events_after", first_quiet)
    # FastAPI writes the keep-alive comment itself when the stream is idle this long.
    monkeypatch.setattr("fastapi.routing._PING_INTERVAL", 0.05)
    with client.stream("GET", f"/api/jobs/{job['id']}/events") as res:
        assert res.headers["content-type"].startswith("text/event-stream")
        assert res.headers["cache-control"] == "no-cache"
        body = "".join(res.iter_text())
    assert ": ping\n\n" in body and "event: status" in body


def test_unknown_jobs_are_404(client):
    assert client.get("/api/jobs/nope").status_code == 404
    assert client.get("/api/jobs/nope/events").status_code == 404
    assert client.post("/api/jobs/nope/cancel").status_code == 404


def test_status_while_a_job_runs_and_cancel_through_the_api(client, monkeypatch):
    gate = threading.Event()
    real = test_web.FakeEngine.answer

    def slow_answer(self, question):
        gate.wait(5)
        return real(self, question)

    monkeypatch.setattr(test_web.FakeEngine, "answer", slow_answer)
    first = client.post("/api/ask", json={"question": "How do I resume a graph?"}).json()
    second = client.post("/api/ask", json={"question": "What is RRF fusion?"}).json()
    until(lambda: client.get("/api/status").json()["busy"])
    status = client.get("/api/status").json()
    assert status["current"]["id"] == first["id"]
    assert [j["id"] for j in status["queued"]] == [second["id"]]
    assert "1 waiting" in client.get("/partials/status").text

    cancelled = client.post(f"/api/jobs/{second['id']}/cancel").json()
    assert cancelled["status"] == "cancelled"
    gate.set()
    assert wait(client, first["id"])["status"] == "done"


def test_compare_needs_an_engine(client):
    res = client.post("/api/compare", json={"question": "q?", "engines": ["nope"]})
    assert res.status_code == 422 and "pick at least one engine" in res.text


# --- error handlers and read-only endpoints ----------------------------------------------


@pytest.fixture
def raw_client(settings):
    """A client that returns 500 responses instead of re-raising server errors."""
    with TestClient(create_app(settings, JobManager()), raise_server_exceptions=False) as c:
        yield c


def test_predictable_errors_on_the_api_are_json_with_a_fix(raw_client, monkeypatch):
    def not_built(s):
        raise StoreNotBuilt("the vector store has not been built", hint="run `./slop ingest`")

    monkeypatch.setattr("slop_academy.services.list_eval_runs", not_built)
    res = raw_client.get("/api/evals")
    assert res.status_code == 503
    assert res.json() == {"error": "the vector store has not been built", "fix": "./slop ingest"}


def test_unexpected_errors_are_500_without_a_traceback(raw_client, monkeypatch):
    def broken(*a, **k):
        raise RuntimeError("secret internals")

    monkeypatch.setattr("slop_academy.services.list_eval_runs", broken)
    res = raw_client.get("/api/evals")
    assert res.status_code == 500
    assert res.json() == {"error": "unexpected error: RuntimeError", "fix": None}
    page = raw_client.get("/evals")
    assert page.status_code == 500
    assert "unexpected error: RuntimeError" in page.text and "secret internals" not in page.text
    assert "./slop doctor" in page.text


def test_read_only_endpoints(client, settings):
    assert client.get("/api/evals").json() == []
    assert client.get("/api/screener/sessions").json() == []
    assert client.get("/favicon.ico", follow_redirects=False).headers["location"] == (
        "/static/favicon.svg"
    )
    system = client.get("/api/system").json()
    assert system["vram"] is None and "cannot reach Ollama" in system["vram_error"]
    assert any(c["name"] == "ollama reachable" and not c["ok"] for c in system["checks"])


def test_eval_run_endpoint(client, settings, monkeypatch):
    monkeypatch.setattr(
        "slop_academy.services.load_eval_run", lambda s, name: ("eval", [{"label": "chain"}])
    )
    res = client.get("/api/evals/20260101-000000-chain-golden").json()
    assert res == {
        "name": "20260101-000000-chain-golden",
        "kind": "eval",
        "results": [{"label": "chain"}],
    }


def test_starting_a_session_twice_is_a_conflict(client, monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setattr(
        "slop_academy.screener.session.session_view",
        lambda s, sid: SimpleNamespace(started=True),
    )
    res = client.post("/api/screener/sessions/abc/start")
    assert res.status_code == 409 and "already has a question" in res.text


def test_doctor_does_not_open_the_store_while_a_job_holds_it(settings, monkeypatch):
    from types import SimpleNamespace

    from slop_academy.doctor import Check

    seen = {}

    def run_checks(s, check_store=True):
        seen["check_store"] = check_store
        return [Check("ollama reachable", True, "ok")]

    monkeypatch.setattr("slop_academy.doctor.run_checks", run_checks)
    busy = SimpleNamespace(current=SimpleNamespace(label="chain: what is RRF"))
    checks = web_app._doctor(settings, busy)
    assert seen == {"check_store": False}
    assert checks[-1].name == "vector store" and "chain: what is RRF" in checks[-1].detail
    web_app._doctor(settings, SimpleNamespace(current=None))
    assert seen == {"check_store": True}


def test_tracing_starts_with_the_app(settings, monkeypatch):
    import slop_academy.tracing as tracing

    calls = []
    monkeypatch.setattr(tracing, "configure_tracing", lambda s: calls.append("on"))
    monkeypatch.setattr(tracing, "shutdown_tracing", lambda: calls.append("off"))
    s = settings.model_copy(update={"tracing": "otlp"})
    with TestClient(create_app(s, JobManager())):
        assert calls == ["on"]
    assert calls == ["on", "off"]
