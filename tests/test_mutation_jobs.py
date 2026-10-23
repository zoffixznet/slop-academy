"""The web job queue, written against the mutants `make mutate` found alive in `web/jobs.py`:
the summary a page polls, queue positions and the events that report them, timeouts, the
worker thread's lifecycle, and the boundaries of event trimming. Threads and fakes only."""

from __future__ import annotations

import logging
import threading
import time

from slop_academy.logs import LOGGER_NAME
from slop_academy.web.jobs import FINAL, Job, JobManager, _Capture, _short
from test_web_jobs import jobs, until

__all__ = ["jobs"]  # fixture shared with test_web_jobs


def _blocker(manager: JobManager, label: str = "first"):
    started, release = threading.Event(), threading.Event()

    def run(job: Job):
        started.set()
        release.wait(5)
        return "ok"

    job = manager.submit("ask", label, run)
    started.wait(5)
    return job, release


def test_summary_reports_every_field_and_the_elapsed_time():
    job = Job(kind="ask", label="what is RAG?", fn=lambda j: None)
    job.created, job.started, job.finished = 100.0, 101.0, 103.26
    job.error, job.fix = "boom", "ollama serve"
    assert job.summary() == {
        "id": job.id,
        "kind": "ask",
        "label": "what is RAG?",
        "status": "queued",
        "error": "boom",
        "fix": "ollama serve",
        "elapsed_s": 2.3,
    }
    job.started = None  # never started: counted from creation
    assert job.summary()["elapsed_s"] == 3.3


def test_waiting_jobs_know_their_position_and_what_they_wait_for(jobs):
    first, release = _blocker(jobs)
    second = jobs.submit("ask", "second", lambda j: 2)
    third = jobs.submit("compare", "third", lambda j: 3)
    assert second.events[0] == {
        "seq": 1,
        "type": "queued",
        "data": {"position": 1, "behind": "first"},
    }
    assert third.events[0]["data"] == {"position": 2, "behind": "first"}
    assert [j.label for j in jobs.queued()] == ["second", "third"]
    assert jobs.position(first) == 0  # running
    assert jobs.current is first
    release.set()
    until(lambda: third.status in FINAL)
    assert jobs.position(third) == 0  # finished
    assert jobs.current is None
    assert [e["type"] for e in first.events] == ["running", "status"]
    assert first.events[0] == {"seq": 1, "type": "running", "data": {}}
    assert first.started is not None and first.finished >= first.started
    assert (first.kind, first.label) == ("ask", "first")


def test_a_job_cancelled_while_waiting_does_not_stop_the_ones_behind_it(jobs):
    _first, release = _blocker(jobs)
    skipped = jobs.submit("ask", "skipped", lambda j: "never")
    after = jobs.submit("ask", "after", lambda j: "ran")
    jobs.cancel(skipped.id)
    assert jobs.position(after) == 1  # behind the running job only
    release.set()
    until(lambda: after.status in FINAL)
    assert (skipped.status, skipped.result) == ("cancelled", None)
    assert after.result == "ran"


def test_a_job_that_runs_too_long_times_out_with_a_reason():
    manager = JobManager(timeout_s=0.3)
    try:
        job, release = _blocker(manager, "slow")
        timers = [t for t in threading.enumerate() if isinstance(t, threading.Timer)]
        assert timers and all(t.daemon for t in timers)
        worker = manager._worker
        assert worker is not None and worker.name == "slop-jobs" and worker.daemon
        until(lambda: job.status in FINAL)
        assert job.status == "timeout" and job.cancelled
        assert job.error == "gave up after 0s; the model may be overloaded"
        assert job.events[-1]["data"] == {"status": "timeout", "error": job.error, "fix": None}
        release.set()
        time.sleep(0.05)
        assert job.status == "timeout"  # finishing later does not change it
    finally:
        manager.shutdown()


def test_a_crash_is_logged_with_the_job_and_the_log_handler_is_removed(jobs, caplog):
    caplog.set_level(logging.INFO, logger=LOGGER_NAME)

    def crash(job):
        raise ValueError("bad")

    job = jobs.submit("compare", "crash", crash)
    until(lambda: job.status in FINAL)
    assert f"job {job.id} (compare) crashed" in [r.getMessage() for r in caplog.records]
    root = logging.getLogger(LOGGER_NAME)
    # removed right after the job's final status is set
    until(lambda: not [h for h in root.handlers if isinstance(h, _Capture)])


def test_shutdown_waits_for_the_worker_and_a_new_job_starts_a_new_one():
    manager = JobManager(timeout_s=10)

    def loop(job):
        while True:
            job.check_cancelled()
            time.sleep(0.01)

    running = manager.submit("ask", "loop", loop)
    until(lambda: running.status == "running")
    worker = manager._worker
    manager.shutdown(wait_s=0.5)
    assert worker is not None and not worker.is_alive()
    assert manager._worker is None
    again = manager.submit("ask", "again", lambda j: "ok")
    until(lambda: again.status in FINAL)
    assert again.result == "ok"
    manager.shutdown(wait_s=1)


def test_finished_jobs_beyond_the_limit_are_forgotten_oldest_first(jobs):
    jobs.keep = 2
    done = []
    for i in range(5):
        job = jobs.submit("ask", f"j{i}", lambda j: None)
        until(lambda job=job: job.status in FINAL)
        done.append(job)
    assert [jobs.get(j.id) for j in done] == [None, None, None, done[3], done[4]]


def test_events_after_waits_only_when_there_is_nothing_new(jobs):
    _job, release = _blocker(jobs)
    job = jobs.current
    last = job.events[-1]["seq"]
    t0 = time.monotonic()
    assert job.events_after(0, timeout=3) == job.events
    assert time.monotonic() - t0 < 1
    t0 = time.monotonic()
    assert job.events_after(last, timeout=0.3) == []
    assert time.monotonic() - t0 >= 0.25
    release.set()


def test_short_trims_strings_over_160_characters():
    assert _short("x" * 160) == "x" * 160
    assert _short("x" * 161) == "x" * 157 + "..."


def test_a_job_gets_ten_minutes_and_fifty_finished_jobs_are_kept_by_default():
    manager = JobManager()
    assert (manager.timeout_s, manager.keep) == (600.0, 50)
