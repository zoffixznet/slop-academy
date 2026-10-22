"""The job queue every piece of LLM work in the web app goes through.

One worker thread runs one job at a time. The app's models are sized to fit the VRAM budget
together only once: two browser tabs asking at the same time must not make the model server
load a second copy or run two generations side by side. Other jobs wait in the queue and can
see their position. Each job collects progress events (engine steps, retrieval, guard
verdicts) from the structured log while it runs, for the page to stream over SSE.
"""

from __future__ import annotations

import itertools
import logging
import queue
import re
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from ..errors import (
    ModelNotPulled,
    OllamaUnavailable,
    SlopError,
    StoreLocked,
    StoreMismatch,
    StoreNotBuilt,
)
from ..logs import LOGGER_NAME, get_logger

log = get_logger("web")

FINAL = ("done", "failed", "cancelled", "timeout")
# Log events forwarded to the page as progress.
PROGRESS_EVENTS = {
    "engine.step",
    "retrieval",
    "guard",
    "screener.pick_topic",
    "screener.retrieve",
    "screener.generate_question",
    "screener.grade",
    "screener.record",
}
_FIXES: list[tuple[type[SlopError], str]] = [
    (OllamaUnavailable, "ollama serve"),
    (ModelNotPulled, "make models"),
    (StoreNotBuilt, "slop corpus fetch && slop ingest"),
    (StoreMismatch, "slop ingest"),
    (StoreLocked, "slop doctor"),
]


def fix_command(exc: SlopError) -> str | None:
    """The command that fixes a predictable failure: from the error's hint, else by type."""
    found = re.findall(r"`([^`]+)`", exc.hint or "")
    if found:
        return found[0]
    for cls, command in _FIXES:
        if isinstance(exc, cls):
            return command
    return None


class JobCancelled(Exception):
    pass


@dataclass
class Job:
    kind: str
    label: str
    fn: Callable[[Job], Any]
    # Runs once when the work is over: after `fn` returned or raised, or at once for a job
    # cancelled while it was still queued. Not when a timeout is reported, since `fn` is still
    # running then; the hook waits for it to come back.
    on_end: Callable[[Job], None] | None = None
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    status: str = "queued"
    result: Any = None
    error: str | None = None
    fix: str | None = None
    created: float = field(default_factory=time.time)
    started: float | None = None
    finished: float | None = None
    events: list[dict] = field(default_factory=list)
    _cancel: threading.Event = field(default_factory=threading.Event, repr=False)
    _cond: threading.Condition = field(default_factory=threading.Condition, repr=False)
    _seq: itertools.count = field(default_factory=lambda: itertools.count(1), repr=False)

    # -- progress ---------------------------------------------------------------------------

    def emit(self, type_: str, **data: Any) -> None:
        with self._cond:
            self.events.append({"seq": next(self._seq), "type": type_, "data": data})
            self._cond.notify_all()

    def events_after(self, seq: int, timeout: float) -> list[dict]:
        """Events newer than `seq`, waiting up to `timeout` seconds for one to arrive."""
        with self._cond:
            if not any(e["seq"] > seq for e in self.events) and self.status not in FINAL:
                self._cond.wait(timeout)
            return [e for e in self.events if e["seq"] > seq]

    # -- cancellation ------------------------------------------------------------------------

    @property
    def cancelled(self) -> bool:
        return self._cancel.is_set()

    def check_cancelled(self) -> None:
        """Called by long jobs between steps (for example between engines in a comparison)."""
        if self._cancel.is_set():
            raise JobCancelled()

    def _finish(self, status: str, **fields: Any) -> None:
        with self._cond:
            if self.status in FINAL:
                return
            self.status = status
            self.finished = time.time()
            for k, v in fields.items():
                setattr(self, k, v)
            self.events.append(
                {
                    "seq": next(self._seq),
                    "type": "status",
                    "data": {"status": status, "error": self.error, "fix": self.fix},
                }
            )
            self._cond.notify_all()

    def _end(self) -> None:
        with self._cond:
            hook, self.on_end = self.on_end, None
        if hook is not None:
            hook(self)

    def summary(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "kind": self.kind,
            "label": self.label,
            "status": self.status,
            "error": self.error,
            "fix": self.fix,
            "elapsed_s": round((self.finished or time.time()) - (self.started or self.created), 1),
        }


class _Capture(logging.Handler):
    """Copies the structured log events of the running job into its event list."""

    def __init__(self, job: Job) -> None:
        super().__init__(logging.DEBUG)
        self.job = job

    def emit(self, record: logging.LogRecord) -> None:
        data = getattr(record, "slop", None)
        if not data or data.get("event") not in PROGRESS_EVENTS:
            return
        fields = {k: _short(v) for k, v in data.items() if k != "event"}
        self.job.emit("progress", event=data["event"], **fields)


def _short(value: Any) -> Any:
    if isinstance(value, str) and len(value) > 160:
        return value[:157] + "..."
    if isinstance(value, (list, tuple)):
        return [_short(v) for v in value[:10]]
    return value


class JobManager:
    def __init__(self, timeout_s: float = 600.0, keep: int = 50) -> None:
        self.timeout_s = timeout_s
        self.keep = keep
        self._queue: queue.Queue[Job | None] = queue.Queue()
        self._jobs: dict[str, Job] = {}
        self._order: list[str] = []
        self._current: Job | None = None
        self._lock = threading.Lock()
        self._worker: threading.Thread | None = None

    # -- submitting and inspecting ------------------------------------------------------------

    def submit(
        self,
        kind: str,
        label: str,
        fn: Callable[[Job], Any],
        on_end: Callable[[Job], None] | None = None,
    ) -> Job:
        job = Job(kind=kind, label=label, fn=fn, on_end=on_end)
        with self._lock:
            self._jobs[job.id] = job
            self._order.append(job.id)
            for old in self._order[: -self.keep]:
                if self._jobs[old].status in FINAL:
                    del self._jobs[old]
            self._order = [j for j in self._order if j in self._jobs]
            if self._worker is None or not self._worker.is_alive():
                self._worker = threading.Thread(target=self._run, name="slop-jobs", daemon=True)
                self._worker.start()
        self._queue.put(job)
        position = self.position(job)
        if position:
            job.emit("queued", position=position, behind=self._current_label())
        return job

    def get(self, job_id: str) -> Job | None:
        return self._jobs.get(job_id)

    def cancel(self, job_id: str) -> Job | None:
        job = self._jobs.get(job_id)
        if job is None or job.status in FINAL:
            return job
        job._cancel.set()
        if job.status == "queued":
            job._finish("cancelled")
            job._end()  # it will never run
        else:
            job.emit("cancelling")
        return job

    @property
    def current(self) -> Job | None:
        return self._current

    def position(self, job: Job) -> int:
        """How many jobs run before this one (0 when it is running or finished)."""
        if job.status != "queued":
            return 0
        waiting = [j for j in (self._jobs[i] for i in self._order) if j.status == "queued"]
        ahead = waiting.index(job) if job in waiting else 0
        return ahead + (1 if self._current is not None else 0)

    def _current_label(self) -> str | None:
        return self._current.label if self._current else None

    def shutdown(self) -> None:
        for job in list(self._jobs.values()):
            if job.status not in FINAL:
                job._cancel.set()
                if job.status == "queued":
                    # Finished here so the worker skips it instead of starting its work.
                    job._finish("cancelled")
        self._queue.put(None)

    # -- the worker ---------------------------------------------------------------------------

    def _run(self) -> None:
        while True:
            job = self._queue.get()
            if job is None:
                return
            if job.status != "queued":
                job._end()  # cancelled while waiting
                continue
            self._current = job
            try:
                self._run_one(job)
            finally:
                self._current = None

    def _run_one(self, job: Job) -> None:
        job.status = "running"
        job.started = time.time()
        job.emit("running")
        handler = _Capture(job)
        root = logging.getLogger(LOGGER_NAME)
        root.addHandler(handler)
        timer = threading.Timer(self.timeout_s, self._time_out, args=(job,))
        timer.daemon = True
        timer.start()
        try:
            result = job.fn(job)
            if job.cancelled:
                job._finish("cancelled")
            else:
                job._finish("done", result=result)
        except JobCancelled:
            job._finish("cancelled")
        except SlopError as exc:
            job._finish("failed", error=str(exc.message), fix=fix_command(exc))
        except Exception as exc:  # the server keeps running whatever one job does
            log.exception("job %s (%s) crashed", job.id, job.kind)
            job._finish("failed", error=f"unexpected error: {type(exc).__name__}: {exc}")
        finally:
            timer.cancel()
            root.removeHandler(handler)
            job._end()

    def _time_out(self, job: Job) -> None:
        job._cancel.set()
        job._finish(
            "timeout",
            error=f"gave up after {self.timeout_s:.0f}s; the model may be overloaded",
        )
