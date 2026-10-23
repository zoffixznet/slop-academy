"""A job's event stream read by the browser's own EventSource: the event names, ids and JSON
payloads the page listens for, a keep-alive during a quiet stretch, and the final status.
Runs the app in-process with a scripted job, so it needs no model server."""

from __future__ import annotations

import socket
import threading
import time

import pytest
import uvicorn

from slop_academy.web.app import create_app
from slop_academy.web.jobs import JobManager

COLLECT_JS = """
async (jobId) => new Promise((resolve) => {
  const seen = [];
  const es = new EventSource(`/api/jobs/${jobId}/events`);
  for (const t of ["hello", "running", "progress", "column", "status"]) {
    es.addEventListener(t, (msg) => {
      seen.push({ type: t, id: msg.lastEventId, data: JSON.parse(msg.data) });
      if (t === "status") { es.close(); resolve(seen); }
    });
  }
  setTimeout(() => { es.close(); resolve(seen); }, 10000);
})
"""


@pytest.fixture
def app_server(settings, monkeypatch):
    monkeypatch.setattr("fastapi.routing._PING_INTERVAL", 0.1)
    jobs = JobManager(timeout_s=30)
    app = create_app(settings, jobs)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="critical"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.time() + 10
    while not server.started and time.time() < deadline:
        time.sleep(0.02)
    try:
        yield f"http://127.0.0.1:{port}", jobs
    finally:
        server.should_exit = True
        thread.join(10)


def test_the_browser_follows_a_job_to_its_end(app_server, page):
    url, jobs = app_server
    gate = threading.Event()

    def scripted(job):
        gate.wait(10)
        job.emit("progress", event="engine.step", step="retrieve")
        time.sleep(0.3)  # quiet for longer than the keep-alive interval
        job.emit("column", engine="chain", html="<p>done</p>")
        return {"ok": True}

    page.goto(f"{url}/compare")
    job = jobs.submit("screener", "scripted", scripted)
    threading.Timer(0.5, gate.set).start()  # the page is listening by then
    try:
        seen = page.evaluate(COLLECT_JS, job.id)
    finally:
        gate.set()

    types = [e["type"] for e in seen]
    assert types[0] == "hello" and types[-1] == "status", types
    assert [t for t in types if t in ("progress", "column")] == ["progress", "column"]
    progress = next(e for e in seen if e["type"] == "progress")
    assert progress["data"] == {"event": "engine.step", "step": "retrieve"}
    ids = [int(e["id"]) for e in seen if e["type"] != "hello"]
    assert ids == sorted(ids) and len(set(ids)) == len(ids)
    final = seen[-1]["data"]
    assert final["status"] == "done" and final["position"] == 0 and "html" in final
