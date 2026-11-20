"""The web app: FastAPI routes over the same services the CLI uses.

Pages are server-rendered Jinja2 templates. Anything that calls a model runs as a job in the
single-worker queue (`jobs.py`) and streams its progress to the page over server-sent events.
Run it with `slop serve`, or `make dev-server` for auto-reload.

Routes that read files or the progress database are plain `def` functions, which FastAPI runs
in its thread pool; `async def` is kept for routes that only touch memory, so a slow disk read
or a long eval diff never holds up the event loop that serves the job streams.
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any

from fastapi import Depends, FastAPI, Form, Header, HTTPException, Query, Request
from fastapi.exception_handlers import http_exception_handler
from fastapi.responses import (
    FileResponse,
    HTMLResponse,
    JSONResponse,
    RedirectResponse,
)
from fastapi.sse import EventSourceResponse, ServerSentEvent
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .. import curriculum, services, tracing
from ..config import Settings, get_settings
from ..engines.base import REGISTRY
from ..errors import SessionNotFound, SlopError
from ..logs import get_logger, setup_logging
from ..schemas import EngineResult
from .jobs import FINAL, Job, JobManager, fix_command
from .render import compare_analysis, highlight, inline_code, verdict_counts
from .security import OriginCheck, allowed_hosts, safe_next

log = get_logger("web")
HERE = Path(__file__).parent
ENGINES = list(REGISTRY)
ENGINE_NOTES = {
    "chain": "LangChain LCEL, one pass",
    "langgraph": "LangGraph corrective RAG",
    "pydantic-ai": "PydanticAI agent + tool",
    "adk": "Google ADK agent in a Workflow",
    "lc-files": "create_agent with grep, glob and read, no index",
    "lc-hybrid": "create_agent with the index and file tools",
    "lc-agent": "LangChain create_agent + middleware",
}
NAV = [
    ("study", "/", "Study"),
    ("compare", "/compare", "Compare"),
    ("screener", "/screener", "Screener"),
    ("progress", "/progress", "Progress"),
    ("curriculum", "/curriculum", "Curriculum"),
    ("evals", "/evals", "Evals"),
    ("experiments", "/experiments", "Experiments"),
    ("system", "/system", "System"),
]
# How long stopping the app waits for a running job to notice it was cancelled, so the spans
# it ends are still exported.
SHUTDOWN_WAIT_S = 2.0
# How long the server gives open requests to finish when it is stopped (uvicorn's
# `timeout_graceful_shutdown`). An event stream on a running job only ends with the job, so
# without a limit Ctrl-C would wait for the model.
GRACEFUL_SHUTDOWN_S = 3
# How long one wait for new job events lasts on a worker thread before the stream checks again.
EVENT_WAIT_S = 5.0


class AskIn(BaseModel):
    question: str = Field(min_length=1)
    engine: str = "chain"
    top_k: int | None = Field(default=None, ge=1, le=50)


class CompareIn(BaseModel):
    question: str = Field(min_length=1)
    engines: list[str] = Field(default_factory=lambda: list(ENGINES))


class SessionIn(BaseModel):
    questions: int = Field(default=3, ge=1, le=10)
    topics: list[str] = Field(default_factory=list)
    styles: list[str] = Field(default_factory=list)
    difficulty: str = "auto"
    # "generate" or "bank"; empty means the SLOP_SCREENER_QUESTIONS setting.
    questions_from: str = ""


class AnswerIn(BaseModel):
    text: str = Field(min_length=1)


class LabStatusIn(BaseModel):
    status: str


async def _job_from_path(job_id: str, request: Request) -> Job:
    # A dependency, so an unknown id is a 404 before a response (or an event stream) starts.
    job = request.app.state.jobs.get(job_id)
    if job is None:
        raise HTTPException(404, "no such job")
    return job


JobFromPath = Annotated[Job, Depends(_job_from_path)]


def create_app(settings: Settings | None = None, jobs: JobManager | None = None) -> FastAPI:
    settings = settings or get_settings()
    jobs = jobs or JobManager(timeout_s=settings.web_job_timeout_s)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        setup_logging(settings.logs_dir)
        # `slop serve` has tracing on already (the CLI sets it up before any command runs) and
        # shuts it down at exit; the app owns it only when started another way, such as
        # `uvicorn --factory`. Configuring twice would detach and re-attach every instrumentor.
        owns_tracing = settings.tracing != "off" and not tracing.enabled()
        if owns_tracing:
            # Before any job runs an engine: ADK binds litellm.acompletion on first use, so
            # instrumenting LiteLLM later would miss every ADK call in this process.
            tracing.configure_tracing(settings)
        yield
        # Jobs first, so the spans a cancelled job ends still reach the exporter.
        jobs.shutdown(wait_s=SHUTDOWN_WAIT_S)
        if owns_tracing:
            tracing.shutdown_tracing()
        else:
            tracing.flush()

    app = FastAPI(title="Slop Academy", lifespan=lifespan, docs_url=None, redoc_url=None)
    app.state.settings = settings
    app.state.jobs = jobs
    # Last added runs first: unknown Host headers are refused before the origin is looked at.
    app.add_middleware(OriginCheck)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=allowed_hosts(settings))
    app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")
    templates = Jinja2Templates(directory=HERE / "templates")
    templates.env.globals.update(
        engines=ENGINES,
        engine_notes=ENGINE_NOTES,
        nav=NAV,
        highlight=highlight,
        verdict_counts=verdict_counts,
        status_labels=curriculum.STATUS_LABELS,
    )
    templates.env.filters["pct"] = lambda v: "-" if v is None else f"{v * 100:.0f}%"
    templates.env.filters["num"] = _num
    templates.env.filters["code"] = inline_code
    templates.env.globals["trace_url"] = lambda trace_id: tracing.phoenix_trace_url(
        settings, trace_id
    )

    def page(
        request: Request, template: str, active: str, status_code: int = 200, **ctx: Any
    ) -> HTMLResponse:
        return templates.TemplateResponse(
            request,
            template,
            {"active": active, "settings": settings, **ctx},
            status_code=status_code,
        )

    def render(name: str, **ctx: Any) -> str:
        return templates.get_template(name).render(settings=settings, **ctx)

    # -- errors ---------------------------------------------------------------------------------

    @app.exception_handler(SlopError)
    async def slop_error(request: Request, exc: SlopError):
        status = 404 if isinstance(exc, SessionNotFound) else 503
        if request.url.path.startswith("/api/"):
            return JSONResponse({"error": exc.message, "fix": fix_command(exc)}, status_code=status)
        return page(
            request,
            "error.html",
            "",
            error=exc.message,
            fix=fix_command(exc),
            status_code=status,
        )

    @app.exception_handler(StarletteHTTPException)
    async def http_error(request: Request, exc: StarletteHTTPException):
        if request.url.path.startswith("/api/") or request.method != "GET":
            return await http_exception_handler(request, exc)
        return page(
            request, "error.html", "", status_code=exc.status_code, error=exc.detail, fix=None
        )

    @app.exception_handler(Exception)
    async def unexpected(request: Request, exc: Exception):
        logging.getLogger("slop.web").exception("unhandled error on %s", request.url.path)
        message = f"unexpected error: {type(exc).__name__}"
        if request.url.path.startswith("/api/"):
            return JSONResponse({"error": message, "fix": None}, status_code=500)
        return page(request, "error.html", "", status_code=500, error=message, fix="slop doctor")

    # -- job plumbing ---------------------------------------------------------------------------

    def preflight(job: Job, s: Settings) -> None:
        from ..vram import preflight as vram_preflight

        vram_preflight(s, warn=lambda msg: job.emit("warning", message=msg))

    def job_json(job: Job) -> dict[str, Any]:
        out = job.summary()
        out["position"] = jobs.position(job)
        if job.status == "done" and job.result is not None:
            out["result"] = _jsonable(job.result)
        return out

    def result_html(job: Job) -> str | None:
        if job.status != "done":
            return None
        if job.kind == "ask":
            return render("_answer.html", r=job.result)
        if job.kind == "compare":
            return render(
                "_compare_grid.html",
                results=job.result,
                analysis=compare_analysis(job.result),
                final=True,
            )
        return None

    # -- pages ----------------------------------------------------------------------------------

    @app.get("/", response_class=HTMLResponse)
    async def study_page(request: Request, engine: str = "chain"):
        return page(request, "study.html", "study", engine=engine if engine in ENGINES else "chain")

    @app.get("/compare", response_class=HTMLResponse)
    async def compare_page(request: Request):
        return page(request, "compare.html", "compare")

    @app.get("/screener", response_class=HTMLResponse)
    def screener_page(request: Request):
        from ..screener.session import list_sessions

        sessions = list_sessions(_SettingsOnly(settings))
        return page(request, "screener.html", "screener", sessions=sessions, view=None)

    @app.get("/screener/{session_id}", response_class=HTMLResponse)
    def screener_session_page(request: Request, session_id: str):
        from ..screener.session import list_sessions, session_view

        view = session_view(settings, session_id)
        sessions = list_sessions(_SettingsOnly(settings))
        running = next(
            (
                j
                for j in (jobs.current, *jobs.queued())
                if j and j.kind == "screener" and j.label.endswith(session_id[:8])
            ),
            None,
        )
        return page(
            request,
            "screener.html",
            "screener",
            sessions=sessions,
            view=view,
            session_id=session_id,
            running=running,
        )

    @app.get("/progress", response_class=HTMLResponse)
    def progress_page(request: Request):
        overview = services.progress_overview(settings)
        return page(request, "progress.html", "progress", o=overview)

    # -- curriculum and docs --------------------------------------------------------------------

    def lab_or_404(number: int) -> curriculum.Lab:
        lab = curriculum.load(settings).lab(number)
        if lab is None:
            raise HTTPException(404, f"no lab {number:02d}")
        return lab

    @app.get("/curriculum", response_class=HTMLResponse)
    def curriculum_page(request: Request):
        return page(request, "curriculum.html", "curriculum", c=curriculum.load(settings))

    @app.post("/curriculum/labs/{number}/status")
    def curriculum_set_status(
        request: Request,
        number: int,
        status: Annotated[str, Form()],
        next_url: Annotated[str, Form(alias="next")] = "",
    ):
        lab_or_404(number)
        if status not in curriculum.STATUSES:
            raise HTTPException(422, f"unknown status {status!r}")
        curriculum.set_status(settings.progress_db, number, status)
        if request.headers.get("hx-request"):
            return HTMLResponse(render("_curriculum.html", c=curriculum.load(settings)))
        return RedirectResponse(safe_next(next_url, f"/curriculum#lab-{number:02d}"), 303)

    def doc_page(request: Request, base: Path, rel: str, url: str):
        from .docs import IMAGE_TYPES, render_markdown, resolve

        path = resolve(base, rel)
        if path is None:
            raise HTTPException(404, f"no document at {url}")
        if path.suffix.lower() in IMAGE_TYPES:
            return FileResponse(path, media_type=IMAGE_TYPES[path.suffix.lower()])
        if path.suffix.lower() != ".md":
            raise HTTPException(404, f"no document at {url}")
        lab = None
        if rel.startswith("labs/") and rel.count("/") == 1:
            m = curriculum.lab_files(base)
            number = next((n for n, p in m.items() if p.name == path.name), None)
            lab = curriculum.load(settings, base).lab(number) if number is not None else None
        return page(
            request,
            "doc.html",
            "curriculum",
            title=curriculum.doc_title(path),
            html=render_markdown(path.read_text(encoding="utf-8")),
            source=url,
            lab=lab,
        )

    @app.get("/docs/{rel:path}", response_class=HTMLResponse)
    def docs_page(request: Request, rel: str):
        return doc_page(request, curriculum.require_docs_dir(), rel, f"docs/{rel}")

    @app.get("/README.md", response_class=HTMLResponse)
    def readme_page(request: Request):
        docs = curriculum.require_docs_dir()
        return doc_page(request, docs.parent, "README.md", "README.md")

    @app.get("/evals", response_class=HTMLResponse)
    def evals_page(request: Request):
        return page(request, "evals.html", "evals", runs=services.list_eval_runs(settings))

    @app.get("/evals/diff", response_class=HTMLResponse)
    def eval_diff_page(request: Request, run: Annotated[list[str] | None, Query()] = None):
        # Ticked boxes arrive in list order (newest first); diff the older run as A so "B minus
        # A" reads as the change since then. Run names start with their timestamp.
        runs = sorted(r for r in (run or []) if r)
        if len(runs) != 2:
            return page(
                request,
                "eval_diff.html",
                "evals",
                error=f"pick two runs to diff (got {len(runs)})",
                out=None,
            )
        try:
            out = services.diff_eval_runs(settings, runs[0], runs[1])
        except SlopError as exc:
            return page(request, "eval_diff.html", "evals", error=str(exc), out=None)
        return page(request, "eval_diff.html", "evals", error=None, out=out)

    @app.get("/evals/{name}", response_class=HTMLResponse)
    def eval_run_page(request: Request, name: str):
        from ..evals.report import COST_COLUMNS, GOLDEN_COLUMNS, REDTEAM_COLUMNS, load_baseline

        kind, results = services.load_eval_run(settings, name)
        baseline = load_baseline()
        diffs = {
            r["label"] + "/" + r["dataset"]: services.baseline_diff(r, baseline, settings)
            for r in results
        }
        return page(
            request,
            "eval_run.html",
            "evals",
            name=name,
            kind=kind,
            results=results,
            diffs=diffs,
            columns={
                "golden": GOLDEN_COLUMNS + COST_COLUMNS,
                "redteam": REDTEAM_COLUMNS + COST_COLUMNS,
            },
        )

    @app.get("/experiments", response_class=HTMLResponse)
    def experiments_page(
        request: Request,
        prefix: str = "",
        dataset: str = "",
        engine: str = "",
    ):
        from ..evals.history import by_dataset, metric_label
        from . import charts

        history = services.experiment_history(
            settings, prefix=prefix.strip(), dataset=dataset or None, engine=engine or None
        )
        return page(
            request,
            "experiments.html",
            "experiments",
            h=history,
            sections=by_dataset(history["groups"]),
            dataset=dataset,
            engine=engine,
            chart=charts.metric_chart,
            latest=charts.latest_value,
            run_href=charts.run_href,
            metric_label=metric_label,
            short_date=charts.short_date,
            short_time=charts.short_time,
        )

    @app.get("/system", response_class=HTMLResponse)
    def system_page(request: Request):
        checks = _doctor(settings, jobs)
        return page(request, "system.html", "system", checks=checks)

    @app.get("/partials/vram", response_class=HTMLResponse)
    def vram_partial(request: Request):
        report, error = _vram(settings)
        return HTMLResponse(render("_vram.html", report=report, error=error))

    @app.get("/partials/status", response_class=HTMLResponse)
    async def status_partial(request: Request):
        return HTMLResponse(render("_status.html", current=jobs.current, queued=jobs.queued()))

    # -- API: jobs ------------------------------------------------------------------------------

    @app.get("/api/status")
    async def api_status():
        current = jobs.current
        return {
            "busy": current is not None,
            "current": current.summary() if current else None,
            "queued": [j.summary() for j in jobs.queued()],
        }

    @app.post("/api/ask", status_code=202)
    async def api_ask(body: AskIn):
        if body.engine not in ENGINES:
            raise HTTPException(422, f"unknown engine {body.engine!r}")
        question = body.question.strip()

        def run(job: Job) -> EngineResult:
            from ..answer_log import record_answer

            preflight(job, settings)
            result = services.answer_question(settings, body.engine, question, body.top_k)
            return record_answer(settings, result, "web")

        job = jobs.submit("ask", f"{body.engine}: {question[:60]}", run)
        return job_json(job)

    @app.post("/api/compare", status_code=202)
    async def api_compare(body: CompareIn):
        chosen = [e for e in ENGINES if e in body.engines]
        if not chosen:
            raise HTTPException(422, "pick at least one engine")
        question = body.question.strip()

        def run(job: Job) -> list[EngineResult]:
            preflight(job, settings)
            done: list[EngineResult] = []

            def on_result(result: EngineResult) -> None:
                done.append(result)
                job.emit(
                    "column",
                    engine=result.engine,
                    html=render("_compare_column.html", r=result, analysis=None),
                )

            def should_stop() -> bool:
                if job.cancelled:
                    return True
                job.emit("engine", engine=chosen[len(done)] if len(done) < len(chosen) else "")
                return False

            return services.compare_question(settings, question, chosen, on_result, should_stop)

        job = jobs.submit("compare", f"compare {len(chosen)} engines", run)
        return {**job_json(job), "engines": chosen}

    @app.get("/api/jobs/{job_id}")
    def api_job(job: JobFromPath):
        out = job_json(job)
        # Rendering may look up the Phoenix project id over HTTP, hence a plain `def`.
        out["html"] = result_html(job)
        return out

    @app.post("/api/jobs/{job_id}/cancel")
    async def api_cancel(job: JobFromPath):
        return job_json(jobs.cancel(job.id))

    @app.get("/api/jobs/{job_id}/events", response_class=EventSourceResponse)
    async def api_events(
        job: JobFromPath, last_event_id: Annotated[str | None, Header()] = None
    ) -> AsyncIterator[ServerSentEvent]:
        """The job's events as server-sent events, from after `Last-Event-ID` when the browser
        reconnects. FastAPI adds the stream headers and a keep-alive comment while the job is
        quiet; Starlette cancels this generator when the client goes away."""
        try:
            seq = int(last_event_id or 0)
        except ValueError:
            seq = 0  # an unreadable id replays everything
        yield ServerSentEvent(event="hello", raw_data=json.dumps(job_json(job) | {"result": None}))
        try:
            while True:
                # The wait blocks a worker thread, not the event loop.
                events = await asyncio.to_thread(job.events_after, seq, EVENT_WAIT_S)
                for e in events:
                    seq = e["seq"]
                    data = dict(e["data"])
                    if e["type"] == "status":
                        data["html"] = await asyncio.to_thread(result_html, job)
                        data["position"] = 0
                    yield ServerSentEvent(
                        id=str(seq), event=e["type"], raw_data=json.dumps(data, default=str)
                    )
                if job.status in FINAL and not job.events_after(seq, 0):
                    return
        finally:
            # A cancelled stream (the client left, the server is stopping) stops awaiting the
            # wait at once, but its thread would sit in it until the timeout and hold up the
            # event loop's shutdown, which waits for every such thread.
            job.wake()

    # -- API: screener --------------------------------------------------------------------------

    def screener_job(session_id: str, action: str, text: str | None = None) -> Job:
        from ..runtime import build_runtime
        from ..screener.session import ScreenerSession

        def run(job: Job) -> dict[str, Any]:
            preflight(job, settings)
            with build_runtime(settings) as rt:
                rt.store.require()
                with ScreenerSession(rt) as session:
                    if action == "start":
                        state = session.pending(session_id)
                    else:
                        state = session.answer(session_id, text or "")
            return {"session_id": session_id, "state": type(state).__name__}

        label = "screener question" if action == "start" else "screener grading"
        return jobs.submit("screener", f"{label} {session_id[:8]}", run)

    @app.get("/api/screener/sessions")
    def api_sessions():
        from ..screener.session import list_sessions

        return [s.__dict__ for s in list_sessions(_SettingsOnly(settings))]

    @app.post("/api/screener/sessions", status_code=202)
    def api_new_session(body: SessionIn):
        import uuid

        from ..screener.progress import ProgressStore
        from ..screener.session import ScreenerError, session_options

        try:
            options = session_options(
                body.topics,
                body.styles,
                body.difficulty,
                body.questions_from or settings.screener_questions,
                settings.question_bank,
            )
        except ScreenerError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        session_id = uuid.uuid4().hex
        store = ProgressStore(settings.progress_db)
        try:
            store.start_session(session_id, body.questions, options)
        finally:
            store.close()
        job = screener_job(session_id, "start")
        return {"session_id": session_id, "job": job_json(job)}

    @app.get("/api/screener/sessions/{session_id}")
    def api_session(session_id: str):
        from ..screener.session import session_view

        view = session_view(settings, session_id)
        return _jsonable(view)

    @app.post("/api/screener/sessions/{session_id}/start", status_code=202)
    def api_session_start(session_id: str):
        from ..screener.session import session_view

        view = session_view(settings, session_id)
        if view.started:
            raise HTTPException(409, "this session already has a question")
        return {"session_id": session_id, "job": job_json(screener_job(session_id, "start"))}

    @app.post("/api/screener/sessions/{session_id}/answer", status_code=202)
    def api_session_answer(session_id: str, body: AnswerIn):
        from ..screener.session import session_view

        view = session_view(settings, session_id)
        if view.pending is None:
            raise HTTPException(409, "this session is not waiting for an answer")
        job = screener_job(session_id, "answer", body.text.strip())
        return {"session_id": session_id, "job": job_json(job)}

    # -- API: read-only data --------------------------------------------------------------------

    @app.get("/api/progress")
    def api_progress():
        return services.progress_overview(settings)

    @app.get("/api/curriculum")
    def api_curriculum():
        return curriculum.load(settings).to_dict()

    @app.put("/api/curriculum/labs/{number}")
    def api_lab_status(number: int, body: LabStatusIn):
        lab_or_404(number)
        if body.status not in curriculum.STATUSES:
            raise HTTPException(422, f"status must be one of {', '.join(curriculum.STATUSES)}")
        curriculum.set_status(settings.progress_db, number, body.status)
        return curriculum.lab_dict(lab_or_404(number))

    @app.get("/api/evals")
    def api_evals():
        return [r.__dict__ for r in services.list_eval_runs(settings)]

    @app.get("/api/evals/diff")
    def api_eval_diff(a: str, b: str):
        return services.diff_eval_runs(settings, a, b)

    @app.get("/api/evals/{name}")
    def api_eval_run(name: str):
        kind, results = services.load_eval_run(settings, name)
        return {"name": name, "kind": kind, "results": results}

    @app.get("/api/experiments")
    def api_experiments(prefix: str = "", dataset: str = "", engine: str = ""):
        history = services.experiment_history(
            settings, prefix=prefix.strip(), dataset=dataset or None, engine=engine or None
        )
        return {**history, "groups": [g.to_dict() for g in history["groups"]]}

    @app.get("/api/system")
    def api_system():
        checks = _doctor(settings, jobs)
        report, error = _vram(settings)
        return {
            "checks": [c.__dict__ for c in checks],
            "vram": _vram_json(report) if report else None,
            "vram_error": error,
        }

    @app.get("/favicon.ico", include_in_schema=False)
    async def favicon():
        return RedirectResponse("/static/favicon.svg")

    return app


# -- helpers ------------------------------------------------------------------------------------


class _SettingsOnly:
    """The screener's read-only helpers only look at `.settings`."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings


def _doctor(settings: Settings, jobs: JobManager):
    from ..doctor import Check, run_checks

    current = jobs.current
    if current is None:
        return run_checks(settings)
    # A running job holds the embedded store open; say so instead of reporting a lock error.
    checks = run_checks(settings, check_store=False)
    checks.append(Check("vector store", True, f"in use by the running job ({current.label})"))
    return checks


def _vram(settings: Settings):
    from .. import vram

    try:
        return vram.collect(settings), None
    except SlopError as exc:
        return None, str(exc)


def _vram_json(report) -> dict[str, Any]:
    return {
        "budget_mb": report.budget_mb,
        "estimate_mb": round(report.estimate_mb),
        "loaded_mb": round(report.loaded_mb),
        "models": [{**m.__dict__, "estimate_mb": round(m.estimate_mb)} for m in report.models],
        "other_loaded": report.other_loaded,
        "problems": report.problems(),
    }


def _num(value: Any, digits: int = 2) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _jsonable(value: Any) -> Any:
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if isinstance(value, list):
        return [_jsonable(v) for v in value]
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()}
    if hasattr(value, "__dataclass_fields__"):
        return {k: _jsonable(getattr(value, k)) for k in value.__dataclass_fields__}
    return value
