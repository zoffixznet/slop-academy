"""`slop` command line."""

from __future__ import annotations

import json
import sys
from enum import Enum, StrEnum
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from .config import Settings, get_settings
from .engines.base import REGISTRY
from .errors import SlopError
from .logs import setup_logging


def examples(*lines: str) -> str:
    """Help epilog listing example invocations, one paragraph each."""
    return "\n\n".join(["[bold]Examples[/]", *lines])


app = typer.Typer(
    no_args_is_help=True,
    pretty_exceptions_enable=False,
    rich_markup_mode="rich",
    help="Slop Academy: a local-first lab for RAG, agents, evals and guardrails.",
    epilog=examples(
        'slop ask "How do I resume a LangGraph graph after an interrupt?"',
        "slop serve",
        "slop COMMAND --help",
    ),
)
corpus_app = typer.Typer(
    no_args_is_help=True,
    help="Fetch and inspect documentation sources.",
    epilog=examples("slop corpus fetch", "slop corpus list"),
)
app.add_typer(corpus_app, name="corpus")
eval_app = typer.Typer(
    no_args_is_help=True,
    help="Run evals, list and diff runs, draft cases, manage the baseline.",
    epilog=examples(
        "slop eval run -e langgraph -n 5",
        "slop eval list",
        "slop eval diff RUN_A RUN_B",
        "slop eval synth -n 10",
    ),
)
app.add_typer(eval_app, name="eval")

# The engines as a closed set: shown in --help, validated, and tab-completed.
EngineName = Enum("EngineName", {name.replace("-", "_"): name for name in REGISTRY}, type=str)
DEFAULT_ENGINE = EngineName("chain")

EngineOpt = Annotated[
    EngineName, typer.Option("--engine", "-e", help="Which engine answers.", show_default=True)
]
LimitOpt = Annotated[int | None, typer.Option("--limit", "-n", help="Only the first N cases.")]
TopKOpt = Annotated[
    int | None, typer.Option("--top-k", "-k", help="Chunks to retrieve (default: SLOP_TOP_K).")
]
JsonOpt = Annotated[bool, typer.Option("--json", help="Machine-readable JSON output.")]
ExperimentOpt = Annotated[
    str | None,
    typer.Option("--experiment", "-x", help="Name this run so `slop eval list` can find it."),
]
NoteOpt = Annotated[
    str | None, typer.Option("--note", help="What this run tries (stored with the report).")
]

console = Console()
err = Console(stderr=True)


class _State:
    debug = False


def settings() -> Settings:
    return get_settings()


@app.callback()
def _root(
    verbose: Annotated[bool, typer.Option("--verbose", "-v", help="Log to stderr.")] = False,
    debug: Annotated[bool, typer.Option("--debug", help="Show tracebacks and debug logs.")] = False,
) -> None:
    _State.debug = debug
    s = settings()
    setup_logging(s.logs_dir, verbose=verbose, debug=debug)
    if s.tracing != "off":
        import atexit

        from .tracing import configure_tracing, shutdown_tracing

        configure_tracing(s)
        atexit.register(shutdown_tracing)


# --- doctor -----------------------------------------------------------------------


@app.command(epilog=examples("slop doctor", "slop doctor --json"))
def doctor(as_json: JsonOpt = False) -> None:
    """Check Ollama, models, the vector store and the data dir."""
    from .doctor import run_checks

    checks = run_checks(settings())
    failed = [c for c in checks if c.required and not c.ok]
    if as_json:
        console.print_json(json.dumps({"ok": not failed, "checks": [c.__dict__ for c in checks]}))
    else:
        table = Table(show_header=True, header_style="bold")
        table.add_column("check")
        table.add_column("status")
        table.add_column("detail")
        for c in checks:
            status = "[green]ok[/]" if c.ok else ("[red]FAIL[/]" if c.required else "[yellow]--[/]")
            table.add_row(c.name, status, c.detail)
        console.print(table)
    if failed:
        raise typer.Exit(1)


# --- corpus ---------------------------------------------------------------------------


@corpus_app.command(
    "fetch", epilog=examples("slop corpus fetch", "slop corpus fetch -s adk --force")
)
def corpus_fetch(
    source: Annotated[
        list[str] | None, typer.Option("--source", "-s", help="Only these sources.")
    ] = None,
    force: Annotated[
        bool, typer.Option(help="Re-fetch even if already at the pinned ref.")
    ] = False,
) -> None:
    """Fetch the pinned documentation sources (sparse, shallow git checkouts)."""
    from .corpus.fetch import fetch_all
    from .corpus.manifest import load_manifest

    results = fetch_all(load_manifest(), settings().corpus_dir, only=source, force=force)
    for r in results:
        color = {"failed": "red", "fetched": "green"}.get(r.status, "dim")
        console.print(f"[{color}]{r.status:>10}[/]  {r.source}  {r.detail}")
    failed = [r for r in results if r.status == "failed"]
    if failed:
        err.print(f"error: {len(failed)} of {len(results)} sources failed to fetch")
        raise typer.Exit(5)


@corpus_app.command("list", epilog=examples("slop corpus list"))
def corpus_list() -> None:
    """Show the sources in the manifest and how many documents each has locally."""
    from .corpus.load import load_source
    from .corpus.manifest import load_manifest

    manifest = load_manifest()
    table = Table("source", "kind", "ref", "license", "docs")
    for s in manifest.sources:
        docs = load_source(manifest, s, settings().corpus_dir)
        table.add_row(s.name, s.kind, (s.ref or "")[:12], s.license, str(len(docs)))
    console.print(table)


# --- ingest / search ------------------------------------------------------------------


@app.command(epilog=examples("slop ingest", "slop ingest -s field-guide"))
def ingest(
    source: Annotated[
        list[str] | None, typer.Option("--source", "-s", help="Only these sources.")
    ] = None,
) -> None:
    """Chunk, embed and index the fetched docs. Re-running only re-embeds what changed."""
    from .runtime import build_runtime, run_ingest

    vram_preflight()
    with build_runtime(settings(), create_store=True) as rt:
        report, missing = run_ingest(rt, only=source)
        total = rt.store.count() if rt.store.exists() else 0
    for name in missing:
        err.print(
            f"[yellow]warning:[/] source {name!r} has no documents locally (run `slop corpus fetch`)"
        )
    if report.rebuilt:
        err.print("note: the embedder or chunking settings changed, so the index was rebuilt")
    console.print(
        f"documents: {report.documents} (added {report.added}, updated {report.updated}, "
        f"unchanged {report.unchanged}, removed {report.removed}); "
        f"chunks written: {report.chunks_written}, deleted: {report.chunks_deleted}; "
        f"collection now holds {total} chunks"
    )
    if report.documents == 0:
        err.print("error: nothing to ingest (run `slop corpus fetch` first)")
        raise typer.Exit(4)


@app.command(
    epilog=examples(
        'slop search "interrupt and Command resume"',
        'slop search -k 10 -s pydantic-ai --full "output validators"',
        'slop search --json "hybrid retrieval" | jq ".[0].chunk.path"',
    )
)
def search(
    query: Annotated[str, typer.Argument(help="Search query.")],
    top_k: TopKOpt = None,
    source: Annotated[str | None, typer.Option("--source", "-s", help="Only this source.")] = None,
    as_json: JsonOpt = False,
    full: Annotated[bool, typer.Option("--full", help="Print whole chunks.")] = False,
) -> None:
    """Show the ranked chunks hybrid retrieval returns for a query."""
    from .runtime import build_runtime

    with build_runtime(settings()) as rt:
        rt.store.require()
        hits = rt.retriever.search(query, k=top_k or settings().top_k, source=source)
    if as_json:
        console.print_json(json.dumps([h.model_dump() for h in hits]))
        return
    for h in hits:
        c = h.chunk
        dense = f"{h.dense_score:.3f}" if h.dense_score is not None else "-"
        console.print(
            f"[bold]{h.rank}.[/] [cyan]{c.id}[/] rrf={h.score:.4f} dense={dense} "
            f"(dense#{h.dense_rank or '-'} sparse#{h.sparse_rank or '-'})"
        )
        console.print(f"   [green]{c.source}[/]:{c.locator}  [dim]{c.heading}[/]")
        if c.url:
            console.print(f"   [dim]{c.url}[/]")
        text = (
            c.text
            if full
            else (c.text[:280].replace("\n", " ") + ("..." if len(c.text) > 280 else ""))
        )
        console.print(f"   {text}\n", markup=False, highlight=False)


# --- vram -------------------------------------------------------------------------------


@app.command(epilog=examples("slop vram", "SLOP_VRAM_BUDGET_MB=4000 slop vram --json"))
def vram(as_json: JsonOpt = False) -> None:
    """Estimate each configured model's VRAM, compare with what is loaded and the budget."""
    from . import vram as planner

    report = planner.collect(settings())
    if as_json:
        print(
            json.dumps(
                {
                    "budget_mb": report.budget_mb,
                    "estimate_mb": round(report.estimate_mb),
                    "loaded_mb": round(report.loaded_mb),
                    "models": [
                        {**m.__dict__, "estimate_mb": round(m.estimate_mb)} for m in report.models
                    ],
                    "other_loaded": report.other_loaded,
                    "problems": report.problems(),
                },
                indent=2,
            )
        )
    else:
        table = Table(
            "model", "role", "ctx", "weights", "KV cache", "buffers", "estimate", "loaded"
        )
        for m in report.models:
            if m.error:
                table.add_row(m.tag, m.role, "-", "-", "-", "-", "-", f"[red]{m.error}[/]")
                continue
            loaded = "-" if m.loaded_mb is None else f"{m.loaded_mb:.0f} MB"
            if m.offloaded:
                loaded += f" [yellow](+{m.loaded_total_mb - m.loaded_mb:.0f} MB in RAM)[/]"
            table.add_row(
                m.tag,
                m.role,
                str(m.num_ctx),
                f"{m.weights_mb:.0f} MB",
                f"{m.kv_mb:.0f} MB",
                f"{m.overhead_mb:.0f} MB",
                f"{m.estimate_mb:.0f} MB",
                loaded,
            )
        for name, mb in report.other_loaded:
            table.add_row(f"[dim]{name}[/]", "[dim]other[/]", "", "", "", "", "", f"{mb:.0f} MB")
        console.print(table)
        console.print(
            f"budget {report.budget_mb} MB; configured estimate {report.estimate_mb:.0f} MB; "
            f"loaded now {report.loaded_mb:.0f} MB"
        )
        for p in report.problems():
            console.print(f"[yellow]warning:[/] {p}")
    if report.problems():
        raise typer.Exit(9)


def vram_preflight(s: Settings | None = None) -> None:
    """Check the VRAM budget for `s` (the settings a command will actually use, including any
    --model override), or for the global settings."""
    from .vram import preflight

    preflight(s or settings(), warn=lambda msg: err.print(f"[yellow]warning:[/] {msg}"))


# --- ask ----------------------------------------------------------------------------


def render_result(result, show_context: bool = False) -> None:
    from rich.panel import Panel

    from .text import tidy_fences

    by_id = {r.chunk.id: r.chunk for r in result.retrieved}
    color = {"answered": "green", "refused": "yellow", "blocked": "red", "error": "red"}[
        result.status
    ]
    body = tidy_fences(result.answer.answer) if result.answer else (result.error or "")
    console.print(
        Panel(body, title=f"[{color}]{result.status}[/] via {result.engine}", title_align="left")
    )
    if result.answer and result.answer.citations:
        console.print("[bold]Sources[/]")
        for i, c in enumerate(result.answer.citations, start=1):
            chunk = by_id.get(c.chunk_id)
            where = f"{chunk.source}:{chunk.locator}" if chunk else "(unknown chunk)"
            heading = f" > {chunk.heading}" if chunk and chunk.heading else ""
            console.print(f" [{i}] [cyan]{c.chunk_id}[/] {where}[dim]{heading}[/]")
            if chunk and chunk.url:
                console.print(f"     [dim]{chunk.url}[/]")
            if c.quote:
                console.print(f'     "{c.quote}"', markup=False, highlight=False)
    flagged = [v for v in result.verdicts if v.status != "pass"]
    for v in flagged:
        console.print(f"[yellow]guard[/] {v.stage}/{v.check}: {v.status} ({v.reason})")
    u = result.usage
    tokens = (
        f", tokens in/out {u.input_tokens}/{u.output_tokens}" if u.input_tokens is not None else ""
    )
    console.print(
        f"[dim]{u.llm_calls} LLM call(s), {u.tool_calls} tool call(s), {u.retries} retries"
        f"{tokens}, {u.latency_s:.1f}s; path: {' > '.join(result.trace)}[/]"
    )
    if show_context:
        for r in result.retrieved:
            console.print(f"[dim]{r.rank}. {r.chunk.id} {r.chunk.source}:{r.chunk.locator}[/]")


def run_question(engine_name: str, question: str, top_k: int | None = None):
    from .services import answer_question

    vram_preflight()
    return answer_question(settings(), engine_name, question, top_k)


def _question_arg(question: str | None) -> str:
    """The positional question, or stdin when it is piped (or given as `-`)."""
    if question in (None, "-"):
        if question is None and sys.stdin.isatty():
            raise typer.BadParameter("give a question, or pipe one on stdin", param_hint="QUESTION")
        question = sys.stdin.read()
    question = question.strip()
    if not question:
        raise typer.BadParameter("the question is empty", param_hint="QUESTION")
    return question


@app.command(
    epilog=examples(
        'slop ask "How do I resume a LangGraph graph after an interrupt?"',
        'slop ask -e pydantic-ai --context "What does an output validator do?"',
        'echo "What is reciprocal rank fusion?" | slop ask --json -k 8',
    )
)
def ask(
    question: Annotated[
        str | None, typer.Argument(help="Your question. Omit it (or use -) to read stdin.")
    ] = None,
    engine: EngineOpt = DEFAULT_ENGINE,
    top_k: TopKOpt = None,
    as_json: Annotated[
        bool, typer.Option("--json", help="Print the full engine result as JSON.")
    ] = False,
    show_context: Annotated[bool, typer.Option("--context", help="List retrieved chunks.")] = False,
) -> None:
    """Ask one question and get a cited answer."""
    result = run_question(engine.value, _question_arg(question), top_k)
    if as_json:
        print(result.model_dump_json(indent=2))
    else:
        render_result(result, show_context)
    if result.status == "error":
        raise typer.Exit(6)


# --- explain ------------------------------------------------------------------------------


def run_explain(spec: str, question: str | None, source: str):
    from .explain import explain_code

    vram_preflight()
    return explain_code(settings(), spec, question, source)


def render_explanation(exp, show_context: bool = False) -> None:
    from rich.panel import Panel

    from .text import tidy_fences

    result = exp.result
    color = {"answered": "green", "refused": "yellow", "blocked": "red", "error": "red"}[
        result.status
    ]
    body = tidy_fences(result.answer.answer) if result.answer else (result.error or "")
    where = exp.target
    if exp.symbol and exp.lines:
        where += f" (L{exp.lines[0]}-L{exp.lines[1]})"
    console.print(Panel(body, title=f"[{color}]{result.status}[/] {where}", title_align="left"))
    if exp.stale:
        console.print(
            f"[yellow]note:[/] {exp.path} changed since the last ingest; related code comes "
            f"from the index (`slop ingest -s {exp.source}` refreshes it)"
        )
    if exp.omitted:
        console.print(f"[yellow]note:[/] too long to show whole; left out {', '.join(exp.omitted)}")
    if exp.citations:
        console.print("[bold]Sources[/]")
        for i, c in enumerate(exp.citations, start=1):
            role = f" [dim]({c.role})[/]" if c.role and c.role != "target" else ""
            console.print(f" [{i}] [cyan]{c.locator}[/]{role}", highlight=False)
            if c.quote:
                console.print(f'     "{c.quote}"', markup=False, highlight=False)
    for v in result.verdicts:
        if v.status != "pass":
            console.print(f"[yellow]guard[/] {v.stage}/{v.check}: {v.status} ({v.reason})")
    if show_context:
        console.print("[bold]Context[/]")
        for entry in exp.context:
            console.print(
                f" [dim]{entry.role:<10}[/] [cyan]{entry.locator}[/] [dim]{entry.reason}[/]",
                highlight=False,
            )
    u = result.usage
    tokens = (
        f", tokens in/out {u.input_tokens}/{u.output_tokens}" if u.input_tokens is not None else ""
    )
    console.print(
        f"[dim]{len(exp.context)} excerpt(s), {u.llm_calls} LLM call(s), {u.retries} retries"
        f"{tokens}, {u.latency_s:.1f}s[/]"
    )


@app.command(
    epilog=examples(
        "slop explain src/slop_academy/store/retriever.py:rrf_fuse",
        "slop explain src/slop_academy/engines/chain.py:ChainEngine.answer "
        '-q "When does it stop retrying?"',
        "slop explain src/slop_academy/corpus/chunk.py:L120-L160 --context",
        "slop explain src/slop_academy/citations.py --json",
    )
)
def explain(
    target: Annotated[
        str,
        typer.Argument(
            help="A file, path:symbol (Class.method for a method) or path:L10-L40.",
        ),
    ],
    question: Annotated[
        str | None,
        typer.Option("--question", "-q", help="Ask something specific about the code."),
    ] = None,
    source: Annotated[
        str, typer.Option("--source", "-s", help="Corpus source the file belongs to.")
    ] = "repo",
    as_json: Annotated[
        bool, typer.Option("--json", help="Print the explanation, context and result as JSON.")
    ] = False,
    show_context: Annotated[
        bool, typer.Option("--context", help="List the excerpts the model saw, and why.")
    ] = False,
) -> None:
    """Explain a piece of this repository's code, with path:Lx-Ly citations."""
    if question is not None and not question.strip():
        raise typer.BadParameter("the question is empty", param_hint="--question")
    exp = run_explain(target, question.strip() if question else None, source)
    if as_json:
        print(exp.model_dump_json(indent=2))
    else:
        render_explanation(exp, show_context)
    if exp.result.status == "error":
        raise typer.Exit(6)


# --- study REPL -------------------------------------------------------------------------

STUDY_HELP = (
    "Ask anything about LangChain, LangGraph, PydanticAI, ADK, RAG, evals or guardrails.\n"
    "Commands: /engine NAME (switch engine), /engines (list), /context (chunks behind the last "
    "answer), /help, /quit"
)


@app.command(epilog=examples("slop study", "slop study -e langgraph"))
def study(engine: EngineOpt = DEFAULT_ENGINE) -> None:
    """Interactive study REPL with cited answers. Switch engines on the fly."""
    from .engines.base import build_engine
    from .runtime import build_runtime

    vram_preflight()
    with build_runtime(settings()) as rt:
        rt.store.require()
        current = build_engine(engine.value, rt)
        last = None
        console.print(STUDY_HELP, markup=False)
        while True:
            try:
                line = console.input(f"[bold]{current.name}>[/] ").strip()
            except (EOFError, KeyboardInterrupt):
                console.print()
                break
            if not line:
                continue
            if line in ("/quit", "/exit", "/q"):
                break
            if line == "/help":
                console.print(STUDY_HELP, markup=False)
                continue
            if line == "/engines":
                console.print(", ".join(REGISTRY))
                continue
            if line.startswith("/engine"):
                name = line.split(maxsplit=1)[1] if " " in line else ""
                try:
                    current = build_engine(name, rt)
                    console.print(f"switched to {current.name}")
                except SlopError as exc:
                    err.print(f"error: {exc}", markup=False)
                continue
            if line == "/context":
                if last:
                    render_result(last, show_context=True)
                continue
            try:
                last = current.answer(line)
            except SlopError as exc:  # keep the session alive on a failed question
                err.print(f"error: {exc}", markup=False)
                continue
            render_result(last)


# --- screener / progress --------------------------------------------------------------------


def _read_answers(path: Path) -> list[str]:
    """YAML/JSON list, or plain text with answers separated by lines containing only ---."""
    import yaml

    text = path.read_text(encoding="utf-8")
    if path.suffix in (".yaml", ".yml", ".json"):
        return [str(a) for a in yaml.safe_load(text)]
    blocks = [b.strip() for b in "\n".join(text.splitlines()).split("\n---\n")]
    return [b for b in blocks if b]


@app.command(
    epilog=examples(
        "slop screener",
        "slop screener --list",
        "slop screener --resume SESSION_ID",
        "slop screener -q 2 --answers-file answers.txt --json",
        "slop screener --style debugging --style design --difficulty advanced",
        "slop screener --topic tracing --topic vram --style code-reading",
    )
)
def screener(
    resume: Annotated[
        str | None, typer.Option("--resume", "-r", help="Continue a saved session.")
    ] = None,
    questions: Annotated[
        int, typer.Option("--questions", "-q", help="Questions in a new session.")
    ] = 3,
    answers_file: Annotated[
        Path | None, typer.Option("--answers-file", help="Scripted answers instead of typing them.")
    ] = None,
    list_sessions: Annotated[bool, typer.Option("--list", help="List saved sessions.")] = False,
    topic: Annotated[
        list[str] | None,
        typer.Option("--topic", "-t", help="Only these topics (repeatable). Default: all."),
    ] = None,
    style: Annotated[
        list[str] | None,
        typer.Option(
            "--style",
            "-s",
            help="Only these question styles (repeatable): recruiter, technical, debugging, "
            "design, code-reading. Default: all.",
        ),
    ] = None,
    difficulty: Annotated[
        str,
        typer.Option(
            "--difficulty",
            "-d",
            help="basic, intermediate or advanced; auto follows each topic's level.",
        ),
    ] = "auto",
    as_json: JsonOpt = False,
) -> None:
    """Mock screener: questions weighted toward your weak topics, graded against the docs.

    Question styles: recruiter, technical, debugging (a symptom or trace, find the cause),
    design (under stated constraints) and code-reading (a function in this repository).
    Sessions are checkpointed after every step: Ctrl-C, then `slop screener --resume ID`.
    """
    from dataclasses import asdict

    from .runtime import build_runtime
    from .screener.session import (
        PendingPrompt,
        ScreenerSession,
        render_prompt,
        render_summary,
        run_interactive,
        session_options,
    )

    def plain(text: str) -> None:
        console.print(text, markup=False, highlight=False)

    if list_sessions:
        from .screener.session import list_sessions as all_sessions

        with build_runtime(settings()) as rt:
            rows = all_sessions(rt)
        table = Table("session", "status", "asked", "target")
        for r in rows:
            table.add_row(r.session_id, r.status, str(r.questions_asked), str(r.questions_target))
        console.print(table)
        return

    options = session_options(topic, style, difficulty)
    vram_preflight()
    with build_runtime(settings()) as rt:
        rt.store.require()
        if answers_file is None:
            outcome = run_interactive(
                rt,
                resume,
                questions,
                input_fn=lambda prompt: console.input(f"[bold]{prompt}[/]"),
                output_fn=plain,
                options=options,
            )
            if outcome.paused:
                err.print(
                    f"\nsession saved; resume with `slop screener --resume {outcome.session_id}`"
                )
                raise typer.Exit(130)
            return

        answers = _read_answers(answers_file)
        with ScreenerSession(rt) as session:
            if resume:
                session.resume(resume)
                sid = resume
            else:
                sid = session.start(questions, options)
            pending = session.pending(sid)
            for text in answers:
                if not isinstance(pending, PendingPrompt):
                    break
                if not as_json:
                    plain(render_prompt(pending))
                    plain(f"> {text}\n")
                pending = session.answer(sid, text)
        if isinstance(pending, PendingPrompt):
            if as_json:
                print(
                    json.dumps({"session_id": sid, "status": "paused", "pending": pending.prompt})
                )
            else:
                console.print(
                    f"out of scripted answers; resume with `slop screener --resume {sid}`"
                )
            return
        summary = {
            "session_id": sid,
            "status": "complete",
            "mean_score": pending.mean_score,
            "questions": [asdict(q) for q in pending.questions],
        }
        if as_json:
            print(json.dumps(summary, default=str))
        else:
            plain(render_summary(pending))
            plain(f"session id: {sid}")


@app.command(epilog=examples("slop progress", "slop progress --json"))
def progress(as_json: JsonOpt = False) -> None:
    """Per-topic screener scores and the weakest topics."""
    from .services import progress_overview

    overview = progress_overview(settings())
    if as_json:
        print(json.dumps(overview, default=str))
        return

    def row(r: dict | None) -> list[str]:
        if r is None:
            return ["0", "-", "-"]
        mean = f"{r['mean_score']:.1f}" if r["mean_score"] is not None else "-"
        last = r["last_score"]
        return [str(r["attempts"]), mean, str(last if last is not None else "-")]

    table = Table("topic", "level", "attempts", "mean score", "last score")
    for name, r in overview["topics"].items():
        table.add_row(name, overview["levels"][name], *row(r))
    console.print(table)
    styles = Table("question style", "attempts", "mean score", "last score")
    for name, r in overview["styles"].items():
        styles.add_row(name, *row(r))
    console.print(styles)
    console.print(
        f"weak spots: {', '.join(overview['weak_spots'])} (the screener picks these more often)"
    )


# --- curriculum ---------------------------------------------------------------------


class LabStatus(StrEnum):
    not_started = "not-started"
    attempted = "attempted"
    done = "done"


@app.command(
    epilog=examples(
        "slop curriculum",
        "slop curriculum 7",
        "slop curriculum 7 --set attempted",
    )
)
def curriculum(
    lab: Annotated[
        str | None, typer.Argument(help="A lab number (7, 07 or lab07) to show or update.")
    ] = None,
    set_status: Annotated[
        LabStatus | None, typer.Option("--set", "-s", help="Mark the lab with this status.")
    ] = None,
    as_json: JsonOpt = False,
) -> None:
    """The labs in recommended order, your status on each, and the experiments named after them.

    Name an eval run `labNN-something` (`slop eval run -x lab07-first-try`) and it is listed
    under lab NN.
    """
    from . import curriculum as cur

    s = settings()
    if set_status is not None and lab is None:
        raise cur.CurriculumError("--set needs a lab number", hint="`slop curriculum 7 --set done`")
    plan = cur.load(s)
    if lab is None:
        if as_json:
            print(json.dumps(plan.to_dict(), indent=2, default=str))
            return
        _print_curriculum(plan)
        return
    number = cur.parse_lab(lab)
    if plan.lab(number) is None:
        raise cur.CurriculumError(f"there is no lab {number:02d}", hint="see `slop curriculum`")
    if set_status is not None:
        cur.set_status(s.progress_db, number, set_status.value)
        plan = cur.load(s)
    item = plan.lab(number)
    assert item is not None
    if as_json:
        print(json.dumps(cur.lab_dict(item), indent=2, default=str))
        return
    if set_status is not None:
        console.print(f"lab {item.code} marked {item.status_label.lower()}")
    _print_lab(item)


_STATUS_STYLE = {"not-started": "", "attempted": "bold yellow", "done": "bold green"}


def _print_curriculum(plan) -> None:
    table = Table("lab", "title", "status", "experiments", show_lines=False)
    for i, stage in enumerate(plan.stages, 1):
        table.add_row("", f"[bold]Stage {i}: {stage.title}[/]", "", "", end_section=False)
        for lab in stage.labs:
            style = _STATUS_STYLE[lab.status]
            status = f"[{style}]{lab.status_label}[/]" if style else lab.status_label
            table.add_row(lab.code, lab.title, status, str(len(lab.experiments) or ""))
        table.add_section()
    console.print(table)
    counts = plan.counts()
    console.print(
        f"{counts['done']} of {len(plan.labs)} done, {counts['attempted']} attempted",
        highlight=False,
    )
    nxt = plan.next_lab()
    if nxt is not None:
        console.print(f"next: lab {nxt.code}, {nxt.title} (docs/{nxt.path})", highlight=False)


def _print_lab(lab) -> None:
    console.print(f"[bold]Lab {lab.code}: {lab.title}[/]", highlight=False)
    console.print(f"stage:   {lab.stage}", highlight=False)
    console.print(f"status:  {lab.status_label}", highlight=False)
    console.print(f"lab:     docs/{lab.path}", highlight=False)
    if lab.note:
        console.print(f"note:    {lab.note}", highlight=False)
    for d in lab.guide:
        console.print(f"guide:   docs/{d.path}", highlight=False)
    for d in lab.reading:
        console.print(f"source:  docs/{d.path}", highlight=False)
    if lab.solution and lab.status != "not-started":
        console.print(f"notes:   docs/{lab.solution}", highlight=False)
    if lab.experiments:
        table = Table("experiment", "run", "created", "engine", "dataset")
        for e in lab.experiments:
            table.add_row(
                e.name,
                e.run,
                e.created[:16].replace("T", " "),
                ", ".join(e.labels),
                ", ".join(e.datasets),
            )
        console.print(table)
    else:
        console.print(
            f"no experiments yet: name a run after the lab, for example "
            f"`slop eval run -x lab{lab.code}-first-try`",
            highlight=False,
            markup=False,
        )


# --- evals ------------------------------------------------------------------------------


def _eval_settings(model: str | None) -> Settings:
    """Settings with the chat model overridden. The judge stays what it was, so every
    configuration in a comparison is graded by the same judge rather than by itself."""
    from .config import ModelSpec
    from .errors import ConfigError

    s = settings()
    if not model:
        return s
    try:
        ModelSpec(model)
    except ValueError as exc:
        raise ConfigError(str(exc)) from exc
    return s.model_copy(update={"chat_model": model, "judge_model": s.judge_model or s.chat_model})


def _judge_for(s: Settings, enabled: bool):
    if not enabled:
        return None
    from .llm import pydantic_ai_model

    return pydantic_ai_model(s.judge, s)


def _short(model: str) -> str:
    return model.split(":", 1)[1] if ":" in model else model


def judge_failure_line(results: list[dict]) -> tuple[str | None, bool]:
    """(message, fatal) for judge failures across results: fatal when the judge scored no
    case at all, which means the judge itself is broken, not one flaky call."""
    failed = [r for res in results for r in res["cases"] if r.get("judge_error")]
    if not failed:
        return None, False
    judged = [
        r
        for res in results
        for r in res["cases"]
        if r.get("status") == "answered" and r.get("answer") is not None
    ]
    reasons = sorted({r["judge_error"] for r in failed})
    msg = f"judge failed on {len(failed)} of {len(judged)} answered cases: {reasons[0]}"
    if len(reasons) > 1:
        msg += f" (and {len(reasons) - 1} other reason(s), see the report)"
    return msg, len(failed) >= len(judged)


def report_judge_failures(results: list[dict]) -> None:
    msg, fatal = judge_failure_line(results)
    if msg is None:
        return
    if fatal:
        err.print(f"error: {msg}", markup=False, highlight=False)
        raise typer.Exit(6)
    err.print(f"[yellow]warning:[/] {msg}", highlight=False)


@eval_app.command(
    "run",
    epilog=examples(
        "slop eval run",
        "slop eval run -e langgraph -n 5",
        "slop eval run -d redteam -e adk",
        "slop eval run --retrieval-only -k 8",
        "slop eval run --model ollama:qwen3:8b -n 10 --json",
        'slop eval run -x reranker-v1 --note "cross-encoder on top of RRF"',
    ),
)
def eval_run(
    engine: EngineOpt = DEFAULT_ENGINE,
    dataset: Annotated[
        str, typer.Option("--dataset", "-d", help="golden, redteam or a path.")
    ] = "golden",
    limit: LimitOpt = None,
    case: Annotated[
        list[str] | None,
        typer.Option("--case", help="Only these case ids (repeatable; globs like 'hm-*' work)."),
    ] = None,
    judge: Annotated[
        bool, typer.Option(help="Score faithfulness and coverage with the LLM judge.")
    ] = True,
    model: Annotated[
        str | None, typer.Option("--model", help="Override the chat model (provider:model).")
    ] = None,
    check: Annotated[
        bool, typer.Option("--check", help="Fail if metrics regressed vs the baseline.")
    ] = False,
    save_baseline: Annotated[
        bool, typer.Option("--save-baseline", help="Record this run as the baseline.")
    ] = False,
    retrieval_only: Annotated[
        bool, typer.Option("--retrieval-only", help="Score retrieval only; no model calls.")
    ] = False,
    top_k: TopKOpt = None,
    budget: Annotated[
        float | None,
        typer.Option(
            "--budget",
            help="Most this run may spend (USD at the price table's prices): refuse it if the "
            "projection is over, stop it when the spend gets there.",
        ),
    ] = None,
    experiment: ExperimentOpt = None,
    note: NoteOpt = None,
    as_json: Annotated[
        bool, typer.Option("--json", help="Print the run's summary and report paths as JSON.")
    ] = False,
) -> None:
    """Run one engine over an eval dataset and write JSON and markdown reports.

    Every report carries a record of what produced it (git commit, settings, dataset version);
    --experiment names it. --check fails only when a metric's drop against the baseline has a
    paired 95% interval that excludes zero. --budget (or SLOP_EVAL_BUDGET_USD) projects the
    cost from an earlier run of the same engine and dataset before any model is called, and
    stops the run once its spend leaves no room for another case.
    """
    from .errors import BudgetExceeded
    from .evals.cost import run_cost
    from .evals.experiments import experiment_record
    from .evals.prices import load_prices
    from .evals.report import load_baseline, regressions, summary_table, update_baseline
    from .evals.runner import run_eval, write_run
    from .runtime import build_runtime

    s = _eval_settings(model)
    if top_k:
        s = s.model_copy(update={"top_k": top_k})
    if budget is not None:
        s = s.model_copy(update={"eval_budget_usd": budget})
    engine_name = engine.value
    label = f"{engine_name}@{_short(model)}" if model else engine_name
    if retrieval_only:
        label = f"retrieval@k{s.top_k}"
    prices = load_prices(s.prices_file)
    guard = None
    if s.eval_budget_usd is not None and not retrieval_only:
        # Before anything loads or calls a model: a refused run costs nothing.
        guard = _budget_guard(s, prices, dataset, label, limit, case, judge, experiment)
    vram_preflight(s)
    judge_model = None if retrieval_only else _judge_for(s, judge)
    judge_eval = None
    if guard is not None and judge_model is not None:
        from .evals.judge import JudgeEvaluator

        judge_eval = guard.judge = JudgeEvaluator(model=judge_model)
    with build_runtime(s) as rt:
        rt.store.require()
        result = run_eval(
            rt,
            engine_name,
            dataset,
            limit=limit,
            judge_model=judge_model,
            case_ids=case,
            label=label,
            retrieval_only=retrieval_only,
            judge_evaluator=judge_eval,
            case_hook=guard,
        )
    result["cost"] = run_cost(result, prices)
    record = experiment_record(s, [dataset], name=experiment, note=note)
    if guard is not None:
        result["budget"] = guard.summary()
    if result.get("stopped"):
        # The record says so too: `slop eval list` and `slop eval diff` read it.
        record["stopped"] = {**result["stopped"], **((guard.stopped or {}) if guard else {})}
    out = write_run(result, s.runs_dir, experiment=record)
    found = regressions(result, load_baseline()) if check else []
    if as_json:
        print(
            json.dumps(
                {
                    "run": out.name,
                    "label": result.get("label"),
                    "experiment": experiment,
                    "summary": result["summary"],
                    "report_md": str(out / "report.md"),
                    "report_json": str(out / "report.json"),
                    "regressions": found,
                },
                indent=2,
                default=str,
            )
        )
    else:
        console.print(summary_table([result]), markup=False)
        print(f"report: {out / 'report.md'}")
        print(f"run: {out.name}" + (f"  experiment: {experiment}" if experiment else ""))
    if result.get("stopped"):
        raise BudgetExceeded(
            f"run stopped by its budget: {result['stopped']['reason']}; "
            f"{result['stopped']['skipped']} cases skipped",
            hint=f"the report is marked as partial: {out / 'report.md'}",
        )
    if save_baseline:
        err.print(f"baseline updated: {update_baseline([result])}")
    for r in found:
        err.print(f"regression: {r}")
    if found:
        raise typer.Exit(7)
    report_judge_failures([result])


def _budget_guard(s: Settings, prices, dataset, label, limit, case, judge, experiment):
    """Project the run's cost and refuse it when over budget; else the guard that keeps it
    under. The models that bill are the chat model and, on a golden set, the judge."""
    from .evals.cost import BudgetGuard, preflight
    from .evals.datasets import GoldenSet
    from .evals.runner import select_cases
    from .services import reference_estimate

    ds, cases = select_cases(dataset, limit, case)
    judge_model = str(s.judge) if judge and isinstance(ds, GoldenSet) else None
    models = [s.chat_model] + ([judge_model] if judge_model else [])
    estimate = reference_estimate(
        s, ds.name, label, s.chat_model, judge_model, prices, experiment=experiment
    )
    projected = preflight(s.eval_budget_usd, len(cases), estimate, models, prices)
    err.print(
        f"budget ${s.eval_budget_usd:.4f}: projected ${projected:.4f} for {len(cases)} cases "
        + (f"(from {estimate.source}, " if estimate else "(")
        + f"prices as of {prices.as_of})",
        markup=False,
        highlight=False,
    )
    return BudgetGuard(
        limit=s.eval_budget_usd,
        prices=prices,
        chat_model=s.chat_model,
        judge_model=judge_model,
        estimate=estimate,
    )


@eval_app.command(
    "list", epilog=examples("slop eval list", "slop eval list -n 10", "slop eval list --json")
)
def eval_list(limit: LimitOpt = None, as_json: JsonOpt = False) -> None:
    """List eval runs and comparisons (newest first) with their headline metrics."""
    from dataclasses import asdict

    from .services import list_eval_runs

    runs = list_eval_runs(settings())[: limit or None]
    if as_json:
        print(json.dumps([asdict(r) for r in runs], indent=2, default=str))
        return
    if not runs:
        console.print("no eval runs yet (try `slop eval run -n 5`)")
        return
    table = Table("run", "experiment", "created", "engine", "model", "dataset", "cases", "headline")
    for r in runs:
        exp = (r.experiment or "-") + (f" ({r.note})" if r.note else "")
        if r.dirty:
            exp += " [dim]dirty[/]"
        if r.stopped:
            exp += " [yellow]stopped[/]"
        heads = []
        for key, metrics in r.headline.items():
            vals = ", ".join(f"{m}={v:.2f}" for m, v in metrics.items() if v is not None)
            heads.append(f"{key.split('/')[0]}: {vals}" if r.kind == "compare" else vals)
        table.add_row(
            r.name,
            exp,
            r.created[:16].replace("T", " "),
            ", ".join(r.labels),
            ", ".join(_short(m) for m in r.models) or "-",
            ", ".join(r.datasets),
            str(r.cases),
            "\n".join(heads),
        )
    console.print(table)


@eval_app.command(
    "diff",
    epilog=examples(
        "slop eval diff 20260101-120000-chain-golden 20260102-090000-chain-golden",
        "slop eval diff RUN_A RUN_B --json | jq .diffs[0].metrics",
    ),
)
def eval_diff(
    run_a: Annotated[str, typer.Argument(help="Run name from `slop eval list` (the before).")],
    run_b: Annotated[str, typer.Argument(help="Run name from `slop eval list` (the after).")],
    as_json: JsonOpt = False,
) -> None:
    """Compare two runs: paired metric differences with intervals, and the checks that flipped."""
    from .evals.report import render_diff
    from .services import diff_eval_runs

    out = diff_eval_runs(settings(), run_a, run_b)
    if as_json:
        print(json.dumps(out, indent=2, default=str))
        return
    for d in out["diffs"]:
        console.print(render_diff(d, run_a, run_b), markup=False)
    if out["settings_changed"]:
        console.print("Settings that differ (A -> B):")
        for key, (va, vb) in out["settings_changed"].items():
            console.print(f"  {key}: {va!r} -> {vb!r}", markup=False)
    if out["dataset_changed"]:
        console.print(
            f"[yellow]warning:[/] the dataset changed between the runs "
            f"({', '.join(out['dataset_changed'])}); only shared case ids were paired"
        )


@eval_app.command(
    "cost",
    epilog=examples(
        "slop eval cost lab32-accounting",
        "slop eval cost lab32-accounting --project google:gemini-2.5-flash "
        "--project anthropic:claude-haiku-4-5",
        "slop eval cost 20260101-120000-chain-golden --all-models",
    ),
)
def eval_cost(
    name: Annotated[
        str, typer.Argument(help="An experiment name, or a run from `slop eval list`.")
    ],
    project: Annotated[
        list[str] | None,
        typer.Option("--project", "-p", help="Price the same tokens on this model (repeatable)."),
    ] = None,
    all_models: Annotated[
        bool, typer.Option("--all-models", help="Project onto every model in the price table.")
    ] = False,
    as_json: JsonOpt = False,
) -> None:
    """Tokens and cost of every run of an experiment, engine and judge apart, and what the
    same tokens would cost on other models."""
    from .evals.cost import project as project_cost
    from .evals.cost import rollup
    from .evals.prices import load_prices
    from .services import experiment_costs

    s = settings()
    prices = load_prices(s.prices_file)
    runs = experiment_costs(s, name, prices)
    total = rollup([r["cost"] for r in runs])
    targets = list(project or [])
    if all_models:
        targets += [m for m in prices.models if not m.endswith(":*") and m not in targets]
    projections = [project_cost(total, m, prices) for m in targets]
    if as_json:
        print(
            json.dumps(
                {"name": name, "runs": runs, "total": total, "projections": projections},
                indent=2,
                default=str,
            )
        )
        return
    table = Table(
        "run",
        "engine / dataset",
        "cases",
        "engine in",
        "engine out",
        "judge in",
        "judge out",
        f"cost {prices.currency}",
    )
    for r in runs:
        c = r["cost"]
        cases = str(r["cases"])
        if r["stopped"]:
            cases = f"{r['cases'] - r['stopped']['skipped']} of {cases} (stopped)"
        table.add_row(
            r["run"],
            f"{r['label']} / {r['dataset']}",
            cases,
            _tokens(c["engine"]),
            f"{c['engine']['output']:,}",
            _tokens(c["judge"]) if c["judge"]["model"] else "-",
            f"{c['judge']['output']:,}" if c["judge"]["model"] else "-",
            _money(c),
        )
    if len(runs) > 1:
        table.add_row(
            "total",
            "",
            "",
            _tokens(total["engine"]),
            f"{total['engine']['output']:,}",
            _tokens(total["judge"]),
            f"{total['judge']['output']:,}",
            _money(total),
        )
    console.print(table)
    console.print(
        f"engine: {', '.join(sorted({r['chat_model'] or '-' for r in runs}))}; judge: "
        f"{total['judge']['model'] or 'off'}; prices as of {prices.as_of}",
        markup=False,
    )
    if total["lower_bound"]:
        console.print(
            f"{total['engine']['unknown']} engine and {total['judge']['unknown']} judge rows "
            "ran without token counts: the costs are lower bounds (>=).",
            markup=False,
        )
    if total["unpriced"]:
        console.print(f"not in the price table: {', '.join(total['unpriced'])}", markup=False)
    if projections:
        proj = Table("same tokens on", "engine", "judge", "total")
        for p in projections:
            proj.add_row(
                p["model"], *(_amount(p[k], p["lower_bound"]) for k in ("engine", "judge", "total"))
            )
        console.print(proj)
        console.print(
            f"Prices as of {prices.as_of}. A projection reuses these runs' token counts; other "
            "tokenizers count the same text differently and other models answer at other "
            "lengths, so it is an estimate (a floor for a wordier model).",
            markup=False,
        )


def _tokens(side: dict) -> str:
    return f"{side['input']:,}" + (f" (+{side['unknown']} rows ?)" if side["unknown"] else "")


def _amount(value: float | None, lower_bound: bool) -> str:
    if value is None:
        return "unknown"
    return (">= " if lower_bound else "") + f"{value:.4f}"


def _money(cost: dict) -> str:
    return _amount(cost["total"], cost["lower_bound"])


@eval_app.command("synth", epilog=examples("slop eval synth", "slop eval synth -n 20 -s langchain"))
def eval_synth(
    n: Annotated[
        int, typer.Option("--limit", "-n", help="How many chunks to sample (one draft each).")
    ] = 10,
    seed: Annotated[int, typer.Option(help="Sampling seed.")] = 7,
    source: Annotated[str | None, typer.Option("--source", "-s")] = None,
) -> None:
    """Draft golden-set candidates from sampled chunks, for you to curate."""
    import yaml

    from .evals.synth import synthesize
    from .runtime import build_runtime

    vram_preflight()
    with build_runtime(settings()) as rt:
        rt.store.require()
        drafts, context = synthesize(rt, n=n, seed=seed, source=source)
    s = settings()
    s.runs_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"-{source}" if source else ""
    out = s.runs_dir / f"drafts-seed{seed}{suffix}.yaml"
    # The excerpt each draft came from goes in too (under `chunks`, ignored by the loader), so
    # the review can check every question and key point against its source text.
    data = {
        "kind": "golden",
        **drafts.model_dump(exclude_defaults=False),
        "chunks": {
            draft_id: c.model_dump(include={"id", "source", "path", "heading", "text"})
            for draft_id, c in context.items()
        },
    }
    out.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")
    console.print(f"{len(drafts.cases)} drafts written to {out}; review them before adding any")


@app.command(
    epilog=examples(
        "slop compare -n 8",
        "slop compare -e chain -e langgraph -d golden --no-judge",
        "slop compare -n 5 --model ollama:slop-qwen3-4b-instruct --model ollama:qwen3:8b",
    )
)
def compare(
    engine: Annotated[
        list[EngineName] | None,
        typer.Option("--engine", "-e", help="Engines to include (repeatable; default: all)."),
    ] = None,
    dataset: Annotated[list[str] | None, typer.Option("--dataset", "-d")] = None,
    limit: Annotated[
        int | None, typer.Option("--limit", "-n", help="Golden cases per engine.")
    ] = None,
    judge: Annotated[bool, typer.Option(help="Use the LLM judge on the golden set.")] = True,
    model: Annotated[
        list[str] | None,
        typer.Option("--model", help="Chat model configs to compare (repeatable)."),
    ] = None,
    save_baseline: Annotated[bool, typer.Option("--save-baseline")] = False,
    experiment: ExperimentOpt = None,
    note: NoteOpt = None,
) -> None:
    """Run engines (and optionally several chat models) over the eval sets side by side."""
    from .engines.base import engine_class
    from .errors import ConfigError
    from .evals.experiments import experiment_record
    from .evals.report import summary_table, update_baseline
    from .evals.runner import run_eval, write_compare
    from .runtime import build_runtime

    engines = [e.value for e in engine] if engine else list(REGISTRY)
    runnable = []
    for name in engines:
        try:
            engine_class(name)
            runnable.append(name)
        except ConfigError as exc:
            err.print(f"[yellow]skipping[/] {name}: {exc}")
    datasets = dataset or ["golden", "redteam"]
    results = []
    for m in model or [None]:
        s = _eval_settings(m)
        vram_preflight(s)
        with build_runtime(s) as rt:
            rt.store.require()
            for name in runnable:
                for ds in datasets:
                    label = f"{name}@{_short(m)}" if m else name
                    console.print(f"running {label} on {ds} ...")
                    results.append(
                        run_eval(
                            rt,
                            name,
                            ds,
                            # Red-team cases are cheap (most never reach a model): run them all.
                            limit=limit if ds != "redteam" else None,
                            label=label,
                            judge_model=_judge_for(s, judge and ds != "redteam"),
                        )
                    )
    s = settings()
    record = experiment_record(s, datasets, name=experiment, note=note)
    out = write_compare(results, s.runs_dir, experiment=record)
    for kind in ("golden", "redteam"):
        subset = [r for r in results if r["kind"] == kind]
        if subset:
            console.print(summary_table(subset), markup=False)
    print(f"report: {out / 'compare.md'}")
    print(f"run: {out.name}" + (f"  experiment: {experiment}" if experiment else ""))
    if save_baseline:
        console.print(f"baseline updated: {update_baseline(results)}")
    report_judge_failures(results)


@app.command(
    epilog=examples("slop serve", "slop serve --port 9000", "SLOP_WEB_PORT=9000 slop serve")
)
def serve(
    host: Annotated[
        str | None, typer.Option("--host", help="Interface to bind (default: 127.0.0.1).")
    ] = None,
    port: Annotated[int | None, typer.Option("--port", "-p", help="Port (default: 8420).")] = None,
) -> None:
    """Run the web app: study, compare, screener, progress, curriculum, evals and system screens."""
    import uvicorn

    from .web.app import create_app

    s = settings()
    host = host or s.web_host
    port = port or s.web_port
    if host != s.web_host:
        s = s.model_copy(update={"web_host": host})
    err.print(f"Slop Academy is running at http://{host}:{port}/ (Ctrl-C stops it)")
    if host in ("0.0.0.0", "::"):
        err.print(
            "listening on every interface: requests are only answered for localhost, 127.0.0.1 "
            "and the names in SLOP_WEB_ALLOWED_HOSTS",
            highlight=False,
        )
    uvicorn.run(create_app(s), host=host, port=port, log_level="warning")


def main() -> None:
    debug = "--debug" in sys.argv
    if not debug:
        import warnings

        # Framework deprecation and "experimental feature" notices are not actionable for users.
        warnings.filterwarnings("ignore", category=UserWarning, module=r"google\.adk.*")
        warnings.filterwarnings("ignore", category=DeprecationWarning)
    try:
        rv = app(standalone_mode=False)
    except SlopError as exc:
        if debug:
            raise
        err.print(f"error: {exc}", markup=False, highlight=False)
        sys.exit(exc.exit_code)
    except (KeyboardInterrupt, typer.Abort):
        err.print("interrupted")
        sys.exit(130)
    except typer.Exit as exc:
        sys.exit(exc.exit_code)
    except typer.TyperException as exc:
        if type(exc).__name__ == "NoArgsIsHelpError":
            sys.exit(0)  # help for a bare command or group has already been printed
        exc.show()
        sys.exit(exc.exit_code)
    sys.exit(rv if isinstance(rv, int) else 0)


if __name__ == "__main__":
    main()
