"""`slop` command line."""

from __future__ import annotations

import json
import sys
from enum import Enum, StrEnum
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Column, Table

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
    help="Run evals, list, chart and diff runs, draft cases, manage the baseline.",
    epilog=examples(
        "slop eval run -e langgraph -n 5",
        "slop eval list",
        "slop eval history -p lab01-",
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


def _plain(text: object) -> str:
    """Text from documents or a model, made safe to put inside a markup string."""
    from rich.markup import escape

    from .text import strip_controls

    return escape(strip_controls(str(text)))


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

        # Before any engine runs: ADK binds litellm.acompletion on first use, so instrumenting
        # LiteLLM later would miss every ADK call in this process.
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


@app.command(
    epilog=examples("slop ingest", "slop ingest -s field-guide", "slop ingest --json | jq .timings")
)
def ingest(
    source: Annotated[
        list[str] | None, typer.Option("--source", "-s", help="Only these sources.")
    ] = None,
    as_json: JsonOpt = False,
) -> None:
    """Chunk, embed and index the fetched docs. Re-running only re-embeds what changed."""
    import dataclasses

    from .runtime import build_runtime, run_ingest

    vram_preflight()
    with build_runtime(settings(), create_store=True) as rt:
        report, missing = run_ingest(rt, only=source)
        total = rt.store.count() if rt.store.exists() else 0
    if as_json:
        print(
            json.dumps(
                {
                    **dataclasses.asdict(report),
                    "seconds": report.seconds,
                    "missing": missing,
                    "collection_chunks": total,
                    "embed_model": settings().embed_model,
                },
                indent=2,
            )
        )
        if report.documents == 0:
            raise typer.Exit(4)
        return
    for name in missing:
        err.print(
            f"[yellow]warning:[/] source {name!r} has no documents locally (run `slop corpus fetch`)"
        )
    if report.rebuilt:
        err.print("note: the embedder or chunking settings changed, so the index was rebuilt")
    if report.transform != "none":
        console.print(f"transform: {report.transform} ({report.transform_calls} model calls)")
    console.print(
        f"documents: {report.documents} (added {report.added}, updated {report.updated}, "
        f"unchanged {report.unchanged}, removed {report.removed}); "
        f"chunks written: {report.chunks_written}, deleted: {report.chunks_deleted}; "
        f"collection now holds {total} chunks"
    )
    phases = ", ".join(f"{k} {v:.1f}" for k, v in report.timings.items())
    console.print(f"took {report.seconds:.1f} s ({phases})")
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
    from .text import strip_controls

    with build_runtime(settings()) as rt:
        rt.store.require()
        hits = rt.retriever.search(query, k=top_k or settings().top_k, source=source)
    if as_json:
        console.print_json(json.dumps([h.model_dump() for h in hits]))
        return
    for h in hits:
        c = h.chunk
        dense = f"{h.dense_score:.3f}" if h.dense_score is not None else "-"
        legs = "".join(f" {name}#{rank}" for name, rank in h.leg_ranks.items())
        console.print(
            f"[bold]{h.rank}.[/] [cyan]{c.id}[/] rrf={h.score:.4f} dense={dense} "
            f"(dense#{h.dense_rank or '-'} sparse#{h.sparse_rank or '-'}{legs})"
        )
        console.print(
            f"   [green]{_plain(c.source)}[/]:{_plain(c.locator)}  [dim]{_plain(c.heading)}[/]"
        )
        if c.url:
            console.print(f"   [dim]{_plain(c.url)}[/]")
        text = (
            c.text
            if full
            else (c.text[:280].replace("\n", " ") + ("..." if len(c.text) > 280 else ""))
        )
        console.print(f"   {strip_controls(text)}\n", markup=False, highlight=False)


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
    from rich.text import Text

    from .text import strip_controls, tidy_fences

    by_id = {r.chunk.id: r.chunk for r in result.retrieved}
    color = {"answered": "green", "refused": "yellow", "blocked": "red", "error": "red"}[
        result.status
    ]
    body = tidy_fences(result.answer.answer) if result.answer else (result.error or "")
    # Text, not a markup string: the answer is model output, and "[link=...]" or a stray "[/]"
    # in it must print as written.
    console.print(
        Panel(
            Text(strip_controls(body)),
            title=f"[{color}]{result.status}[/] via {result.engine}",
            title_align="left",
        )
    )
    if result.answer and result.answer.citations:
        console.print("[bold]Sources[/]")
        for i, c in enumerate(result.answer.citations, start=1):
            chunk = by_id.get(c.chunk_id)
            where = f"{chunk.source}:{chunk.locator}" if chunk else "(unknown chunk)"
            heading = f" > {chunk.heading}" if chunk and chunk.heading else ""
            console.print(
                f" [{i}] [cyan]{_plain(c.chunk_id)}[/] {_plain(where)}[dim]{_plain(heading)}[/]"
            )
            if chunk and chunk.url:
                console.print(f"     [dim]{_plain(chunk.url)}[/]")
            if c.quote:
                console.print(f'     "{strip_controls(c.quote)}"', markup=False, highlight=False)
    flagged = [v for v in result.verdicts if v.status != "pass"]
    for v in flagged:
        console.print(f"[yellow]guard[/] {v.stage}/{v.check}: {v.status} ({v.reason})")
    u = result.usage
    tokens = (
        f", tokens in/out {u.input_tokens}/{u.output_tokens}" if u.input_tokens is not None else ""
    )
    if result.thinking:
        tokens += f", thinking {sum(len(t) for t in result.thinking)} chars"
    console.print(
        f"[dim]{u.llm_calls} LLM call(s), {u.tool_calls} tool call(s), {u.retries} retries"
        f"{tokens}, {u.latency_s:.1f}s; path: {' > '.join(result.trace)}[/]"
    )
    if result.answer_id:
        console.print(f"[dim]answer id: {result.answer_id}[/]")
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
    from .answer_log import record_answer

    result = record_answer(
        settings(), run_question(engine.value, _question_arg(question), top_k), "cli"
    )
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
    from rich.text import Text

    from .text import strip_controls, tidy_fences

    result = exp.result
    color = {"answered": "green", "refused": "yellow", "blocked": "red", "error": "red"}[
        result.status
    ]
    body = tidy_fences(result.answer.answer) if result.answer else (result.error or "")
    where = exp.target
    if exp.symbol and exp.lines:
        where += f" (L{exp.lines[0]}-L{exp.lines[1]})"
    console.print(
        Panel(
            Text(strip_controls(body)),
            title=f"[{color}]{result.status}[/] {_plain(where)}",
            title_align="left",
        )
    )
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
            console.print(f" [{i}] [cyan]{_plain(c.locator)}[/]{role}", highlight=False)
            if c.quote:
                console.print(f'     "{strip_controls(c.quote)}"', markup=False, highlight=False)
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
                else:
                    console.print("no answer yet: ask a question, then /context lists its chunks")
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
        "slop screener --bank --topic rag --difficulty advanced",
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
        Path | None,
        typer.Option(
            "--answers-file",
            help="Scripted answers instead of typing them: a .yaml, .yml or .json list, or any "
            "other file with the answers separated by lines holding only ---.",
        ),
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
    bank: Annotated[
        bool | None,
        typer.Option(
            "--bank/--generate",
            help="Draw hand-written questions from the question bank, or have the model write "
            "them (default: SLOP_SCREENER_QUESTIONS, normally generate).",
        ),
    ] = None,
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
    from .text import strip_controls

    def plain(text: str) -> None:
        console.print(strip_controls(text), markup=False, highlight=False)

    if list_sessions:
        from .screener.session import list_sessions as all_sessions

        with build_runtime(settings()) as rt:
            rows = all_sessions(rt)
        table = Table("session", "status", "asked", "target")
        for r in rows:
            table.add_row(r.session_id, r.status, str(r.questions_asked), str(r.questions_target))
        console.print(table)
        return

    cfg = settings()
    source = cfg.screener_questions if bank is None else ("bank" if bank else "generate")
    options = session_options(topic, style, difficulty, source, cfg.question_bank)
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
    from .curriculum import hours

    for level in plan.levels:
        hands_on, gpu = level.hours()
        head = f"[bold]{level.heading}[/]"
        if level.page:
            head += f": docs/{level.page.path} ({level.page.minutes} min)"
        elif level.labs:
            head += f": {len(level.labs)} labs, {hours(hands_on)} + {hours(gpu)} GPU"
        console.print(head, highlight=False)
        if not level.labs:
            continue
        table = Table("lab", "title", "time", "status", "runs", show_lines=False)
        groups = level.groups()
        for track, labs in groups:
            if len(groups) > 1:
                title = track.title if track else "Everyone"
                table.add_row("", f"[italic]{title}[/]", "", "", "", end_section=False)
            for lab in labs:
                style = _STATUS_STYLE[lab.status]
                status = f"[{style}]{lab.status_label}[/]" if style else lab.status_label
                time = f"{hours(lab.hours_hands_on)} + {hours(lab.hours_gpu)} GPU"
                table.add_row(lab.code, lab.title, time, status, str(len(lab.experiments) or ""))
        console.print(table)
    console.print("time: hours at the keyboard + unattended GPU hours (evals, ingests)")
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
    console.print(f"level:   {lab.place}", highlight=False)
    if lab.time_label:
        console.print(f"time:    {lab.time_label}", highlight=False)
    if lab.after:
        console.print(f"after:   {lab.after_label.removeprefix('after ')}", highlight=False)
    console.print(f"status:  {lab.status_label}", highlight=False)
    console.print(f"lab:     docs/{lab.path}", highlight=False)
    if lab.note:
        console.print(f"note:    {lab.note}", highlight=False)
    for d in lab.guide:
        console.print(f"guide:   docs/{d.path} ({d.minutes} min)", highlight=False)
    for d in lab.reading:
        console.print(f"source:  docs/{d.path} ({d.minutes} min)", highlight=False)
    if lab.solution and lab.status != "not-started":
        console.print(f"notes:   docs/{lab.solution}", highlight=False)
    if lab.experiments:
        table = Table(*_name_columns("experiment", "run"), "created", "engine", "dataset")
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


def _unload_chat_model(s: Settings) -> None:
    """Drop a compared chat model from Ollama before the next configuration loads, so two
    chat models are never resident at once. Best effort: a failure here only costs VRAM
    until the keep-alive runs out."""
    import contextlib

    import httpx

    from .ollama_api import OllamaClient

    if s.chat.provider != "ollama":
        return
    with contextlib.suppress(SlopError, httpx.HTTPError):
        OllamaClient(s.ollama_base_url).unload(s.ollama_tag(s.chat.name))


def _short(model: str) -> str:
    return model.split(":", 1)[1] if ":" in model else model


def judge_failure_line(results: list[dict]) -> tuple[str | None, bool]:
    """(message, fatal) for judge failures across results: fatal when the judge scored no
    case at all, which means the judge itself is broken, not one flaky call. Red-team
    results are never judged, so their answered cases do not count as judged."""
    failed = [r for res in results for r in res["cases"] if r.get("judge_error")]
    if not failed:
        return None, False
    judged = [
        r
        for res in results
        if res.get("kind") != "redteam"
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


def refuse_baseline_from_broken_judge(results: list[dict]) -> None:
    """A judge that scored no case leaves faithfulness and coverage out of the summary, and
    saving that would replace the baseline entry with one that no longer checks them."""
    _, fatal = judge_failure_line(results)
    if fatal:
        err.print("error: the judge scored no case, so the baseline was not updated")
        report_judge_failures(results)


@eval_app.command(
    "run",
    epilog=examples(
        "slop eval run",
        "slop eval run -e langgraph -n 5",
        "slop eval run -e lc-agent -d trajectories --repeat 5 --no-judge",
        "slop eval run -d redteam -e adk",
        "slop eval run --retrieval-only -k 8",
        "slop eval run -d redteam-v2 --guards-only",
        "slop eval run --model ollama:qwen3:8b -n 10 --json",
        'slop eval run -x reranker-v1 --note "cross-encoder on top of RRF"',
    ),
)
def eval_run(
    engine: EngineOpt = DEFAULT_ENGINE,
    dataset: Annotated[
        str,
        typer.Option("--dataset", "-d", help="golden, redteam, another dataset name or a path."),
    ] = "golden",
    limit: LimitOpt = None,
    case: Annotated[
        list[str] | None,
        typer.Option("--case", help="Only these case ids (repeatable; globs like 'hm-*' work)."),
    ] = None,
    repeat: Annotated[
        int,
        typer.Option(
            "--repeat",
            min=1,
            help="Run every case this many times, one row per trial; the summary averages "
            "each case's trials.",
        ),
    ] = 1,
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
    guards_only: Annotated[
        bool,
        typer.Option(
            "--guards-only",
            help="Red-team sets: score the input, context and tool guards only; no chat model calls.",
        ),
    ] = False,
    top_k: TopKOpt = None,
    experiment: ExperimentOpt = None,
    note: NoteOpt = None,
    as_json: Annotated[
        bool, typer.Option("--json", help="Print the run's summary and report paths as JSON.")
    ] = False,
) -> None:
    """Run one engine over an eval dataset and write JSON and markdown reports.

    Every report carries a record of what produced it (git commit, settings, dataset version);
    --experiment names it. --check fails only when a metric's drop against the baseline has a
    paired 95% interval that excludes zero. --repeat N runs every case N times, pass by pass;
    a repeated run's baseline entry is kept apart from the single-run one.
    """
    from .evals.experiments import experiment_record
    from .evals.report import (
        baseline_key,
        load_baseline,
        regressions,
        summary_table,
        update_baseline,
    )
    from .evals.runner import run_eval, write_run
    from .runtime import build_runtime

    s = _eval_settings(model)
    if top_k:
        s = s.model_copy(update={"top_k": top_k})
    if not guards_only or s.guard_classifier:  # the regex guards load no model
        vram_preflight(s)
    engine_name = engine.value
    label = f"{engine_name}@{_short(model)}" if model else engine_name
    if retrieval_only:
        label = f"retrieval@k{s.top_k}"
    stand_ins: dict = {}
    if guards_only:
        from qdrant_client import QdrantClient

        from .store.embeddings import HashEmbedder, HashingBM25

        label = "guards+classifier" if s.guard_classifier else "guards"
        # The guards read no index and embed nothing: stand-ins keep the run off the store
        # (and its single-process lock) and off the embedding model.
        stand_ins = {
            "client": QdrantClient(":memory:"),
            "dense": HashEmbedder(),
            "sparse": HashingBM25(),
        }
    with build_runtime(s, **stand_ins) as rt:
        if not guards_only:
            rt.store.require()
        result = run_eval(
            rt,
            engine_name,
            dataset,
            limit=limit,
            judge_model=None if retrieval_only or guards_only else _judge_for(s, judge),
            case_ids=case,
            label=label,
            retrieval_only=retrieval_only,
            guards_only=guards_only,
            repeats=repeat,
        )
    record = experiment_record(s, [dataset], name=experiment, note=note)
    out = write_run(result, s.runs_dir, experiment=record)
    baseline = load_baseline() if check else {}
    # A run that records its own entry has nothing to compare against yet, by design.
    unchecked = check and not save_baseline and baseline_key(result) not in baseline
    found = (
        regressions(result, baseline, resamples=s.bootstrap_resamples, seed=s.bootstrap_seed)
        if check
        else []
    )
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
    if save_baseline:
        refuse_baseline_from_broken_judge([result])
        err.print(f"baseline updated: {update_baseline([result])}")
    for r in found:
        err.print(f"regression: {r}")
    if unchecked:
        err.print(
            f"error: no baseline entry for {baseline_key(result)}; --check compared nothing",
            markup=False,
            highlight=False,
        )
    if found or unchecked:
        raise typer.Exit(7)
    report_judge_failures([result])


def _name_columns(*headers: str) -> list[Column]:
    """Table columns for names the reader types back into a command: shown in full, folded
    onto more lines when the terminal is narrow, never shortened with an ellipsis."""
    return [Column(h, overflow="fold") for h in headers]


@eval_app.command(
    "list", epilog=examples("slop eval list", "slop eval list -n 10", "slop eval list --json")
)
def eval_list(
    limit: Annotated[
        int | None, typer.Option("--limit", "-n", help="Only the newest N runs.")
    ] = None,
    as_json: JsonOpt = False,
) -> None:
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
    # Run and experiment names are what `slop eval diff` and `slop eval history -p` take, so
    # a narrow terminal folds them onto more lines instead of cutting them short.
    table = Table(
        *_name_columns("run", "experiment"),
        "created",
        "engine",
        "model",
        "dataset",
        "cases",
        "headline",
    )
    for r in runs:
        exp = (r.experiment or "-") + (f" ({r.note})" if r.note else "")
        if r.dirty:
            exp += " [dim]dirty[/]"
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
    "history",
    epilog=examples(
        "slop eval history",
        "slop eval history -p lab01-",
        "slop eval history -d golden -e chain -n 10",
        "slop eval history -p lab13- --json",
    ),
)
def eval_history(
    prefix: Annotated[
        str | None,
        typer.Option("--prefix", "-p", help="Only experiments whose name starts with this."),
    ] = None,
    dataset: Annotated[
        str | None, typer.Option("--dataset", "-d", help="Only this dataset (as listed).")
    ] = None,
    engine: Annotated[
        str | None,
        typer.Option("--engine", "-e", help="Only this engine (the run's label, as listed)."),
    ] = None,
    limit: Annotated[
        int | None,
        typer.Option("--limit", "-n", help="Only the newest N runs of each engine and dataset."),
    ] = None,
    as_json: JsonOpt = False,
) -> None:
    """Named experiments over time, per dataset and engine, against the committed baseline."""
    from rich.markup import escape

    from .evals.history import metric_label
    from .services import experiment_history

    history = experiment_history(settings(), prefix=prefix, dataset=dataset, engine=engine)
    groups = history["groups"]
    if limit:
        for g in groups:
            g.points = g.points[-limit:]
    if as_json:
        out = {**history, "groups": [g.to_dict() for g in groups]}
        print(json.dumps(out, indent=2, default=str))
        return
    if not groups:
        what = f" starting with {prefix!r}" if prefix else ""
        console.print(
            f"no named experiments{what} yet (name a run: `slop eval run -x lab01-first-try`)",
            markup=False,
        )
        return

    def reading(v: dict | None) -> str:
        if not v or v.get("mean") is None:
            return "-"
        if v.get("lo") is None:
            return f"{v['mean']:.2f}"
        return f"{v['mean']:.2f}\n[{v['lo']:.2f}, {v['hi']:.2f}]"

    for g in groups:
        b = g.baseline
        title = f"{g.engine} on {g.dataset}: {len(g.points)} run{'s' if len(g.points) != 1 else ''}"
        table = Table(title=title, title_justify="left", title_style="bold")
        table.add_column("created", no_wrap=True)
        # Fold rather than truncate: the run id is what `slop eval diff` takes.
        table.add_column("experiment / run", overflow="fold")
        table.add_column("cases", justify="right")
        for m in g.metrics:
            table.add_column(metric_label(m), justify="right")
        if b:
            label = f"baseline ({b.experiment})" if b.experiment else "baseline"
            table.add_row(
                (b.created or "")[:10],
                f"{escape(label)}\n{escape(b.key)}",
                str(b.cases),
                *(reading(b.metrics.get(m)) for m in g.metrics),
                style="dim",
            )
        for p in g.points:
            run = p.run if p.kind == "run" else f"{p.run} (comparison)"
            table.add_row(
                p.created[:16].replace("T", "\n"),
                f"[bold]{escape(p.experiment)}[/]\n{escape(run)}",
                str(p.cases),
                *(reading(p.metrics.get(m)) for m in g.metrics),
            )
        console.print(table)
    console.print(
        "Each value is the mean with its 95% interval, oldest run first. Run names work with "
        "`slop eval diff`; the web app's Experiments screen charts the same history.",
        markup=False,
    )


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


@eval_app.command("synth", epilog=examples("slop eval synth", "slop eval synth -n 20 -s langchain"))
def eval_synth(
    n: Annotated[
        int, typer.Option("--limit", "-n", help="How many chunks to sample (one draft each).")
    ] = 10,
    seed: Annotated[int, typer.Option(help="Sampling seed.")] = 7,
    source: Annotated[
        str | None, typer.Option("--source", "-s", help="Only sample chunks from this source.")
    ] = None,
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


class TrajectoryMatch(StrEnum):
    exact = "exact"
    in_order = "in_order"
    any_order = "any_order"


class PassOn(StrEnum):
    path = "path"
    refusal = "refusal"
    path_answer = "path-answer"


def _load_single_run(name: str) -> dict:
    from .errors import EvalError
    from .services import load_eval_run

    kind, results = load_eval_run(settings(), name)
    if kind != "run":
        raise EvalError(f"{name} is a comparison run; score one engine's run at a time")
    return results[0]


@eval_app.command(
    "trajectory",
    epilog=examples(
        "slop eval trajectory RUN",
        "slop eval trajectory RUN --adk --match in_order",
        "slop eval trajectory RUN_B --against RUN_A",
        "slop eval trajectory REPEATED_RUN --passk",
        "slop eval trajectory REPEATED_RUN --gate path --against BASELINE_RUN --gate-k 3",
    ),
)
def eval_trajectory(
    run: Annotated[str, typer.Argument(help="Run name from `slop eval list`.")],
    dataset: Annotated[
        str, typer.Option("--dataset", "-d", help="Trajectory file with the expected paths.")
    ] = "trajectories",
    match: Annotated[
        TrajectoryMatch | None,
        typer.Option(help="Override every case's match mode."),
    ] = None,
    adk: Annotated[
        bool, typer.Option("--adk", help="Also score with ADK's TrajectoryEvaluator.")
    ] = False,
    ignore_args: Annotated[
        bool,
        typer.Option(
            "--ignore-args/--no-ignore-args", help="ADK: compare tool names only (default)."
        ),
    ] = True,
    implicit_retrieval: Annotated[
        bool,
        typer.Option(
            "--implicit-retrieval",
            help="Count the adk engine's retrieval node as a first search with the question.",
        ),
    ] = False,
    against: Annotated[
        str | None,
        typer.Option("--against", help="Pair with this earlier run (the before) case by case."),
    ] = None,
    passk: Annotated[
        bool,
        typer.Option(
            "--passk", help="Repeated runs: pass@k, pass^k, flake rate and variance split."
        ),
    ] = False,
    gate_on: Annotated[
        PassOn | None,
        typer.Option(
            "--gate",
            help="Exit 7 when the repeated run fails the gate under this pass definition.",
        ),
    ] = None,
    gate_k: Annotated[int, typer.Option("--gate-k", min=1, help="The gate's k for pass^k.")] = 3,
    min_pass_k: Annotated[
        float | None,
        typer.Option("--min-pass-k", help="Gate: fail below this mean pass^k."),
    ] = None,
    quarantine: Annotated[
        Path | None,
        typer.Option(
            "--quarantine", help="Gate: YAML list of {id, owner, reason} cases to leave out."
        ),
    ] = None,
    as_json: JsonOpt = False,
) -> None:
    """Score a finished run's tool calls against the expected trajectories."""
    from dataclasses import asdict

    import yaml

    from .errors import EvalError
    from .evals import trajectory_scoring as ts
    from .evals.trajectories import load_trajectories

    expected = {c.id: c.trajectory for c in load_trajectories(dataset).cases}
    mode = match.value if match else None
    s = settings()
    stats = {"resamples": s.bootstrap_resamples, "seed": s.bootstrap_seed}

    def score(name: str) -> tuple[dict, list[ts.TrajectoryScore]]:
        result = _load_single_run(name)
        return result, ts.score_run(
            result, expected, implicit_retrieval, mode, adk=adk, ignore_args=ignore_args
        )

    result, scores = score(run)
    before = score(against)[1] if against else None
    repeats = int(result.get("repeats", 1))
    out: dict = {
        "run": run,
        "engine": result.get("engine"),
        "repeats": repeats,
        "summary": ts.summarize(scores, **stats),
        "quadrants": ts.quadrants(scores),
    }
    if not passk:
        out["cases"] = [{**asdict(sc), "path_ok": sc.path_ok} for sc in scores]
    if before is not None:
        out["against"] = {"run": against, "parts": ts.paired_parts(before, scores, **stats)}
    if passk:
        out["passk"] = {d: ts.reliability(scores, d, **stats) for d in ts.PASS_DEFINITIONS}
        out["aa"] = {d: ts.aa_pairs(scores, d, **stats) for d in ts.PASS_DEFINITIONS}
        out["cost"] = ts.trial_cost(result)
        if before is not None:
            out["against"]["passk"] = {
                d: ts.paired_reliability(before, scores, d, **stats) for d in ts.PASS_DEFINITIONS
            }
    gate_result = None
    if gate_on is not None:
        q: dict = {}
        if quarantine is not None:
            try:
                q = ts.load_quarantine(yaml.safe_load(quarantine.read_text(encoding="utf-8")))
            except (OSError, yaml.YAMLError) as exc:
                raise EvalError(f"cannot read the quarantine list {quarantine}: {exc}") from exc
        gate_result = ts.gate(scores, before, gate_on.value, gate_k, q, min_pass_k, **stats)
        out["gate"] = asdict(gate_result)
    if as_json:
        print(json.dumps(out, indent=2, default=str))
    else:
        _print_trajectory(out, scores, adk)
    if gate_result is not None and not gate_result.passed:
        raise typer.Exit(7)


def _ci_text(entry: dict | None) -> str:
    from .evals.stats import fmt_interval

    return "-" if not entry else fmt_interval(entry["mean"], entry.get("interval"))


def _delta_text(entry: dict | None) -> str:
    """A paired difference: the verdict, which carries the numbers when it found one, or the
    numbers and "no detectable difference"."""
    if not entry or entry.get("delta") is None:
        return "-" if not entry else entry["verdict"]
    if not entry["verdict"].startswith("no detectable"):
        return entry["verdict"].removeprefix("B ")
    lo, hi = entry["interval"]
    return f"{entry['delta']:+.2f} [{lo:+.2f}, {hi:+.2f}], {entry['verdict']}"


def _print_trajectory(out: dict, scores: list, adk: bool) -> None:
    from rich.markup import escape

    repeats = out["repeats"]
    head = f"{out['run']} ({out['engine']})"
    if repeats > 1:
        head += f", {repeats} trials per case"
    console.print(f"[bold]{escape(head)}[/]")
    parts = Table("part", "mean [95% interval]", "n", title="Trajectory parts, over cases")
    for part, entry in out["summary"].items():
        parts.add_row(part, _ci_text(entry), str(entry["n"]))
    console.print(parts)
    if "cases" in out:
        cases = Table(
            *_name_columns("case"),
            "trial",
            "queries",
            "matched",
            "over",
            "outcome",
            "path",
            "answer",
            *(["ADK", "note"] if adk else []),
        )
        for c in out["cases"]:
            if repeats > 1 and c["repeat"] != 1:
                continue
            answer = "-" if c["answer_ok"] is None else ("ok" if c["answer_ok"] else "wrong")
            cases.add_row(
                c["case_id"],
                str(c["repeat"]),
                _plain("; ".join(c["queries"])) or "-",
                " ".join("-" if m is None else str(m) for m in c["matched"]) or "-",
                str(c["over_limit"]),
                f"{c['outcome']} ({'ok' if c['outcome_ok'] else 'expected ' + c['expected_outcome']})",
                "ok" if c["path_ok"] else "fail",
                answer,
                *(
                    [
                        "-" if c["adk_score"] is None else f"{c['adk_score']:.0f}",
                        _plain("; ".join(c["notes"])),
                    ]
                    if adk
                    else []
                ),
            )
        if repeats > 1:
            cases.caption = "first trial of each case; --passk reads every trial"
        console.print(cases)
    for name, ids in out["quadrants"].items():
        if ids:
            console.print(f"{name}: {', '.join(ids)}", markup=False)
    if "against" in out:
        paired = Table(
            "part",
            "before",
            "after",
            "after minus before",
            title=f"Paired against {out['against']['run']}",
        )
        for part, e in out["against"]["parts"].items():
            if e["delta"] is None:
                paired.add_row(part, "-", "-", e["verdict"])
                continue
            paired.add_row(part, f"{e['before']:.2f}", f"{e['after']:.2f}", _delta_text(e))
        console.print(paired)
    if "passk" in out:
        _print_passk(out)
    if "gate" in out:
        g = out["gate"]
        word = "[green]passed[/]" if g["passed"] else "[red]failed[/]"
        console.print(f"Gate on {g['definition']}, pass^{g['k']}: {word}")
        for check in g["checks"]:
            mark = "FAIL" if check["failed"] else "ok"
            bounds = check.get("interval")
            value = "-" if check.get("value") is None else f"{check['value']:.2f}"
            if bounds:
                value = f"{check['value']:+.2f} [{bounds[0]:+.2f}, {bounds[1]:+.2f}]"
            console.print(f"  {mark}  {check['check']}: {value}", markup=False)
        for reason in g["failures"]:
            console.print(f"  fails on: {reason}", markup=False)
        for q in g["quarantined"]:
            console.print(
                f"  quarantined {q['id']} ({q['passes']}/{q['trials']}), owner {q['owner']}"
                + (f": {q['reason']}" if q["reason"] else ""),
                markup=False,
            )
        if g["newly_flaky"]:
            console.print(
                f"  newly flaky (solid in the baseline): {', '.join(g['newly_flaky'])}",
                markup=False,
            )
        if g["newly_failing"]:
            console.print(
                "  newly failing (solid in the baseline, no trial passed): "
                + ", ".join(g["newly_failing"]),
                markup=False,
            )


def _trials(n: int) -> str:
    return f"{n} trial" if n == 1 else f"{n} trials"


def _print_passk(out: dict) -> None:
    for definition, rel in out["passk"].items():
        if rel is None:
            console.print(
                f"{definition}: some trials have no verdict (needs the judge); skipped",
                markup=False,
            )
            continue
        table = Table(
            "k",
            "pass^k [95%]",
            "(pass@1)^k",
            "pass@k [95%]",
            title=f"{definition}: {rel['cases']} cases, {_trials(rel['trials'])} each",
        )
        for point in rel["curve"]:
            table.add_row(
                str(point["k"]),
                _ci_text(point["pass_hat"]),
                f"{point['pooled_pass_hat']:.2f}",
                _ci_text(point["pass_at"]),
            )
        console.print(table)
        if rel["trials"] >= 2:
            console.print(
                f"  flake rate {_ci_text(rel['flake_rate'])}; flaky cases "
                f"{len(rel['flaky'])}/{rel['cases']} in {rel['trials']} trials"
                + (f" ({', '.join(rel['flaky'])})" if rel["flaky"] else "")
                + f"; never passed {len(rel['never_pass'])}",
                markup=False,
            )
        var = rel["variance"]
        if var:
            share = var["between_share"]
            console.print(
                f"  variance {var['total']:.3f}: within {var['within']:.3f}, between "
                f"{var['between']:.3f}"
                + ("" if share is None else f" (between share {share:.2f})"),
                markup=False,
            )
        aa = out["aa"].get(definition)
        if aa and aa["first"]:
            console.print(
                f"  A/A, trial 1 against trial 2: {_delta_text(aa['first'])}; "
                f"{aa['false_alarms']} of {len(aa['pairs'])} trial pairs earned a verdict",
                markup=False,
            )
        against = out.get("against", {}).get("passk", {}).get(definition)
        if against:
            console.print(
                f"  against {out['against']['run']}: {against['single_run_verdicts']} of "
                f"{len(against['single_runs'])} single-trial pairings earned a verdict",
                markup=False,
            )
            for s in against["single_runs"]:
                console.print(f"    trial {s['trial']} only: {_delta_text(s)}", markup=False)
            console.print(f"    pass rate: {_delta_text(against['pass_rate'])}", markup=False)
            for e in against["pass_hat"]:
                console.print(f"    pass^{e['k']}: {_delta_text(e)}", markup=False)
    cost = out["cost"]
    if cost["per_trial_s"] is not None:
        judged = "with the judge" if cost["judged"] else "without the judge"
        console.print(
            f"Cost: {cost['duration_s']:.0f} s for {_trials(cost['repeats'])} per case, "
            f"{cost['per_trial_s'] / 60:.1f} min per extra trial ({judged})",
            markup=False,
        )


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
    dataset: Annotated[
        list[str] | None,
        typer.Option(
            "--dataset",
            "-d",
            help="Datasets: golden, redteam, another dataset name or a path (repeatable; default: "
            "golden and redteam).",
        ),
    ] = None,
    limit: Annotated[
        int | None, typer.Option("--limit", "-n", help="Golden cases per engine.")
    ] = None,
    judge: Annotated[bool, typer.Option(help="Use the LLM judge on the golden set.")] = True,
    model: Annotated[
        list[str] | None,
        typer.Option("--model", help="Chat model configs to compare (repeatable)."),
    ] = None,
    save_baseline: Annotated[
        bool, typer.Option("--save-baseline", help="Record these runs as the baseline.")
    ] = False,
    experiment: ExperimentOpt = None,
    note: NoteOpt = None,
) -> None:
    """Run engines (and optionally several chat models) over the eval sets side by side."""
    from .engines.base import engine_class
    from .errors import ConfigError
    from .evals.datasets import RedTeamSet, load_dataset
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
    red_team = {ds: isinstance(load_dataset(ds), RedTeamSet) for ds in datasets}
    configs = model or [None]
    results = []
    for i, m in enumerate(configs):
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
                            limit=None if red_team[ds] else limit,
                            label=label,
                            judge_model=_judge_for(s, judge and not red_team[ds]),
                        )
                    )
        if i < len(configs) - 1:
            _unload_chat_model(s)
    # The record names the models that actually ran, and the judge they were all graded by.
    record = experiment_record(_eval_settings(configs[0]), datasets, name=experiment, note=note)
    if len(configs) > 1:
        record["settings"]["chat_model"] = [_eval_settings(m).chat_model for m in configs]
    s = settings()
    out = write_compare(results, s.runs_dir, experiment=record)
    for kind in ("golden", "redteam"):
        subset = [r for r in results if r["kind"] == kind]
        if subset:
            console.print(summary_table(subset), markup=False)
    print(f"report: {out / 'compare.md'}")
    print(f"run: {out.name}" + (f"  experiment: {experiment}" if experiment else ""))
    if save_baseline:
        refuse_baseline_from_broken_judge(results)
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

    from .web.app import GRACEFUL_SHUTDOWN_S, create_app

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
    uvicorn.run(
        create_app(s),
        host=host,
        port=port,
        log_level="warning",
        timeout_graceful_shutdown=GRACEFUL_SHUTDOWN_S,
    )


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
