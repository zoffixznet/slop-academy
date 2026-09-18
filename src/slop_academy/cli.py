"""`slop` command line."""

from __future__ import annotations

import json
import sys
from typing import Annotated

import click
import typer
from rich.console import Console
from rich.table import Table

from .config import Settings, get_settings
from .errors import SlopError
from .logs import setup_logging

app = typer.Typer(
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_enable=False,
    help="Slop Academy: a local-first lab for RAG, agents, evals and guardrails.",
)
corpus_app = typer.Typer(no_args_is_help=True, help="Fetch and inspect documentation sources.")
app.add_typer(corpus_app, name="corpus")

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


# --- doctor -----------------------------------------------------------------------


@app.command()
def doctor(
    as_json: Annotated[bool, typer.Option("--json", help="Machine-readable output.")] = False,
) -> None:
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


@corpus_app.command("fetch")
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


@corpus_app.command("list")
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


@app.command()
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
            f"[yellow]warning:[/] source {name!r} has no documents locally (run `make corpus`)"
        )
    if report.rebuilt:
        err.print("note: the embedding model changed, so the vector store was rebuilt")
    console.print(
        f"documents: {report.documents} (added {report.added}, updated {report.updated}, "
        f"unchanged {report.unchanged}, removed {report.removed}); "
        f"chunks written: {report.chunks_written}, deleted: {report.chunks_deleted}; "
        f"collection now holds {total} chunks"
    )
    if report.documents == 0:
        err.print("error: nothing to ingest (run `make corpus` first)")
        raise typer.Exit(4)


@app.command()
def search(
    query: Annotated[str, typer.Argument(help="Search query.")],
    k: Annotated[int, typer.Option("-k", help="Number of results.")] = 5,
    source: Annotated[str | None, typer.Option("--source", "-s", help="Only this source.")] = None,
    as_json: Annotated[bool, typer.Option("--json")] = False,
    full: Annotated[bool, typer.Option("--full", help="Print whole chunks.")] = False,
) -> None:
    """Show the ranked chunks hybrid retrieval returns for a query."""
    from .runtime import build_runtime

    with build_runtime(settings()) as rt:
        rt.store.require()
        hits = rt.retriever.search(query, k=k, source=source)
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
        console.print(f"   [green]{c.source}[/]:{c.path}  [dim]{c.heading}[/]")
        if c.url:
            console.print(f"   [dim]{c.url}[/]")
        text = (
            c.text
            if full
            else (c.text[:280].replace("\n", " ") + ("..." if len(c.text) > 280 else ""))
        )
        console.print(f"   {text}\n", markup=False, highlight=False)


# --- vram -------------------------------------------------------------------------------


@app.command()
def vram(as_json: Annotated[bool, typer.Option("--json")] = False) -> None:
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


def vram_preflight() -> None:
    from .vram import preflight

    preflight(settings(), warn=lambda msg: err.print(f"[yellow]warning:[/] {msg}"))


# --- ask ----------------------------------------------------------------------------


def render_result(result, show_context: bool = False) -> None:
    from rich.panel import Panel

    by_id = {r.chunk.id: r.chunk for r in result.retrieved}
    color = {"answered": "green", "refused": "yellow", "blocked": "red", "error": "red"}[
        result.status
    ]
    body = result.answer.answer if result.answer else (result.error or "")
    console.print(
        Panel(body, title=f"[{color}]{result.status}[/] via {result.engine}", title_align="left")
    )
    if result.answer and result.answer.citations:
        console.print("[bold]Sources[/]")
        for i, c in enumerate(result.answer.citations, start=1):
            chunk = by_id.get(c.chunk_id)
            where = f"{chunk.source}:{chunk.path}" if chunk else "(unknown chunk)"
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
            console.print(f"[dim]{r.rank}. {r.chunk.id} {r.chunk.source}:{r.chunk.path}[/]")


def run_question(engine_name: str, question: str):
    from .engines.base import build_engine
    from .runtime import build_runtime

    vram_preflight()
    with build_runtime(settings()) as rt:
        rt.store.require()
        engine = build_engine(engine_name, rt)
        return engine.answer(question)


@app.command()
def ask(
    question: Annotated[str, typer.Argument(help="Your question.")],
    engine: Annotated[str, typer.Option("--engine", "-e", help="Which engine answers.")] = "chain",
    as_json: Annotated[
        bool, typer.Option("--json", help="Print the full EngineResult as JSON.")
    ] = False,
    show_context: Annotated[bool, typer.Option("--context", help="List retrieved chunks.")] = False,
) -> None:
    """Ask one question and get a cited answer."""
    result = run_question(engine, question)
    if as_json:
        print(result.model_dump_json(indent=2))
    else:
        render_result(result, show_context)
    if result.status == "error":
        raise typer.Exit(6)


def main() -> None:
    debug = "--debug" in sys.argv
    try:
        rv = app(standalone_mode=False)
    except SlopError as exc:
        if debug:
            raise
        err.print(f"error: {exc}", markup=False, highlight=False)
        sys.exit(exc.exit_code)
    except (KeyboardInterrupt, click.exceptions.Abort):
        err.print("interrupted")
        sys.exit(130)
    except click.exceptions.Exit as exc:
        sys.exit(exc.exit_code)
    except click.ClickException as exc:
        exc.show()
        sys.exit(exc.exit_code)
    sys.exit(rv if isinstance(rv, int) else 0)


if __name__ == "__main__":
    main()
