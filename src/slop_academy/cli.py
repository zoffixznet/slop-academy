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

    with build_runtime(settings(), create_store=True) as rt:
        report, missing = run_ingest(rt, only=source)
        total = rt.store.count() if rt.store.exists() else 0
    for name in missing:
        err.print(
            f"[yellow]warning:[/] source {name!r} has no documents locally (run `make corpus`)"
        )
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
