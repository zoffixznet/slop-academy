"""Build (or update) the knowledge graph `SLOP_EXPANDER=graph` retrieves from.

Reads every chunk from the index, drops extractions of chunks that no longer exist, and asks
the chat model for the entities and relations of each chunk not yet extracted at its current
`doc_hash`. Each chunk is saved as it finishes, so the run can be stopped and started again.
Then it embeds the entity names (used to link a query to entities it does not name exactly)
and prints the build cost and the most-mentioned entities: look at those before trusting the
graph.

    uv run python scripts/build_graph.py --plan                  # counts only, no model calls
    uv run python scripts/build_graph.py --source langchain --limit 200
    uv run python scripts/build_graph.py --sample 0.25 --seed 7  # a quarter of every source
    uv run python scripts/build_graph.py --report                # stats and top entities only
"""

from __future__ import annotations

import argparse
import random
import sys
import time
from collections import Counter
from pathlib import Path

from slop_academy.config import get_settings
from slop_academy.llm import langchain_chat_model, translate_errors
from slop_academy.runtime import build_runtime
from slop_academy.store.graph import GraphStore
from slop_academy.store.graph_extract import extract_chunks, identifier_entities


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--source", action="append", help="only chunks of this source (repeatable)")
    ap.add_argument(
        "--docs", help="only chunks of the documents in this file, one source:path a line"
    )
    ap.add_argument("--chunk-ids", help="only the chunks in this file, one id a line")
    ap.add_argument("--sample", type=float, default=1.0, help="fraction of each document's chunks")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--limit", type=int, default=0, help="stop after this many extractions")
    ap.add_argument("--minutes", type=float, default=0, help="start no chunk after this long")
    ap.add_argument(
        "--extractor",
        choices=["model", "identifiers"],
        default="model",
        help="the chat model, or code-shaped names only (no model, seconds for the corpus)",
    )
    ap.add_argument("--plan", action="store_true", help="count what would be extracted, then stop")
    ap.add_argument("--report", action="store_true", help="print stats only")
    ap.add_argument("--no-embed", action="store_true", help="skip embedding entity names")
    ap.add_argument("--top", type=int, default=30, help="most-mentioned entities to print")
    args = ap.parse_args()

    settings = get_settings()
    graph = GraphStore(settings.graph_path)
    with build_runtime(settings) as rt:
        if not args.report:
            chunks = rt.store.all_chunks()
            pruned = graph.prune({c.id for c in chunks})
            done = graph.extracted()
            todo = [c for c in chunks if done.get(c.id) != c.doc_hash]
            if args.source:
                todo = [c for c in todo if c.source in args.source]
            if args.docs or args.chunk_ids:
                docs = set(Path(args.docs).read_text().split()) if args.docs else set()
                ids = set(Path(args.chunk_ids).read_text().split()) if args.chunk_ids else set()
                todo = [c for c in todo if c.id in ids or f"{c.source}:{c.path}" in docs]
            if args.sample < 1.0:
                # Sample per chunk with a seeded hash of its id, so growing the fraction later
                # keeps every chunk already chosen.
                todo = [
                    c for c in todo if random.Random(f"{args.seed}:{c.id}").random() < args.sample
                ]
            # A seeded shuffle, so `--limit` takes a spread of sources rather than the first one.
            todo.sort(key=lambda c: c.id)
            random.Random(args.seed).shuffle(todo)
            if args.limit:
                todo = todo[: args.limit]
            print(
                f"{len(chunks)} chunks in the index, {len(done)} extracted, {pruned} pruned, "
                f"{len(todo)} to extract: {dict(Counter(c.source for c in todo))}"
            )
            if args.plan:
                return 0
            started = time.perf_counter()
            if args.extractor == "identifiers":
                for c in todo:
                    graph.save(c, identifier_entities(c), [], model="identifiers", seconds=0.0)
                print(f"saved {len(todo)} chunks in {time.perf_counter() - started:.1f} s")
            deadline = time.monotonic() + args.minutes * 60 if args.minutes else None

            def progress(i: int, chunk, seconds: float) -> None:
                if i % 25 == 0 or i == len(todo):
                    rate = (time.perf_counter() - started) / i
                    print(
                        f"  {i}/{len(todo)}  {rate:.2f} s/chunk  last {chunk.source}:{chunk.path}",
                        flush=True,
                    )

            if args.extractor == "model":
                llm = langchain_chat_model(settings.chat, settings, temperature=0.0)
                with translate_errors(settings):
                    extract_chunks(
                        llm,
                        graph,
                        todo,
                        model=settings.chat_model,
                        progress=progress,
                        deadline=deadline,
                    )
            if not args.no_embed:
                pending = graph.unembedded(rt.dense.name)
                if pending:
                    vecs = rt.dense.embed_documents([f"{name} ({t})" for _, name, t in pending])
                    graph.set_vectors(
                        rt.dense.name,
                        {eid: v for (eid, _, _), v in zip(pending, vecs, strict=True)},
                    )
                    print(f"embedded {len(pending)} entity names")
    stats = graph.stats()
    per_chunk = stats["seconds"] / max(1, stats["chunks"] + stats["failed"])
    print(f"graph: {stats} ({per_chunk:.2f} s per chunk)")
    print(f"top {args.top} entities (name, type, chunks, edges):")
    for name, type_, df, degree in graph.top_entities(args.top):
        print(f"  {name:40} {type_:10} {df:5} {degree:5}")
    graph.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
