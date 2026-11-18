"""Lab 60: what each index cost, and the checks the lab asks for before the metrics.

    uv run python scripts/lab60_report.py costs        # calls, tokens, minutes, size per index
    uv run python scripts/lab60_report.py prefix       # was the document evaluated once?
    uv run python scripts/lab60_report.py lines -n 30  # context lines next to their chunks
    uv run python scripts/lab60_report.py runtimes     # Ollama tag against the checkpoint
    uv run python scripts/lab60_report.py pooled -n 20 # pooled vectors against chunks alone
    uv run python scripts/lab60_report.py pooled -n 40 --by-position  # ... by window position
    uv run python scripts/lab60_report.py fixture      # the same check on the fixture corpus
    uv run python scripts/lab60_report.py pooling -n 40  # what encode() pools, special tokens
    uv run python scripts/lab60_report.py summaries <run id>  # summary nodes in the top k

Reads the ingest reports scripts/lab60_build_indexes.sh keeps under $LAB60_OUT, the cache
(chunk-context.sqlite), the log file and the collections in SLOP_DATA_DIR. `runtimes`,
`pooled`, `fixture` and `pooling` load the in-process checkpoint (and `runtimes` calls
Ollama); `fixture` and `pooling` need no index. The rest is CPU work.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import statistics
import sys
from datetime import datetime, timedelta
from pathlib import Path

from qdrant_client import QdrantClient

from slop_academy.config import Settings
from slop_academy.store.context_cache import ContextCache, cache_path
from slop_academy.store.ingest import _embed_text
from slop_academy.store.qdrant import VectorStore

INDEXES = {
    "plain": ("docs", "none"),
    "ctx": ("lab60-ctx", "contextual-v1"),
    "late": ("lab60-late", "late-v1"),
    "raptor": ("lab60-raptor", "raptor-v1"),
}
NOMIC_TAG = "slop-nomic-embed-text"
CHECKPOINT = "nomic-ai/nomic-embed-text-v1.5"
FIXTURE_MANIFEST = Path(__file__).resolve().parents[1] / "tests/fixtures/corpus/sources.yaml"


def out_dir(settings: Settings) -> Path:
    return Path(os.environ.get("LAB60_OUT") or settings.data_path / "lab60")


def dir_size(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file()) if path.exists() else 0


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    return dot / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))


def costs(settings: Settings) -> None:
    cache = ContextCache(cache_path(settings))
    model = str(settings.chat)
    print(
        "| index | transform | model calls | prompt tokens | output tokens | transform min | embed min | chunks | on disk MB |"
    )
    print("|---|---|---|---|---|---|---|---|---|")
    for key, (collection, transform) in INDEXES.items():
        reports = sorted(out_dir(settings).glob(f"ingest-{key}*.json"))
        if not reports:
            continue
        calls = transform_s = embed_s = written = 0
        total = 0
        for path in reports:
            r = json.loads(path.read_text())
            calls += r["transform_calls"]
            transform_s += r["timings"].get("transform", 0)
            embed_s += r["timings"].get("embed", 0)
            written += r["chunks_written"]
            total = r["collection_chunks"]
        totals = (
            cache.totals(transform, model) if transform in ("contextual-v1", "raptor-v1") else {}
        )
        size = dir_size(settings.qdrant_dir / "collection" / collection) / 1e6
        print(
            f"| {key} | {transform} | {calls} | {totals.get('prompt_tokens', 0)} | "
            f"{totals.get('output_tokens', 0)} | {transform_s / 60:.1f} | {embed_s / 60:.1f} | "
            f"{total} (written {written}) | {size:.1f} |"
        )
        if totals:
            print(
                f"    cache: {totals['calls']} calls, {totals['rejected']} rejected, {totals['seconds'] / 60:.1f} model minutes"
            )


EVENT = re.compile(r"event=(\S+)")
FIELD = re.compile(r"(\w+)=(\"(?:[^\"\\]|\\.)*\"|\[[^\]]*\]|\S+)")


def run_window(report: dict) -> tuple[datetime, datetime]:
    """When a run's events were logged: `created` is stamped as the run ends."""
    end = datetime.fromisoformat(report["created"])
    return end - timedelta(seconds=report["duration_s"] + 2), end + timedelta(seconds=1)


def events(
    settings: Settings, name: str, window: tuple[datetime, datetime] | None = None
) -> list[dict]:
    """`name` events from the log, optionally only those logged inside `window`."""
    path = settings.logs_dir / "slop.log"
    out = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if f"event={name} " not in line and not line.endswith(f"event={name}"):
            continue
        if window is not None:
            try:  # the log's timestamps are local time
                at = datetime.strptime(line[:23], "%Y-%m-%d %H:%M:%S,%f").astimezone()
            except ValueError:
                continue
            if not window[0] <= at <= window[1]:
                continue
        fields = {}
        for k, v in FIELD.findall(line.split("event=", 1)[1]):
            try:
                fields[k] = json.loads(v)
            except ValueError:
                fields[k] = v
        out.append(fields)
    return out


def calls_by_document(
    cache: ContextCache, transform: str, model: str
) -> dict[str, list[tuple[int, float]]]:
    """(prompt tokens, seconds) of every call per document, in the order the calls were made:
    a row is written as its call returns, so rowid order is call order."""
    docs: dict[str, list[tuple[int, float]]] = {}
    for doc_hash, tokens, seconds in cache.conn.execute(
        "SELECT doc_hash, prompt_tokens, seconds FROM written"
        " WHERE transform = ? AND model = ? ORDER BY rowid",
        (transform, model),
    ):
        docs.setdefault(doc_hash, []).append((tokens, seconds))
    return docs


def timed_reuse(docs: dict[str, list[tuple[int, float]]]) -> dict[str, float]:
    """Per document with 2+ calls, the median later call's seconds and prompt tokens as
    fractions of the first call's. Later calls as long as the first but clearly faster mean
    the server kept the document's evaluation; as slow means it evaluated it again."""
    times, tokens = [], []
    for calls in docs.values():
        (first_tokens, first_s), later = calls[0], calls[1:]
        if not later or first_tokens <= 0 or first_s <= 0:
            continue
        times.append(statistics.median(s for _, s in later) / first_s)
        tokens.append(statistics.median(t for t, _ in later) / first_tokens)
    return {
        "documents": len(times),
        "time": statistics.median(times) if times else 0.0,
        "tokens": statistics.median(tokens) if tokens else 0.0,
        "faster": sum(1 for r in times if r < 0.8),
    }


def prefix(settings: Settings) -> None:
    """Was the document evaluated once per document or once per chunk? Read from the call
    times in the cache. Ollama's prompt_eval_count is printed too, but it can count a prefix
    the server took from its KV cache, so a later call reporting as many tokens as the first
    does not by itself mean the document was evaluated again."""
    cache = ContextCache(cache_path(settings))
    timed = timed_reuse(calls_by_document(cache, INDEXES["ctx"][1], str(settings.chat)))
    cache.close()
    n = timed["documents"]
    print(
        f"documents with 2+ calls: {n}; by time, a later call takes {timed['time']:.2f} of the "
        f"first call's seconds for {timed['tokens']:.2f} of its prompt tokens (medians per "
        f"document); at least a fifth faster in {timed['faster']} of {n}"
    )
    docs = [e for e in events(settings, "context.document") if e.get("calls", 0) >= 2]
    reused = sum(1 for e in docs if e["later_prompt_tokens"] < 0.5 * e["first_prompt_tokens"])
    print(
        f"by prompt_eval_count: largest later call under half the first in {reused} of "
        f"{len(docs)} (the counter includes cached tokens on servers that report the whole prompt)"
    )
    firsts = sorted(e["first_prompt_tokens"] for e in docs)
    laters = sorted(e["later_prompt_tokens"] for e in docs)
    if docs:
        mid = len(docs) // 2
        print(f"first call prompt tokens: median {firsts[mid]}, max {firsts[-1]}")
        print(f"largest later call: median {laters[mid]}, max {laters[-1]}")
        secs = [e["seconds"] / e["calls"] for e in docs]
        print(f"seconds per call: median {sorted(secs)[mid]:.2f}, mean {sum(secs) / len(secs):.2f}")
    rejected = events(settings, "context.rejected")
    reasons: dict[str, int] = {}
    for e in rejected:
        reasons[e["reason"]] = reasons.get(e["reason"], 0) + 1
    print(f"rejected lines: {len(rejected)} {reasons}")


def lines(settings: Settings, n: int, seed: int) -> None:
    client = QdrantClient(path=str(settings.qdrant_dir))
    store = VectorStore(client, "lab60-ctx")
    chunks = [c for c in store.all_chunks() if c.context]
    rng = random.Random(seed)
    for c in rng.sample(chunks, min(n, len(chunks))):
        print(f"--- {c.source}:{c.locator} > {c.heading}")
        print(f"    context: {c.context}")
        print(f"    chunk:   {' '.join(c.text.split())[:240]}")


def runtimes(settings: Settings) -> None:
    """The same strings through the Ollama tag and the checkpoint."""
    from slop_academy.ollama_api import OllamaClient
    from slop_academy.store.embeddings import OllamaEncoder
    from slop_academy.store.late import SentenceTransformerEncoder

    ollama = OllamaEncoder(OllamaClient(settings.ollama_base_url), settings.ollama_tag(NOMIC_TAG))
    local = SentenceTransformerEncoder(CHECKPOINT, settings.embed_device)
    texts = [
        "PydanticAI output validators: the second argument is the value the model returned.",
        "How do I resume a LangGraph graph after an interrupt?",
        "def chunk_document(doc, chunk_size=1200, chunk_overlap=150):",
    ]
    for t in texts:
        a, b = ollama.embed_documents([t])[0], local.embed_documents([t])[0]
        qa, qb = ollama.embed_query(t), local.embed_query(t)
        print(f"document cosine {cosine(a, b):.4f}, query cosine {cosine(qa, qb):.4f}: {t[:60]}")


# Where a chunk starts in its window, in tokens: the checkpoint was trained on 2,048.
POSITION_BUCKETS = ((0, 512), (512, 2048), (2048, 4096), (4096, 8192))


def start_tokens(encoder, doc, chunks) -> dict[str, int]:
    """Chunk id -> the token its span starts at in the pass late-v1 pooled it from (the
    special token and the document prefix counted): the position the model saw it at."""
    import bisect

    from slop_academy.store.late import LateChunkingTransform, windows
    from slop_academy.store.spans import Spans

    transform = LateChunkingTransform(encoder)
    spans = Spans(doc)
    found = [spans.find(c) if c.kind == "chunk" else None for c in chunks]
    offsets = encoder.offsets(doc.text)
    starts = [a for a, _ in offsets]
    lead = 1 + len(encoder.offsets(encoder.doc_prefix))
    out = {}
    for window_start, _, members in windows(
        found, offsets, transform.max_tokens, transform.lead_chars
    ):
        first = bisect.bisect_left(starts, window_start)
        for i in members:
            out[chunks[i].id] = bisect.bisect_left(starts, found[i][0]) - first + lead
    return out


def pooled(settings: Settings, n: int, seed: int, by_position: bool = False) -> None:
    """Stored late-chunked vectors against the same chunks embedded alone by the checkpoint;
    with `by_position`, n chunks from each band of start positions in their window."""
    from slop_academy.store.late import SentenceTransformerEncoder
    from slop_academy.store.qdrant import point_id

    client = QdrantClient(path=str(settings.qdrant_dir))
    store = VectorStore(client, "lab60-late")
    rng = random.Random(seed)
    local = SentenceTransformerEncoder(CHECKPOINT, settings.embed_device)

    def compare(sample: list) -> list[float]:
        points = client.retrieve(
            "lab60-late", ids=[point_id(c.id) for c in sample], with_vectors=True
        )
        stored = {p.payload["id"]: p.vector["dense"] for p in points}
        alone = local.embed_documents([_embed_text(c) for c in sample])
        return sorted(cosine(stored[c.id], v) for c, v in zip(sample, alone, strict=True))

    chunks = store.all_chunks()
    if not by_position:
        values = compare(rng.sample(chunks, n))
        print(
            f"{n} chunks: cosine min {values[0]:.3f}, median {values[len(values) // 2]:.3f}, "
            f"max {values[-1]:.3f}"
        )
        return
    from slop_academy.corpus.chunk import chunk_document
    from slop_academy.corpus.load import load_source
    from slop_academy.corpus.manifest import load_manifest

    manifest = load_manifest()
    positions: dict[str, int] = {}
    for source in manifest.sources:
        for doc in load_source(manifest, source, settings.corpus_dir):
            cut = chunk_document(doc, settings.chunk_size, settings.chunk_overlap)
            positions.update(start_tokens(local, doc, cut))
    by_id = {c.id: c for c in chunks}
    for lo, hi in POSITION_BUCKETS:
        ids = sorted(i for i, at in positions.items() if lo <= at < hi and i in by_id)
        if not ids:
            continue
        values = compare([by_id[i] for i in rng.sample(ids, min(n, len(ids)))])
        k = len(values)
        print(
            f"starting at tokens {lo}-{hi - 1}: {len(ids)} chunks, {k} sampled: cosine median "
            f"{values[k // 2]:.3f}, p10 {values[k // 10]:.3f}, p90 {values[9 * k // 10]:.3f}"
        )


def pooled_against_alone(
    encoder, transform, doc, chunk_size: int, chunk_overlap: int
) -> list[float]:
    """Cosine of each chunk's late-chunked vector to the same chunk embedded alone."""
    from slop_academy.corpus.chunk import chunk_document

    chunks = chunk_document(doc, chunk_size, chunk_overlap)
    texts = [_embed_text(c) for c in chunks]
    pooled_vectors = transform.embed(doc, chunks, texts)
    alone = encoder.embed_documents(texts)
    return [cosine(p, a) for p, a in zip(pooled_vectors, alone, strict=True)]


def fixture(settings: Settings) -> None:
    """`pooled` on the fixture corpus (tests/fixtures/corpus): documents of a few hundred to
    about two thousand characters, each one window, so no chunk is far from its context."""
    from slop_academy.corpus.load import load_source
    from slop_academy.corpus.manifest import load_manifest
    from slop_academy.store.late import LateChunkingTransform, SentenceTransformerEncoder

    local = SentenceTransformerEncoder(CHECKPOINT, settings.embed_device)
    transform = LateChunkingTransform(local)
    manifest = load_manifest(FIXTURE_MANIFEST)
    every: list[float] = []
    for source in manifest.sources:
        for doc in load_source(manifest, source, settings.corpus_dir):
            values = pooled_against_alone(
                local, transform, doc, settings.chunk_size, settings.chunk_overlap
            )
            every += values
            print(
                f"{doc.source}/{doc.path} ({len(doc.text)} characters, {len(values)} chunks): "
                f"cosine {min(values):.3f} to {max(values):.3f}"
            )
    every.sort()
    print(
        f"{len(every)} chunks: cosine min {every[0]:.3f}, median {every[len(every) // 2]:.3f}, "
        f"max {every[-1]:.3f}"
    )


def pooling_cosines(encoder, text: str) -> tuple[int, float, float]:
    """`text` embedded the usual way against the mean of its token embeddings, over every
    row and over the content tokens alone (the special tokens have empty offsets): the
    token count and the two cosines."""
    whole = encoder.embed_documents([text])[0]
    offsets, vectors = encoder.token_embeddings(encoder.doc_prefix + text)
    content = [i for i, (a, b) in enumerate(offsets) if b > a]
    every_row = vectors.mean(axis=0).tolist()
    content_rows = vectors[content].mean(axis=0).tolist()
    return len(offsets), cosine(every_row, whole), cosine(content_rows, whole)


def pooling(settings: Settings, n: int, seed: int, texts: list[str]) -> None:
    """What `encode()` pools for the checkpoint, on n random chunks of the corpus and on any
    `--text` given: the special tokens weigh most in a short text."""
    from slop_academy.corpus.chunk import chunk_document
    from slop_academy.corpus.load import load_source
    from slop_academy.corpus.manifest import load_manifest
    from slop_academy.store.late import SentenceTransformerEncoder

    local = SentenceTransformerEncoder(CHECKPOINT, settings.embed_device)
    manifest = load_manifest()
    chunks = [
        c
        for source in manifest.sources
        for doc in load_source(manifest, source, settings.corpus_dir)
        for c in chunk_document(doc, settings.chunk_size, settings.chunk_overlap)
    ]
    sample = random.Random(seed).sample(chunks, n)
    rows = [pooling_cosines(local, _embed_text(c)) for c in sample]
    tokens = sorted(r[0] for r in rows)
    every_row = sorted(r[1] for r in rows)
    content = sorted(r[2] for r in rows)
    print(
        f"{n} of {len(chunks)} chunks, {tokens[0]} to {tokens[-1]} tokens: every row cosine "
        f"{every_row[0]:.4f} to {every_row[-1]:.4f}; content tokens {content[0]:.4f} to "
        f"{content[-1]:.4f}, median {content[len(content) // 2]:.4f}"
    )
    for text in texts:
        count, a, b = pooling_cosines(local, text)
        print(f"{count} tokens: every row {a:.4f}, content tokens {b:.4f}: {text[:60]}")


def summaries(settings: Settings, run_id: str) -> None:
    """How many summary nodes the run's top k held, per case kind, from the retrieval log."""
    from slop_academy.evals.datasets import load_dataset

    report = json.loads((settings.runs_dir / run_id / "report.json").read_text())
    questions = {case.id: case.question for case in load_dataset(report["dataset"]).cases}
    client = QdrantClient(path=str(settings.qdrant_dir))
    store = VectorStore(client, "lab60-raptor")
    kinds = {c.id: c.kind for c in store.all_chunks()}
    by_query: dict[str, dict] = {}
    # Only this run's searches: the log also holds every later run on other settings.
    for e in events(settings, "retrieval", run_window(report)):
        by_query[e["query"]] = e  # the last search for a question wins
    counts: dict[str, list[int]] = {}
    floors: dict[str, list[float]] = {}
    for case in report["cases"]:
        prefix = case["id"].split("-")[0]
        event = by_query.get(questions.get(case["id"], ""), {})
        top = event.get("top", [])
        counts.setdefault(prefix, []).append(sum(1 for cid in top if kinds.get(cid) == "summary"))
        floors.setdefault(prefix, []).append(float(event.get("top_dense", 0.0)))
    for prefix in sorted(counts):
        values, dense = counts[prefix], sorted(floors[prefix])
        with_summary = sum(1 for v in values if v)
        print(
            f"{prefix}-: {with_summary}/{len(values)} cases with a summary in the top k, "
            f"{sum(values)} summaries in all; top dense score median {dense[len(dense) // 2]:.3f}, "
            f"max {dense[-1]:.3f}"
        )


def main(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("costs")
    sub.add_parser("prefix")
    p = sub.add_parser("lines")
    p.add_argument("-n", type=int, default=30)
    p.add_argument("--seed", type=int, default=0)
    sub.add_parser("runtimes")
    p = sub.add_parser("pooled")
    p.add_argument("-n", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--by-position", action="store_true", help="n chunks per window position band")
    sub.add_parser("fixture")
    p = sub.add_parser("pooling")
    p.add_argument("-n", type=int, default=40)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--text", action="append", default=[], help="also check this text")
    p = sub.add_parser("summaries")
    p.add_argument("run_id")
    args = parser.parse_args(argv)
    settings = Settings()
    if args.command == "costs":
        costs(settings)
    elif args.command == "prefix":
        prefix(settings)
    elif args.command == "lines":
        lines(settings, args.n, args.seed)
    elif args.command == "runtimes":
        runtimes(settings)
    elif args.command == "pooled":
        pooled(settings, args.n, args.seed, args.by_position)
    elif args.command == "fixture":
        fixture(settings)
    elif args.command == "pooling":
        pooling(settings, args.n, args.seed, args.text)
    elif args.command == "summaries":
        summaries(settings, args.run_id)


if __name__ == "__main__":
    main(sys.argv[1:])
