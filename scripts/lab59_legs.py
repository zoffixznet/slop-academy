"""Lab 59: encode the ColBERT and SPLADE legs once, build leg indexes from the hybrid index,
and measure what each index costs.

`slop ingest` under a vector config encodes every leg and the dense pair in one go, which
needs the embedder for the whole run. The corpus of token vectors takes the better part of an
hour on a CPU, so this script separates the two: `encode` reads the chunks of an existing
hybrid index and encodes both legs on the CPU, saving the vectors; `build` copies that index's
dense and sparse vectors and payloads into a new data dir and writes the saved legs a config
names, through the same `VectorStore.ensure()` and `upsert()` an ingest uses, so the result is
the index `slop ingest` would have built under that config (same point ids, same metadata);
`measure` reports an index's size on disk, the time to open it, the resident memory of the
process with it open, and the stored vector counts.

    uv run python scripts/lab59_legs.py encode --from data-hybrid --out lab59-legs.npz
    uv run python scripts/lab59_legs.py build --from data-hybrid --legs lab59-legs.npz \\
        --config all --data-dir data-all
    uv run python scripts/lab59_legs.py measure --data-dir data-all
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import sys
import time
from pathlib import Path

import numpy as np
from qdrant_client import QdrantClient

from slop_academy.config import Settings
from slop_academy.schemas import Chunk
from slop_academy.store.embeddings import SparseVec
from slop_academy.store.ingest import _embed_text
from slop_academy.store.late_interaction import ColbertLeg
from slop_academy.store.learned_sparse import SpladeLeg
from slop_academy.store.qdrant import VectorStore, open_client
from slop_academy.store.vectors import vector_config

BATCH = 256


def _settings(data_dir: str) -> Settings:
    return Settings(data_dir=Path(data_dir))


def _scroll(client: QdrantClient, collection: str, with_vectors: bool):
    offset = None
    while True:
        points, offset = client.scroll(
            collection, limit=BATCH, offset=offset, with_payload=True, with_vectors=with_vectors
        )
        yield from points
        if offset is None:
            break


def _rss_mb() -> float:
    with open("/proc/self/status", encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def encode(args: argparse.Namespace) -> None:
    settings = _settings(args.source)
    client = open_client(settings)
    collection = settings.collection_name()
    chunks = [Chunk.model_validate(p.payload) for p in _scroll(client, collection, False)]
    client.close()
    chunks.sort(key=lambda c: c.id)
    texts = [_embed_text(c) for c in chunks]
    print(f"{len(chunks)} chunks from {settings.qdrant_dir}", flush=True)
    stats: dict[str, object] = {"chunks": len(chunks)}

    colbert = ColbertLeg(threads=args.threads)
    started = time.perf_counter()
    colbert.load()
    load_s = time.perf_counter() - started
    started = time.perf_counter()
    rows = colbert.encode_documents(texts)
    colbert_s = time.perf_counter() - started
    lengths = np.array([r.shape[0] for r in rows])
    stats["colbert"] = {
        "model": colbert.model,
        "load_s": round(load_s, 1),
        "encode_s": round(colbert_s, 1),
        "ms_per_chunk": round(colbert_s * 1000 / len(texts), 1),
        "tokens_mean": round(float(lengths.mean()), 1),
        "tokens_max": int(lengths.max()),
        "tokens_total": int(lengths.sum()),
        "dim": int(rows[0].shape[1]),
        "float32_mb": round(float(lengths.sum()) * rows[0].shape[1] * 4 / 2**20, 1),
    }
    print(stats["colbert"], flush=True)
    del colbert

    splade = SpladeLeg(threads=args.threads)
    started = time.perf_counter()
    splade.load()
    load_s = time.perf_counter() - started
    started = time.perf_counter()
    sparse = splade.encode_documents(texts)
    splade_s = time.perf_counter() - started
    nnz = np.array([len(v.indices) for v in sparse])
    stats["splade"] = {
        "model": splade.model,
        "load_s": round(load_s, 1),
        "encode_s": round(splade_s, 1),
        "ms_per_chunk": round(splade_s * 1000 / len(texts), 1),
        "nnz_mean": round(float(nnz.mean()), 1),
        "nnz_max": int(nnz.max()),
        "nnz_total": int(nnz.sum()),
        "float32_mb": round(float(nnz.sum()) * 8 / 2**20, 1),
    }
    print(stats["splade"], flush=True)

    np.savez(
        args.out,
        ids=np.array([c.id for c in chunks]),
        colbert_rows=np.concatenate(rows).astype(np.float32),
        colbert_offsets=np.concatenate([[0], np.cumsum(lengths)]),
        splade_indices=np.concatenate([np.asarray(v.indices, dtype=np.int64) for v in sparse]),
        splade_values=np.concatenate([np.asarray(v.values, dtype=np.float32) for v in sparse]),
        splade_offsets=np.concatenate([[0], np.cumsum(nnz)]),
    )
    Path(args.out).with_suffix(".json").write_text(json.dumps(stats, indent=1) + "\n")
    print(f"saved {args.out} ({os.path.getsize(args.out) / 2**20:.0f} MB)", flush=True)


class SavedLegs:
    """The vectors `encode` saved, by chunk id."""

    def __init__(self, path: str) -> None:
        data = np.load(path)
        self.row = {cid: i for i, cid in enumerate(data["ids"].tolist())}
        self.colbert_rows = data["colbert_rows"]
        self.colbert_offsets = data["colbert_offsets"]
        self.splade_indices = data["splade_indices"]
        self.splade_values = data["splade_values"]
        self.splade_offsets = data["splade_offsets"]

    def colbert(self, chunk_id: str) -> np.ndarray:
        i = self.row[chunk_id]
        return self.colbert_rows[self.colbert_offsets[i] : self.colbert_offsets[i + 1]]

    def splade(self, chunk_id: str) -> SparseVec:
        i = self.row[chunk_id]
        lo, hi = self.splade_offsets[i], self.splade_offsets[i + 1]
        return SparseVec(self.splade_indices[lo:hi].tolist(), self.splade_values[lo:hi].tolist())


def build(args: argparse.Namespace) -> None:
    source = _settings(args.source)
    target = _settings(args.data_dir)
    config = vector_config(Settings(vector_config=args.config))
    legs = SavedLegs(args.legs)
    pick = {"colbert": legs.colbert, "splade": legs.splade}
    src = open_client(source)
    collection = source.collection_name()
    meta = dict(src.get_collection(collection).config.metadata or {})
    chunking = {k: v for k, v in meta.items() if k in ("chunk_size", "chunk_overlap")}
    dst = open_client(target, create=True)
    store = VectorStore(dst, target.collection_name(), vectors=config)
    store.drop()
    store.ensure(int(meta["dim"]), str(meta["embed_model"]), chunking)
    started = time.perf_counter()
    written = 0
    batch: list = []

    def flush() -> None:
        chunks = [Chunk.model_validate(p.payload) for p in batch]
        dense = [p.vector["dense"] for p in batch]
        sparse = [SparseVec(p.vector["sparse"].indices, p.vector["sparse"].values) for p in batch]
        extra = {name: [pick[name](c.id) for c in chunks] for name in config.leg_names}
        store.upsert(chunks, dense, sparse, extra)

    for point in _scroll(src, collection, True):
        batch.append(point)
        if len(batch) == BATCH:
            flush()
            written += len(batch)
            batch = []
            print(f"\r{written} points", end="", flush=True)
    if batch:
        flush()
        written += len(batch)
    print(f"\r{written} points written in {time.perf_counter() - started:.0f} s", flush=True)
    src.close()
    dst.close()
    print(f"{store.vectors.name}: {store.vectors.leg_names} -> {target.qdrant_dir}")


def measure(args: argparse.Namespace) -> None:
    settings = _settings(args.data_dir)
    disk = sum(p.stat().st_size for p in settings.qdrant_dir.rglob("*") if p.is_file())
    before = _rss_mb()
    started = time.perf_counter()
    client = open_client(settings)
    collection = settings.collection_name()
    count = client.count(collection).count
    open_s = time.perf_counter() - started
    after = _rss_mb()
    meta = dict(client.get_collection(collection).config.metadata or {})
    client.close()
    print(
        json.dumps(
            {
                "data_dir": str(settings.data_dir),
                "vector_config": meta.get("vector_config"),
                "legs": meta.get("legs"),
                "points": count,
                "disk_mb": round(disk / 2**20, 1),
                "open_s": round(open_s, 2),
                "rss_before_mb": round(before, 1),
                "rss_after_mb": round(after, 1),
                "rss_delta_mb": round(after - before, 1),
            },
            indent=1,
        )
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("encode", help="encode both legs over an index's chunks and save them")
    p.add_argument("--from", dest="source", required=True, help="data dir of the hybrid index")
    p.add_argument("--out", required=True, help=".npz file for the vectors (+ .json stats)")
    p.add_argument("--threads", type=int, default=None, help="ONNX runtime threads per model")
    p.set_defaults(func=encode)
    p = sub.add_parser("build", help="copy the hybrid index and add a config's legs")
    p.add_argument("--from", dest="source", required=True, help="data dir of the hybrid index")
    p.add_argument("--legs", required=True, help="the .npz `encode` wrote")
    p.add_argument("--config", required=True, help="the vector config to build (its legs)")
    p.add_argument("--data-dir", required=True, help="data dir for the new index")
    p.set_defaults(func=build)
    p = sub.add_parser("measure", help="disk, open time, resident memory and counts of an index")
    p.add_argument("--data-dir", required=True)
    p.set_defaults(func=measure)
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    sys.exit(main())
