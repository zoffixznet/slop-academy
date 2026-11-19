"""Lab 70 at the main corpus's size: what the access filter costs when a user may read a
small share of a large index.

The handbook is thirteen pages, too small to show the post-filter's shortfall or a payload
index's effect. This script copies the main index (vectors and payloads, no re-embedding)
into memory, gives each document a synthetic owner (one of `T` tenants, by a hash of its
path), and asks the first golden questions as the tenant that owns each question's expected
page. Three measurements:

- `recall`: hit@k of the expected page through the real `Retriever` (dense and sparse legs,
  RRF), unfiltered (everyone reads everything, the baseline), pre-filtered and
  post-filtered, at two `fetch_k` values and several tenant counts; how many results came
  back, and how often none did.
- `latency`: store-level search time (both legs, query vectors computed once) with no
  condition, with a guest's condition (every chunk of the real index is public) and with a
  tenant's, in the embedded store.
- `server`: the same collection on a Qdrant server, with and without a keyword payload index
  on `allowed_groups`: filtered dense search time, and recall against an exact search.
  Needs a Qdrant server at `--qdrant-url` (for example `docker compose up -d qdrant`).

    uv run python scripts/lab70_scale.py --cases 40 --out lab70-scale.json
    uv run python scripts/lab70_scale.py --cases 40 --server --qdrant-url http://localhost:6333

Needs the main index built (`slop ingest`) and the embedder for the questions.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import time
from pathlib import Path

from qdrant_client import QdrantClient, models

from slop_academy.access import Principal, acting_as
from slop_academy.config import get_settings
from slop_academy.evals.datasets import load_dataset
from slop_academy.evals.stats import bootstrap_mean
from slop_academy.runtime import build_runtime
from slop_academy.store.qdrant import VectorStore
from slop_academy.store.retriever import Retriever, access_filter
from slop_academy.store.vectors import DENSE


def tenant_of(path: str, tenants: int) -> str:
    return f"t{int(hashlib.sha256(path.encode()).hexdigest(), 16) % tenants:03d}"


def rate(values: list[float]) -> dict:
    iv = bootstrap_mean(values)
    return {"mean": round(iv.mean, 3), "lo": round(iv.lo, 3), "hi": round(iv.hi, 3), "n": iv.n}


def ms_stats(times: list[float]) -> dict:
    times = sorted(times)
    return {
        "median_ms": round(statistics.median(times), 3),
        "p95_ms": round(times[int(0.95 * (len(times) - 1))], 3),
        "n": len(times),
    }


class Fixed:
    """A dense encoder that returns vectors computed beforehand, by question text."""

    def __init__(self, name: str, vectors: dict[str, list[float]]) -> None:
        self.name, self.vectors = name, vectors

    def embed_query(self, text: str) -> list[float]:
        return self.vectors[text]

    def embed_documents(self, texts):  # pragma: no cover - never ingests
        raise NotImplementedError


def read_points(store: VectorStore) -> list[models.Record]:
    out, offset = [], None
    while True:
        points, offset = store.client.scroll(
            store.collection, limit=256, offset=offset, with_payload=True, with_vectors=True
        )
        out.extend(points)
        if offset is None:
            return out


def copy_collection(src: VectorStore, client: QdrantClient, name: str, points, tenants: int):
    info = src.client.get_collection(src.collection)
    client.create_collection(
        name,
        vectors_config=info.config.params.vectors,
        sparse_vectors_config=info.config.params.sparse_vectors,
        metadata=info.config.metadata,
    )
    batch = []
    for p in points:
        payload = dict(p.payload or {})
        payload["allowed_groups"] = [tenant_of(payload["path"], tenants)] if tenants else []
        batch.append(models.PointStruct(id=p.id, vector=p.vector, payload=payload))
        if len(batch) == 256:
            client.upsert(name, batch, wait=True)
            batch = []
    if batch:
        client.upsert(name, batch, wait=True)
    return VectorStore(client, name, vectors=src.vectors)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--cases", type=int, default=40)
    ap.add_argument("--tenants", default="10,100")
    ap.add_argument("--server", action="store_true")
    ap.add_argument("--qdrant-url", default="http://localhost:6333")
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)
    tenant_counts = [int(t) for t in args.tenants.split(",")]

    settings = get_settings()
    cases = [
        c
        for c in load_dataset("golden").cases
        if c.expected_sources and not getattr(c, "should_refuse", False)
    ][: args.cases]
    with build_runtime(settings) as rt:
        rt.store.require()
        vectors = {c.question: rt.dense.embed_query(c.question) for c in cases}
        sparse = {c.question: rt.sparse.encode_query(c.question) for c in cases}
        points = read_points(rt.store)
        dense_name, src = rt.dense.name, rt.store
        top_k = settings.top_k
        results: dict = {"cases": len(cases), "points": len(points), "top_k": top_k}

        client = QdrantClient(":memory:")
        dense = Fixed(dense_name, vectors)

        # --- recall ---------------------------------------------------------------------------
        recall: dict = {}
        for tenants in tenant_counts:
            store = copy_collection(src, client, f"t{tenants}", points, tenants)
            for fetch_k in (20, 50):
                for mode in ("unfiltered", "pre", "post"):
                    r = Retriever(
                        store,
                        dense,
                        rt.sparse,
                        top_k=top_k,
                        fetch_k=fetch_k,
                        access="off" if mode == "unfiltered" else mode,
                    )
                    found, returned, empty = [], [], []
                    for c in cases:
                        expected = {s.path for s in c.expected_sources}
                        owner = tenant_of(c.expected_sources[0].path, tenants)
                        with acting_as(Principal(f"user-{owner}", frozenset({owner}))):
                            hits = r.search(c.question)
                        readable = {p for p in expected if tenant_of(p, tenants) == owner}
                        found.append(float(any(h.chunk.path in readable for h in hits)))
                        returned.append(float(len(hits)))
                        empty.append(float(not hits))
                    recall[f"T{tenants}-fetch{fetch_k}-{mode}"] = {
                        "hit": rate(found),
                        "mean_results": round(statistics.fmean(returned), 2),
                        "no_results": rate(empty),
                    }
                    print(
                        f"recall T{tenants} fetch{fetch_k} {mode}: "
                        f"{json.dumps(recall[f'T{tenants}-fetch{fetch_k}-{mode}'])}",
                        flush=True,
                    )
        results["recall"] = recall

        # --- latency, embedded ----------------------------------------------------------------
        public = copy_collection(src, client, "public", points, 0)
        latency: dict = {}
        tenanted = VectorStore(client, f"t{tenant_counts[-1]}", vectors=src.vectors)
        conditions = [
            ("none", public, None),
            ("guest (all public)", public, access_filter(Principal("guest"))),
            (
                f"one tenant of {tenant_counts[-1]}",
                tenanted,
                access_filter(Principal("u", frozenset({"t000"}))),
            ),
        ]
        for name, store, flt in conditions:
            times = []
            for _ in range(args.repeats):
                for c in cases:
                    t = time.perf_counter()
                    store.dense_search(vectors[c.question], 20, flt)
                    store.sparse_search(sparse[c.question], 20, flt)
                    times.append((time.perf_counter() - t) * 1000)
            latency[name] = ms_stats(times)
            print(f"latency {name}: {json.dumps(latency[name])}", flush=True)
        results["latency_embedded"] = latency
        if args.out:
            args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")

        # --- a Qdrant server, with and without the payload index ------------------------------
        if args.server:
            server = QdrantClient(url=args.qdrant_url, timeout=120)
            tenants = tenant_counts[-1]
            out: dict = {}
            for indexed in (False, True):
                name = f"lab70-t{tenants}-{'indexed' if indexed else 'plain'}"
                if server.collection_exists(name):
                    server.delete_collection(name)
                info = src.client.get_collection(src.collection)
                server.create_collection(
                    name,
                    vectors_config=info.config.params.vectors,
                    sparse_vectors_config=info.config.params.sparse_vectors,
                )
                if indexed:
                    server.create_payload_index(
                        name, "allowed_groups", field_schema=models.PayloadSchemaType.KEYWORD
                    )
                copy = []
                for p in points:
                    payload = dict(p.payload or {})
                    payload["allowed_groups"] = [tenant_of(payload["path"], tenants)]
                    copy.append(models.PointStruct(id=p.id, vector=p.vector, payload=payload))
                for i in range(0, len(copy), 256):
                    server.upsert(name, copy[i : i + 256], wait=True)
                deadline = time.monotonic() + 600
                while time.monotonic() < deadline:
                    status = server.get_collection(name).status
                    if status == models.CollectionStatus.GREEN:
                        break
                    time.sleep(2)
                times, overlap = [], []
                for _ in range(args.repeats):
                    for c in cases:
                        owner = tenant_of(c.expected_sources[0].path, tenants)
                        flt = access_filter(Principal("u", frozenset({owner})))
                        t = time.perf_counter()
                        got = server.query_points(
                            name,
                            query=vectors[c.question],
                            using=DENSE,
                            limit=20,
                            query_filter=flt,
                        ).points
                        times.append((time.perf_counter() - t) * 1000)
                        exact = server.query_points(
                            name,
                            query=vectors[c.question],
                            using=DENSE,
                            limit=20,
                            query_filter=flt,
                            search_params=models.SearchParams(exact=True),
                        ).points
                        want = {p.id for p in exact}
                        overlap.append(len(want & {p.id for p in got}) / max(len(want), 1))
                out["indexed" if indexed else "plain"] = {
                    **ms_stats(times),
                    "recall_vs_exact": rate(overlap),
                    "status": str(server.get_collection(name).status),
                }
                print(
                    f"server {name}: {json.dumps(out['indexed' if indexed else 'plain'])}",
                    flush=True,
                )
                server.delete_collection(name)
            results["server"] = {"tenants": tenants, **out}
    if args.out:
        args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
