"""Sweep a Qdrant server's dense index settings over the real vectors: recall@10 against an
exhaustive search, query latency, and memory, one row per configuration.

    # 1. embed the golden and golden-hard questions once (needs the embedding model)
    uv run python scripts/lab54_index_sweep.py embed --out lab54-queries.json
    # 2. copy the built collection once per configuration and measure (CPU only)
    uv run python scripts/lab54_index_sweep.py sweep --queries lab54-queries.json --out lab54-sweep.json
    # 3. memory slope: synthetic collections of N points (real vectors plus noisy copies)
    uv run python scripts/lab54_index_sweep.py memory --queries lab54-queries.json --points 100000

Every copy carries both named vectors, the payloads and the collection metadata, so
`SLOP_COLLECTION=docs-<name> slop eval run` accepts it. Collections are named
`<source>-<config>` and left in place for the eval runs; `--drop` removes them first.
Measured memory needs the server's container (`--container`, default `slop-qdrant`).
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import time
from dataclasses import asdict
from pathlib import Path

import httpx
import numpy as np
from qdrant_client import QdrantClient, models

from slop_academy.config import Settings
from slop_academy.evals.datasets import load_dataset
from slop_academy.store.embeddings import dense_encoder
from slop_academy.store.qdrant import DENSE, IndexParams, VectorStore

# Qdrant's defaults leave a few thousand vectors without a graph: segments stay under
# indexing_threshold (KB), and a segment under full_scan_threshold (KB) is scanned anyway.
# indexing_threshold 0 switches indexing off altogether, so 1 KB is the smallest value that
# builds a graph; full_scan_threshold must be at least 10 KB (about three vectors).
GRAPH = {"indexing_threshold": 1, "full_scan_threshold": 10}
EFS = [4, 8, 16, 32, 64, 128]

# name -> (build settings, the searches to measure on it)
CONFIGS: dict[str, tuple[IndexParams, list[IndexParams]]] = {
    "default": (IndexParams(), [IndexParams(), IndexParams(hnsw_ef=4)]),
    "m4-default": (IndexParams(hnsw_m=4), [IndexParams(), IndexParams(hnsw_ef=4)]),
    **{
        f"m{m}": (
            IndexParams(hnsw_m=m, **GRAPH),
            [IndexParams(), *(IndexParams(hnsw_ef=ef) for ef in EFS)]
            + ([IndexParams(exact=True)] if m == 16 else []),
        )
        for m in (4, 8, 16, 32)
    },
    "scalar": (
        IndexParams(quantization="scalar", **GRAPH),
        [
            IndexParams(),
            IndexParams(rescore=False),
            IndexParams(rescore=True),
            IndexParams(rescore=True, oversampling=2),
            IndexParams(exact=True),
        ],
    ),
    "binary": (
        IndexParams(quantization="binary", **GRAPH),
        [
            IndexParams(),
            IndexParams(rescore=False),
            IndexParams(rescore=True),
            *(IndexParams(rescore=True, oversampling=o) for o in (2, 4, 8)),
            IndexParams(exact=True),
            IndexParams(exact=True, rescore=True, oversampling=4),
        ],
    ),
}


def embed(args: argparse.Namespace) -> None:
    questions = [c.question for name in args.datasets for c in load_dataset(name).cases]
    encoder = dense_encoder(Settings())
    vectors = [encoder.embed_query(q) for q in questions]
    with open(args.out, "w") as f:
        json.dump({"questions": questions, "vectors": vectors}, f)
    print(f"{len(vectors)} query vectors -> {args.out}")


def search_params(p: IndexParams) -> dict:
    sp = p.search_params()
    return sp.model_dump(exclude_none=True) if sp else {}


class Server:
    def __init__(self, url: str, container: str | None) -> None:
        self.client = QdrantClient(url=url, timeout=120)
        self.http = httpx.Client(base_url=url, timeout=60)
        self.api = self.client._client.http.search_api
        self.container = container

    def query(self, collection: str, vector: list[float], p: IndexParams, k: int = 20):
        """Ids of the top k, the client-side and the server-reported seconds. The client's own
        REST call, one level down so the server's `time` field is kept."""
        request = models.QueryRequest(query=vector, using=DENSE, limit=k, params=p.search_params())
        start = time.perf_counter()
        res = self.api.query_points(collection, query_request=request)
        took = time.perf_counter() - start
        return [pt.id for pt in res.result.points], took, res.time

    def dense_segments(self, collection: str) -> list[dict]:
        """Per segment: points, dense vectors in a graph, and the dense index type."""
        t = self.http.get("/telemetry", params={"details_level": 10}).json()["result"]
        for c in t["collections"]["collections"]:
            if c["id"] == collection:
                return [
                    {
                        "points": s["info"]["num_points"],
                        "indexed": s["info"]["vector_data"][DENSE]["num_indexed_vectors"],
                        "index": s["config"]["vector_data"][DENSE]["index"]["type"],
                    }
                    for shard in c["shards"]
                    for s in shard["local"]["segments"]
                ]
        return []

    def wait_indexed(self, collection: str, graph: bool, timeout: float = 900) -> float:
        """Seconds until the optimizer is done: status green and, when a graph is expected,
        the count of dense vectors in a graph steady for five polls (a small appendable
        segment under indexing_threshold keeps a plain index for good).
        `indexed_vectors_count` is no use here: it counts the sparse index too."""
        start, last, steady = time.monotonic(), -1, 0
        while time.monotonic() - start < timeout:
            info = self.client.get_collection(collection)
            indexed = sum(s["indexed"] for s in self.dense_segments(collection))
            steady = steady + 1 if indexed == last else 0
            last = indexed
            if info.status == models.CollectionStatus.GREEN and (
                not graph or indexed >= info.points_count or (indexed and steady >= 5)
            ):
                return time.monotonic() - start
            time.sleep(1)
        raise TimeoutError(f"{collection} not indexed after {timeout}s")

    def rss(self) -> int | None:
        if not self.container:
            return None
        out = subprocess.run(
            # pid 1 is the image's entrypoint script; the server is the process named qdrant
            [
                "docker",
                "exec",
                self.container,
                "sh",
                "-c",
                "grep VmRSS /proc/$(pidof qdrant)/status",
            ],
            capture_output=True,
            text=True,
        )
        return int(out.stdout.split()[1]) * 1024 if out.returncode == 0 else None

    def settled_disk_bytes(self, collection: str, timeout: float = 120) -> dict | None:
        """disk_bytes once two reads five seconds apart agree: the optimizer deletes the
        segments it replaced a little after the collection turns green."""
        start, last = time.monotonic(), None
        while time.monotonic() - start < timeout:
            now = self.disk_bytes(collection)
            if now == last:
                return now
            last = now
            time.sleep(5)
        return last

    def disk_bytes(self, collection: str) -> dict | None:
        """File sizes of the collection's segments by part: original vectors, quantized
        vectors, the dense graph, and the rest (sparse index, payloads, id tracker). Under the
        default settings each part is loaded (or mapped) into RAM, so this is the memory the
        collection asks for. An appendable segment preallocates its vector file in chunks."""
        if not self.container:
            return None
        out = subprocess.run(
            ["docker", "exec", self.container, "find",
             f"/qdrant/storage/collections/{collection}/0/segments",
             "-type", "f", "-printf", "%s %P\\n"],
            capture_output=True,
            text=True,
        )  # fmt: skip
        if out.returncode != 0:
            return None
        parts = {"vectors": 0, "quantized": 0, "graph": 0, "other": 0}
        for line in out.stdout.splitlines():
            size, path = line.split(" ", 1)
            if f"vector_index-{DENSE}/" in path:
                parts["graph"] += int(size)
            elif f"vector_storage-{DENSE}/" in path:
                parts["quantized" if "quantized" in path else "vectors"] += int(size)
            else:
                parts["other"] += int(size)
        return parts


def copy_collection(srv: Server, source: str, target: str, params: IndexParams) -> int:
    """A copy of `source` built with `params`: same vectors, payloads and metadata."""
    client = srv.client
    meta = dict(client.get_collection(source).config.metadata or {})
    if client.collection_exists(target):
        return client.count(target).count
    store = VectorStore(client, target, params)
    chunking = {k: v for k, v in meta.items() if k not in ("embed_model", "dim")}
    store.ensure(meta["dim"], meta["embed_model"], chunking)
    offset, n = None, 0
    while True:
        points, offset = client.scroll(
            source, limit=256, offset=offset, with_payload=True, with_vectors=True
        )
        client.upsert(
            target,
            points=[
                models.PointStruct(id=p.id, vector=p.vector, payload=p.payload) for p in points
            ],
            wait=True,
        )
        n += len(points)
        if offset is None:
            return n


def pct(xs: list[float], q: float) -> float:
    return round(float(np.percentile(xs, q)) * 1000, 2)


class Truth:
    """Exact top-k by brute force over the stored vectors, in NumPy. Recall is tie-aware: a
    returned point counts when its true score reaches the k-th best, so two identical chunks
    swapping places is not a miss."""

    def __init__(self, ids: list, data: np.ndarray, queries: list[list[float]]) -> None:
        self.row = {pid: i for i, pid in enumerate(ids)}
        qs = np.asarray(queries, dtype=np.float32)
        qs /= np.linalg.norm(qs, axis=1, keepdims=True)
        self.scores = qs @ data.T  # cosine: data rows are normalized
        self.kth = {k: -np.sort(-self.scores, axis=1)[:, k - 1] for k in (10, 20)}

    def recall(self, qi: int, ids: list, k: int) -> float:
        floor = self.kth[k][qi] - 1e-5
        return float(sum(self.scores[qi, self.row[pid]] >= floor for pid in ids[:k])) / k


def load_dense(client: QdrantClient, collection: str) -> tuple[list, np.ndarray]:
    ids, rows, offset = [], [], None
    while True:
        pts, offset = client.scroll(
            collection, limit=1024, offset=offset, with_vectors=[DENSE], with_payload=False
        )
        ids += [p.id for p in pts]
        rows += [p.vector[DENSE] for p in pts]
        if offset is None:
            break
    data = np.asarray(rows, dtype=np.float32)
    return ids, data / np.linalg.norm(data, axis=1, keepdims=True)


def measure(srv: Server, collection: str, p: IndexParams, vectors, truth: Truth, rounds: int):
    for v in vectors[:20]:  # warm up
        srv.query(collection, v, p)
    r10, r20, client_s, server_s = [], [], [], []
    for r in range(rounds):
        for qi, v in enumerate(vectors):
            ids, took, server = srv.query(collection, v, p)
            client_s.append(took)
            server_s.append(server)
            if r == 0:
                r10.append(truth.recall(qi, ids, 10))
                r20.append(truth.recall(qi, ids, 20))
    return {
        "recall@10": round(statistics.fmean(r10), 4),
        "recall@20": round(statistics.fmean(r20), 4),
        "queries_below_1": int(sum(x < 1 for x in r10)),
        "p50_ms": pct(client_s, 50),
        "p95_ms": pct(client_s, 95),
        "server_p50_ms": pct(server_s, 50),
        "server_p95_ms": pct(server_s, 95),
    }


def expected_bytes(n: int, dim: int, params: IndexParams) -> dict:
    """Vectors at four bytes a value, the quantized copy, and about 2*m links of four bytes per
    point on the bottom layer of the graph (the upper layers add a few percent)."""
    quantized = {"scalar": n * dim, "binary": n * dim // 8}.get(params.quantization, 0)
    m = params.hnsw_m or 16
    return {"vectors": n * dim * 4, "quantized": quantized, "graph": n * 2 * m * 4}


def sweep(args: argparse.Namespace) -> None:
    q = json.loads(Path(args.queries).read_text())
    vectors = q["vectors"]
    srv = Server(args.url, args.container)
    truth_p = IndexParams(exact=True)
    truth = Truth(*load_dense(srv.client, args.source), vectors)
    n = srv.client.count(args.source).count
    dim = len(vectors[0])
    rows = [
        {
            "config": "source exact",
            "collection": args.source,
            "search": search_params(truth_p),
            **measure(srv, args.source, truth_p, vectors, truth, args.rounds),
        }
    ]
    print(json.dumps(rows[0]))
    for name, (build, searches) in CONFIGS.items():
        if args.only and name not in args.only:
            continue
        target = f"{args.source}-{name}"
        if args.drop and srv.client.collection_exists(target):
            srv.client.delete_collection(target)
        start = time.monotonic()
        copy_collection(srv, args.source, target, build)
        graph = build.indexing_threshold is not None
        waited = srv.wait_indexed(target, graph)
        built = time.monotonic() - start
        segs = srv.dense_segments(target)
        disk = srv.settled_disk_bytes(target)
        for s in searches:
            row = {
                "config": name,
                "collection": target,
                "build": {k: v for k, v in asdict(build).items() if v not in (None, "none", False)},
                "search": search_params(s),
                "build_s": round(built, 1),
                "index_wait_s": round(waited, 1),
                "segments": len(segs),
                "graph_segments": sum(seg["index"] == "hnsw" for seg in segs),
                "expected_bytes": expected_bytes(n, dim, build),
                "disk_bytes": disk,
                **measure(srv, target, s, vectors, truth, args.rounds),
            }
            rows.append(row)
            print(json.dumps(row))
    with open(args.out, "w") as f:
        json.dump({"points": n, "dim": dim, "queries": len(vectors), "rows": rows}, f, indent=1)


def memory(args: argparse.Namespace) -> None:
    """Synthetic collections (dense only) of `--points` vectors: the real ones plus noisy
    copies, normalized. Measures resident memory before and after each build, then recall and
    latency on it, and drops it before the next."""
    q = json.loads(Path(args.queries).read_text())
    vectors = q["vectors"]
    srv = Server(args.url, args.container)
    client = srv.client
    _, base = load_dense(client, args.source)
    rng = np.random.default_rng(0)
    rows_needed = args.points
    reps = -(-rows_needed // len(base))
    data = np.concatenate(
        [base] + [base + rng.normal(0, args.noise, base.shape) for _ in range(reps - 1)]
    )[:rows_needed].astype(np.float32)
    data /= np.linalg.norm(data, axis=1, keepdims=True)
    dim = data.shape[1]
    # At this size the segments pass Qdrant's default thresholds: the defaults build a graph.
    configs = {
        "float": IndexParams(),
        "float-m4": IndexParams(hnsw_m=4),
        "scalar": IndexParams(quantization="scalar"),
        "binary": IndexParams(quantization="binary"),
        "binary-ondisk": IndexParams(quantization="binary"),
    }
    rows = []
    for name, params in configs.items():
        if args.only and name not in args.only:
            continue
        target = f"{args.source}-synth-{name}"
        if client.collection_exists(target):
            client.delete_collection(target)
        time.sleep(3)
        before = srv.rss()
        on_disk = name.endswith("ondisk")
        client.create_collection(
            target,
            vectors_config={
                DENSE: models.VectorParams(
                    size=dim, distance=models.Distance.COSINE, on_disk=on_disk
                )
            },
            hnsw_config=params.hnsw_config(),
            optimizers_config=params.optimizers_config(),
            quantization_config=models.BinaryQuantization(
                binary=models.BinaryQuantizationConfig(always_ram=True)
            )
            if on_disk
            else params.quantization_config(),
        )
        start = time.monotonic()
        for i in range(0, len(data), 1024):
            client.upsert(
                target,
                points=[
                    models.PointStruct(id=j, vector={DENSE: data[j].tolist()})
                    for j in range(i, min(i + 1024, len(data)))
                ],
                wait=False,
            )
        srv.wait_indexed(target, graph=True, timeout=1800)
        built = time.monotonic() - start
        # Ground truth by brute force, never exact=True: on a quantized collection that
        # scans the quantized vectors.
        truth = Truth(list(range(len(data))), data, vectors)
        searches = [IndexParams()]
        if params.quantization == "binary":
            searches += [IndexParams(rescore=True, oversampling=o) for o in (2, 4)]
        segs = srv.dense_segments(target)
        disk = srv.settled_disk_bytes(target)
        for s in searches:
            row = {
                "config": name,
                "points": len(data),
                "on_disk": on_disk,
                "search": search_params(s),
                "build_s": round(built, 1),
                "segments": len(segs),
                "graph_segments": sum(seg["index"] == "hnsw" for seg in segs),
                "expected_bytes": expected_bytes(len(data), dim, params),
                "disk_bytes": disk,
                **measure(srv, target, s, vectors, truth, 1),
            }
            rows.append(row)
        after = srv.rss()
        for row in rows[-len(searches) :]:
            row["rss_before"], row["rss_after"] = before, after
            row["rss_delta"] = after - before if before and after else None
            print(json.dumps(row))
        client.delete_collection(target)
    with open(args.out, "w") as f:
        json.dump({"rows": rows}, f, indent=1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("embed")
    e.add_argument("--datasets", nargs="+", default=["golden", "golden-hard"])
    e.add_argument("--out", default="lab54-queries.json")
    for name in ("sweep", "memory"):
        s = sub.add_parser(name)
        s.add_argument("--url", default=os.environ.get("SLOP_QDRANT_URL", "http://localhost:6333"))
        s.add_argument("--source", default=os.environ.get("SLOP_COLLECTION", "docs"))
        s.add_argument("--queries", default="lab54-queries.json")
        s.add_argument("--container", default="slop-qdrant")
        s.add_argument("--only", nargs="*")
        s.add_argument("--out", default=f"lab54-{name}.json")
    sub.choices["sweep"].add_argument("--rounds", type=int, default=2)
    sub.choices["sweep"].add_argument("--drop", action="store_true")
    sub.choices["memory"].add_argument("--points", type=int, default=100_000)
    sub.choices["memory"].add_argument("--noise", type=float, default=0.02)
    args = ap.parse_args()
    {"embed": embed, "sweep": sweep, "memory": memory}[args.cmd](args)


if __name__ == "__main__":
    main()
