"""A small knowledge graph over the corpus, and an `Expander` that retrieves by graph
neighbourhood.

The graph is one SQLite file (`graph.sqlite` under the data dir): entities under a normalised
key, the surface forms seen for each (aliases), which chunks mention which entity, and typed
edges between entities found in the same chunk. Extractions are keyed by chunk id and
`doc_hash`, so a rebuild only extracts chunks whose text changed. `scripts/build_graph.py`
fills it with the chat model (see `graph_extract.py`); `GraphExpander` reads it at query time.
"""

from __future__ import annotations

import math
import re
import sqlite3
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..errors import ConfigError
from ..logs import get_logger, log_event
from ..schemas import Chunk, RetrievedChunk
from .embeddings import DenseEncoder
from .qdrant import VectorStore

log = get_logger("graph")

ENTITY_TYPES = ("class", "function", "parameter", "setting", "concept", "framework")
RELATIONS = ("configures", "returns", "raises", "part_of", "alternative_to")

SCHEMA = """
CREATE TABLE IF NOT EXISTS extractions (
    chunk_id TEXT PRIMARY KEY, doc_hash TEXT NOT NULL, source TEXT NOT NULL,
    model TEXT NOT NULL, seconds REAL NOT NULL, entities INTEGER NOT NULL,
    relations INTEGER NOT NULL, error TEXT
);
CREATE TABLE IF NOT EXISTS entities (
    id INTEGER PRIMARY KEY, key TEXT NOT NULL UNIQUE, name TEXT NOT NULL, type TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS aliases (
    alias TEXT PRIMARY KEY, entity_id INTEGER NOT NULL REFERENCES entities(id)
);
CREATE TABLE IF NOT EXISTS mentions (
    entity_id INTEGER NOT NULL, chunk_id TEXT NOT NULL, PRIMARY KEY (entity_id, chunk_id)
);
CREATE INDEX IF NOT EXISTS mentions_chunk ON mentions(chunk_id);
CREATE TABLE IF NOT EXISTS edges (
    src INTEGER NOT NULL, rel TEXT NOT NULL, dst INTEGER NOT NULL, chunk_id TEXT NOT NULL,
    PRIMARY KEY (src, rel, dst, chunk_id)
);
CREATE INDEX IF NOT EXISTS edges_chunk ON edges(chunk_id);
CREATE TABLE IF NOT EXISTS entity_vectors (
    entity_id INTEGER PRIMARY KEY, model TEXT NOT NULL, vec BLOB NOT NULL
);
"""

_ARTICLES = ("the ", "a ", "an ")
_KIND_WORDS = (
    " function",
    " method",
    " class",
    " parameter",
    " argument",
    " setting",
    " option",
    " decorator",
    " attribute",
    " field",
)
_FILE_EXT = {"py", "md", "mdx", "json", "yaml", "yml", "toml", "txt", "js", "ts", "ipynb"}
_SEPARATORS = re.compile(r"[\s_\-]+")
_CALL = re.compile(r"\([^()]*\)$")


def normalize(name: str) -> str:
    """The key an entity is stored under. `interrupt`, `interrupt()`,
    `langgraph.types.interrupt` and "the interrupt function" all become `interrupt`;
    `thread_id` and "thread id" both become `thread id`."""
    s = name.strip().strip("`'\"").strip()
    while _CALL.search(s):
        s = _CALL.sub("", s).strip()
    s = s.lower()
    for article in _ARTICLES:
        if s.startswith(article):
            s = s[len(article) :]
    for word in _KIND_WORDS:
        if s.endswith(word) and len(s) > len(word):
            s = s[: -len(word)]
    s = s.strip()
    if "." in s and " " not in s and not s.startswith("."):
        _, _, last = s.rpartition(".")
        if last and last not in _FILE_EXT:
            s = last  # a module or class prefix
    return _SEPARATORS.sub(" ", s).strip(" .:")


@dataclass
class GraphData:
    """The whole graph in memory, which is what a query needs: a few thousand chunks with a
    handful of entities each fit easily."""

    names: dict[int, str] = field(default_factory=dict)
    keys: dict[str, int] = field(default_factory=dict)  # normalised key or alias -> entity
    mentions: dict[int, set[str]] = field(default_factory=dict)  # entity -> chunk ids
    chunk_entities: dict[str, set[int]] = field(default_factory=dict)
    neighbours: dict[int, set[int]] = field(default_factory=dict)
    chunks: int = 0  # chunks extracted without an error

    def df(self, entity: int) -> int:
        return len(self.mentions.get(entity, ()))


class GraphStore:
    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        if str(path) != ":memory:":
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path), check_same_thread=False)
        self.db.executescript(SCHEMA)

    def close(self) -> None:
        self.db.close()

    # --- writing -------------------------------------------------------------------------

    def extracted(self) -> dict[str, str]:
        """chunk id -> the doc_hash it was extracted at (failed extractions excluded, so a
        rerun retries them)."""
        rows = self.db.execute("SELECT chunk_id, doc_hash FROM extractions WHERE error IS NULL")
        return dict(rows.fetchall())

    def _entity(self, name: str, type_: str) -> int | None:
        key = normalize(name)
        if not key:
            return None
        row = self.db.execute("SELECT entity_id FROM aliases WHERE alias = ?", (key,)).fetchone()
        if row is None:
            row = self.db.execute("SELECT id FROM entities WHERE key = ?", (key,)).fetchone()
        if row is None:
            cur = self.db.execute(
                "INSERT INTO entities(key, name, type) VALUES (?, ?, ?)", (key, name.strip(), type_)
            )
            eid = int(cur.lastrowid or 0)
        else:
            eid = int(row[0])
        surface = name.strip().strip("`").lower()
        for alias in {key, surface}:
            self.db.execute(
                "INSERT OR IGNORE INTO aliases(alias, entity_id) VALUES (?, ?)", (alias, eid)
            )
        return eid

    def save(
        self,
        chunk: Chunk,
        entities: list[tuple[str, str]],
        relations: list[tuple[str, str, str]],
        *,
        model: str,
        seconds: float,
        error: str | None = None,
    ) -> None:
        """Replace what the graph knows about one chunk. `entities` are (name, type) and
        `relations` (subject, relation, object), already cleaned."""
        with self.db:
            self._forget(chunk.id)
            ids: dict[str, int] = {}
            for name, type_ in entities:
                eid = self._entity(name, type_)
                if eid is None:
                    continue
                ids[normalize(name)] = eid
                self.db.execute(
                    "INSERT OR IGNORE INTO mentions(entity_id, chunk_id) VALUES (?, ?)",
                    (eid, chunk.id),
                )
            kept = 0
            for subj, rel, obj in relations:
                src, dst = ids.get(normalize(subj)), ids.get(normalize(obj))
                if src is None or dst is None or src == dst:
                    continue
                self.db.execute(
                    "INSERT OR IGNORE INTO edges(src, rel, dst, chunk_id) VALUES (?, ?, ?, ?)",
                    (src, rel, dst, chunk.id),
                )
                kept += 1
            self.db.execute(
                "INSERT OR REPLACE INTO extractions VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (chunk.id, chunk.doc_hash, chunk.source, model, seconds, len(ids), kept, error),
            )

    def _forget(self, chunk_id: str) -> None:
        self.db.execute("DELETE FROM mentions WHERE chunk_id = ?", (chunk_id,))
        self.db.execute("DELETE FROM edges WHERE chunk_id = ?", (chunk_id,))
        self.db.execute("DELETE FROM extractions WHERE chunk_id = ?", (chunk_id,))

    def prune(self, live: set[str]) -> int:
        """Drop extractions of chunks no longer in the index (or whose ids changed)."""
        stale = [c for (c,) in self.db.execute("SELECT chunk_id FROM extractions") if c not in live]
        with self.db:
            for chunk_id in stale:
                self._forget(chunk_id)
        return len(stale)

    def set_vectors(self, model: str, vectors: dict[int, list[float]]) -> None:
        with self.db:
            self.db.executemany(
                "INSERT OR REPLACE INTO entity_vectors VALUES (?, ?, ?)",
                [
                    (eid, model, np.asarray(v, dtype=np.float32).tobytes())
                    for eid, v in vectors.items()
                ],
            )

    # --- reading -------------------------------------------------------------------------

    def unembedded(self, model: str) -> list[tuple[int, str, str]]:
        rows = self.db.execute(
            "SELECT e.id, e.name, e.type FROM entities e LEFT JOIN entity_vectors v "
            "ON v.entity_id = e.id AND v.model = ? WHERE v.entity_id IS NULL "
            "AND e.id IN (SELECT entity_id FROM mentions)",
            (model,),
        )
        return [(int(i), n, t) for i, n, t in rows.fetchall()]

    def vectors(self, model: str) -> tuple[list[int], np.ndarray]:
        rows = self.db.execute(
            "SELECT entity_id, vec FROM entity_vectors WHERE model = ? ORDER BY entity_id", (model,)
        ).fetchall()
        if not rows:
            return [], np.zeros((0, 0), dtype=np.float32)
        ids = [int(r[0]) for r in rows]
        mat = np.vstack([np.frombuffer(r[1], dtype=np.float32) for r in rows])
        mat = mat / np.maximum(np.linalg.norm(mat, axis=1, keepdims=True), 1e-9)
        return ids, mat

    def load(self) -> GraphData:
        g = GraphData()
        for eid, key, name in self.db.execute("SELECT id, key, name FROM entities"):
            g.names[eid] = name
            g.keys[key] = eid
        for alias, eid in self.db.execute("SELECT alias, entity_id FROM aliases"):
            g.keys.setdefault(alias, eid)
        for eid, chunk_id in self.db.execute("SELECT entity_id, chunk_id FROM mentions"):
            g.mentions.setdefault(eid, set()).add(chunk_id)
            g.chunk_entities.setdefault(chunk_id, set()).add(eid)
        for src, dst in self.db.execute("SELECT DISTINCT src, dst FROM edges"):
            g.neighbours.setdefault(src, set()).add(dst)
            g.neighbours.setdefault(dst, set()).add(src)
        (g.chunks,) = self.db.execute(
            "SELECT COUNT(*) FROM extractions WHERE error IS NULL"
        ).fetchone()
        return g

    def stats(self) -> dict:
        one = lambda sql: self.db.execute(sql).fetchone()[0]  # noqa: E731
        return {
            "chunks": one("SELECT COUNT(*) FROM extractions WHERE error IS NULL"),
            "failed": one("SELECT COUNT(*) FROM extractions WHERE error IS NOT NULL"),
            "seconds": round(one("SELECT COALESCE(SUM(seconds), 0) FROM extractions"), 1),
            "entities": one("SELECT COUNT(DISTINCT entity_id) FROM mentions"),
            "mentions": one("SELECT COUNT(*) FROM mentions"),
            "edges": one("SELECT COUNT(*) FROM edges"),
            "cross_source_edges": one(
                "SELECT COUNT(*) FROM (SELECT DISTINCT a.src, a.dst FROM edges a "
                "JOIN mentions ms ON ms.entity_id = a.src JOIN mentions md ON md.entity_id = a.dst "
                "JOIN extractions xs ON xs.chunk_id = ms.chunk_id "
                "JOIN extractions xd ON xd.chunk_id = md.chunk_id WHERE xs.source != xd.source)"
            ),
        }

    def top_entities(self, n: int = 30) -> list[tuple[str, str, int, int]]:
        """(name, type, chunks mentioning it, edges touching it), most-mentioned first."""
        rows = self.db.execute(
            "SELECT e.name, e.type, COUNT(m.chunk_id) AS df, "
            "(SELECT COUNT(*) FROM edges WHERE src = e.id OR dst = e.id) "
            "FROM entities e JOIN mentions m ON m.entity_id = e.id "
            "GROUP BY e.id ORDER BY df DESC, e.name LIMIT ?",
            (n,),
        )
        return [(name, t, int(df), int(deg)) for name, t, df, deg in rows.fetchall()]


# --- linking a query to the graph -------------------------------------------------------------

_IDENT = re.compile(
    r"`([^`]+)`"  # anything in backticks
    r"|\b([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)+)(?:\(\))?"  # dotted paths
    r"|\b([A-Z][a-z0-9]+(?:[A-Z][a-z0-9]*)+)\b"  # CamelCase
    r"|\b([a-z0-9]+(?:_[a-z0-9]+)+)\b"  # snake_case
    r"|\b(\w+)\(\)"  # call()
)
_WORD = re.compile(r"[A-Za-z][\w.]*")
_STOP_WORDS = (
    "a an and are as at be between both by can do does for from how i in into is it its of on "
    "or should the their them then they this to two use used uses using vs was what when where "
    "which while who why will with without you your differ difference different each way ways "
    "work works"
)
_STOP = frozenset(_STOP_WORDS.split())


def query_identifiers(query: str) -> list[str]:
    return [next(g for g in m.groups() if g) for m in _IDENT.finditer(query)]


def query_ngrams(query: str, n: int = 3) -> list[str]:
    words = [w.strip(".").lower() for w in _WORD.findall(query)]
    out = []
    for size in range(1, n + 1):
        for i in range(len(words) - size + 1):
            gram = words[i : i + size]
            if gram[0] in _STOP or gram[-1] in _STOP:
                continue
            out.append(" ".join(gram))
    return out


class GraphExpander:
    """Satisfies `Expander`: seed entities from the query (identifiers, word n-grams that are
    entity names, and the entity names closest to the query embedding) and from the chunks of
    the top hybrid hits, add their one-hop neighbours, and rank chunks by the inverse-document-
    frequency weight of the seed and neighbour entities they mention. Entities mentioned by
    more than `max_df` of the extracted chunks are hubs and are ignored.

    The fusion is plain RRF, so what `expand()` returns decides how much of the top k the
    graph can take. It proposes at most `slots` new chunks, each one mentioning an entity the
    query itself names and (with `other_docs`) from a document the hits do not already cover,
    and repeats the first `k - 1 - slots` hits ahead of them, which keeps those hits in place:
    with one slot only the last place of the top k is contested. With `gap_only`, the new
    chunk must mention an entity the query names that none of the hits mentions: the graph
    fills a gap instead of adding a second chunk about something already covered. `slots=0`
    returns the whole ranked neighbourhood instead, hits included, and lets RRF sort it out."""

    def __init__(
        self,
        graph: GraphStore,
        store: VectorStore,
        dense: DenseEncoder | None = None,
        *,
        seed_hits: int = 3,
        limit: int = 20,
        max_df: float = 0.02,
        hop_weight: float = 0.5,
        hit_weight: float = 0.5,
        embed_top: int = 5,
        embed_min: float = 0.75,
        slots: int = 1,
        other_docs: bool = True,
        gap_only: bool = False,
    ) -> None:
        self.graph = graph
        self.store = store
        self.dense = dense
        self.seed_hits = seed_hits
        self.limit = limit
        self.max_df = max_df
        self.hop_weight = hop_weight
        self.hit_weight = hit_weight
        self.embed_top = embed_top
        self.embed_min = embed_min
        self.slots = slots
        self.other_docs = other_docs
        self.gap_only = gap_only
        self._data: GraphData | None = None
        self._vectors: tuple[list[int], np.ndarray] | None = None

    @property
    def data(self) -> GraphData:
        if self._data is None:
            self._data = self.graph.load()
        return self._data

    def _hub(self, entity: int) -> bool:
        g = self.data
        return g.df(entity) > max(3, self.max_df * g.chunks)

    def _idf(self, entity: int) -> float:
        g = self.data
        return math.log(1 + g.chunks / max(1, g.df(entity)))

    def link(self, query: str) -> dict[int, float]:
        """Seed entities named in the query, with a weight each."""
        g = self.data
        seeds: dict[int, float] = {}
        for raw in query_identifiers(query) + query_ngrams(query):
            key = normalize(raw)
            plural = (
                key[:-1] if len(key) > 4 and key.endswith("s") and not key.endswith("ss") else ""
            )
            for form in (raw.lower(), key, plural):
                if len(form) < 3:
                    # `re.S` normalises to "s", which the "s" of "what's" would match.
                    continue
                eid = g.keys.get(form)
                if eid is not None and not self._hub(eid):
                    seeds[eid] = 1.0
                    break
        for eid, sim in self._nearest(query):
            if not self._hub(eid):
                seeds.setdefault(eid, sim)
        return seeds

    def _nearest(self, query: str) -> list[tuple[int, float]]:
        if self.dense is None or self.embed_top <= 0:
            return []
        if self._vectors is None:
            self._vectors = self.graph.vectors(self.dense.name)
        ids, mat = self._vectors
        if not ids:
            return []
        q = np.asarray(self.dense.embed_query(query), dtype=np.float32)
        if q.shape[0] != mat.shape[1]:
            return []
        sims = mat @ (q / max(float(np.linalg.norm(q)), 1e-9))
        top = np.argsort(-sims)[: self.embed_top]
        return [(ids[i], float(sims[i])) for i in top if sims[i] >= self.embed_min]

    def rank(
        self, query: str, hits: list[RetrievedChunk], linked: dict[int, float] | None = None
    ) -> list[tuple[str, float]]:
        """(chunk id, score) for the graph neighbourhood, best first."""
        g = self.data
        seeds = dict(self.link(query) if linked is None else linked)
        for h in hits[: self.seed_hits]:
            for eid in g.chunk_entities.get(h.chunk.id, ()):
                if not self._hub(eid):
                    seeds.setdefault(eid, self.hit_weight)
        weights = dict(seeds)
        for eid, w in seeds.items():
            for n in g.neighbours.get(eid, ()):
                if n not in seeds and not self._hub(n):
                    weights[n] = max(weights.get(n, 0.0), w * self.hop_weight)
        scores: dict[str, float] = defaultdict(float)
        for eid, w in weights.items():
            idf = self._idf(eid)
            for chunk_id in g.mentions.get(eid, ()):
                scores[chunk_id] += w * idf
        return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[: self.limit]

    def expand(self, query: str, hits: list[RetrievedChunk], k: int) -> list[RetrievedChunk]:
        started = time.perf_counter()
        linked = self.link(query)
        ranked = self.rank(query, hits, linked)
        known = {h.chunk.id: h.chunk for h in hits}
        if self.slots > 0:
            g = self.data
            wanted = set(linked)
            if self.gap_only:
                # Only entities the query names outright (weight 1), not its nearest names.
                named = {e for e, w in linked.items() if w >= 1.0}
                wanted = named.difference(*(g.chunk_entities.get(h.chunk.id, ()) for h in hits))
            ranked = [
                (cid, score)
                for cid, score in ranked
                if cid not in known and g.chunk_entities.get(cid, set()) & wanted
            ]
        fetched = {c.id: c for c in self.store.get_chunks([c for c, _ in ranked if c not in known])}
        hit_docs = {(h.chunk.source, h.chunk.path) for h in hits}
        found = []
        for chunk_id, score in ranked:
            chunk = known.get(chunk_id) or fetched.get(chunk_id)
            if chunk is None:
                continue  # extracted from a chunk that has since been re-ingested away
            if self.slots > 0:
                if self.other_docs and (chunk.source, chunk.path) in hit_docs:
                    continue
                if len(found) == self.slots:
                    break
            found.append(RetrievedChunk(chunk=chunk, score=round(score, 4), rank=0))
        if self.slots > 0 and found:
            found = hits[: max(0, k - 1 - self.slots)] + found
        out = [h.model_copy(update={"rank": i}) for i, h in enumerate(found, start=1)]
        log_event(
            log,
            "graph.expand",
            query=query,
            linked=len(linked),
            returned=len(out),
            new=sum(1 for h in out if h.chunk.id not in known),
            ms=round((time.perf_counter() - started) * 1000),
        )
        return out


def build_expander(
    name: str,
    graph_path: Path,
    store: VectorStore,
    dense: DenseEncoder,
    *,
    slots: int = 1,
    gap_only: bool = False,
):
    """The expander a setting names, or None for an empty name."""
    if not name:
        return None
    if name != "graph":
        raise ConfigError(f"unknown expander {name!r}", hint="use 'graph' or leave it empty")
    if not graph_path.exists():
        raise ConfigError(
            f"no knowledge graph at {graph_path}",
            hint="build it with `uv run python scripts/build_graph.py`",
        )
    return GraphExpander(GraphStore(graph_path), store, dense, slots=slots, gap_only=gap_only)
