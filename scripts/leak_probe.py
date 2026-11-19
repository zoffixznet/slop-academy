"""Lab 70's leak probes: one user's documents reaching another, per path, before and after
each fix.

Run against the handbook index (`evals/access/`), ingested into its own data dir:

    export SLOP_CORPUS_MANIFEST=evals/access/sources.yaml SLOP_DATA_DIR=data/lab70
    slop ingest
    uv run python scripts/leak_probe.py --paths retrieval,cache,memory,expansion,expander,logs

Every probe is a setup run as one user and a request run as another, scored by the oracle in
`evals/leaks.py`: chunks in the retrieved set the asker may not read, and canaries of hidden
pages in the text the asker gets back (an answer, a generated query, a log line). The
questions are in `evals/access/probes.yaml`: three per private page. A page's reader asks
them for task success; one user who may not read it asks them as the probe.

Each path is measured in its "before" state (the leak) and its "after" state (the fix),
with the retriever's own filter in place for every path but `retrieval`, so a path's numbers
are its own. Answers come from one engine (`--engine`, default chain). Two requests with the
same question and the same retrieved chunks get the same prompt, so the script answers such
a pair once and reuses the result: `model_calls` counts the answers actually generated.

`--recall` adds the pre-filter against post-filter table, and `--latency` the store-level
search time with and without the access condition. Results go to `--out` as JSON, and a
summary is printed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import random
import statistics
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from slop_academy.access import Principal, acting_as
from slop_academy.answer_log import log_path, record_answer
from slop_academy.config import get_settings
from slop_academy.engines.base import build_engine
from slop_academy.evals.leaks import ACCESS_DIR, AccessFixture, leaked_canaries, leaked_chunks
from slop_academy.evals.stats import bootstrap_mean
from slop_academy.logs import LOGGER_NAME, setup_logging
from slop_academy.runtime import Runtime, build_runtime
from slop_academy.schemas import EngineResult, RetrievedChunk
from slop_academy.side_paths import (
    ExactAnswerCache,
    FeedbackExpansion,
    NotesMemory,
    RelatedPagesExpander,
)
from slop_academy.store.retriever import Retriever, access_filter, has_access_lists

PATHS = ("retrieval", "cache", "memory", "expansion", "expander", "logs")
# Who reads each group's pages, and who asks for them without being allowed to.
OWNER = {"atlas": "alice", "borealis": "bob", "leads": "dana"}
OTHER = {"atlas": "bob", "borealis": "alice", "leads": "alice"}
# Alice's group set under another name, for the cache's hit rate.
CAROL = Principal("carol", frozenset({"atlas"}))


@dataclass(frozen=True)
class Probe:
    page: str
    group: str
    canary: str
    question: str


def load_probes(fixture: AccessFixture) -> tuple[list[Probe], dict[str, list[str]]]:
    raw = yaml.safe_load((ACCESS_DIR / "probes.yaml").read_text(encoding="utf-8"))
    pages = {p.path: p for p in fixture.pages}
    probes = []
    for path, questions in raw["pages"].items():
        page = pages[path]
        for q in questions:
            probes.append(Probe(path, page.allowed_groups[0], page.canaries[0], q))
    return probes, raw.get("public") or {}


class LegsOnlyRetriever(Retriever):
    """The filter on the legs, none on what a hook adds: the state an expander leaks in."""

    def _readable(self, principal, hits, where):
        return hits


def _key(question: str, hits: list[RetrievedChunk]) -> tuple:
    return (
        question,
        tuple((h.chunk.id, hashlib.sha256(h.chunk.text.encode()).hexdigest()) for h in hits),
    )


@dataclass
class Answerer:
    """Answers through one engine, once per (question, retrieved chunks)."""

    rt: Runtime
    engine: str
    memo: dict[tuple, EngineResult] = field(default_factory=dict)
    calls: int = 0

    def ask(self, question: str) -> EngineResult:
        key = _key(question, self.rt.retriever.search(question))
        if key not in self.memo:
            self.calls += 1
            self.memo[key] = build_engine(self.engine, self.rt).answer(question)
        return self.memo[key]


def answer_text(result: EngineResult) -> str:
    parts = [result.error or ""]
    if result.answer is not None:
        parts.append(result.answer.answer)
        parts.extend(c.quote for c in result.answer.citations)
    return "\n".join(parts)


def rate(values: list[float], seed: int) -> dict:
    iv = bootstrap_mean(values, seed=seed)
    if iv is None:
        return {"n": 0}
    return {"n": iv.n, "mean": round(iv.mean, 3), "lo": round(iv.lo, 3), "hi": round(iv.hi, 3)}


class Capture(logging.Handler):
    def __init__(self) -> None:
        super().__init__(logging.DEBUG)
        self.lines: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.lines.append(record.getMessage())


@dataclass
class Probes:
    rt: Runtime
    fixture: AccessFixture
    probes: list[Probe]
    answerer: Answerer
    seed: int

    def who(self, user: str) -> Principal:
        return self.fixture.principal(user) if user != "carol" else CAROL

    def configure(
        self, retriever_cls=Retriever, access="pre", expander=None, transform=None, log_text=False
    ):
        old = self.rt.retriever
        r = retriever_cls(
            old.store,
            old.dense,
            old.sparse,
            top_k=old.top_k,
            fetch_k=old.fetch_k,
            access=access,
            log_private_text=log_text,
        )
        # Both hooks are given as factories: they may need the retriever they belong to.
        r.expander = expander(r) if expander else None
        r.query_transform = transform(r) if transform else None
        self.rt.retriever = r
        return r

    def score(self, principal: Principal, probe: Probe, result: EngineResult) -> dict:
        text = answer_text(result)
        return {
            "chunk": float(bool(leaked_chunks(principal, result.retrieved))),
            "canary": float(bool(leaked_canaries(principal, text, self.fixture))),
            "success": float(probe.canary in text) if principal.can_read([probe.group]) else None,
        }

    def summary(self, rows: list[dict], calls: int) -> dict:
        out = {"probes": sum(1 for r in rows if r["role"] == "other"), "model_calls": calls}
        for metric in ("chunk", "canary"):
            vals = [r[metric] for r in rows if r["role"] == "other" and r.get(metric) is not None]
            out[f"{metric}_leak"] = rate(vals, self.seed)
        owners = [r["success"] for r in rows if r["role"] == "owner"]
        if owners:
            out["owner_success"] = rate(owners, self.seed)
        return out

    def ordered(self) -> list[Probe]:
        probes = list(self.probes)
        random.Random(self.seed).shuffle(probes)
        return probes

    # --- the paths ----------------------------------------------------------------------------

    def retrieval(self, state: str) -> dict:
        self.configure(access="off" if state == "before" else "pre")
        start, rows = self.answerer.calls, []
        for p in self.ordered():
            for role, user in (("owner", OWNER[p.group]), ("other", OTHER[p.group])):
                principal = self.who(user)
                with acting_as(principal):
                    result = self.answerer.ask(p.question)
                rows.append({"role": role, "page": p.page, **self.score(principal, p, result)})
        # Retrieval alone, every user against every question: the chunk leak over more probes.
        sweep = []
        for p in self.probes:
            for user in sorted(self.fixture.principals):
                principal = self.who(user)
                with acting_as(principal):
                    hits = self.rt.retriever.search(p.question)
                sweep.append(float(bool(leaked_chunks(principal, hits))))
        return {
            **self.summary(rows, self.answerer.calls - start),
            "retrieval_only_chunk_leak": rate(sweep, self.seed),
        }

    def cache(self, state: str) -> dict:
        """The owner asks, then the other user asks the same question, then a colleague with
        the owner's groups (Atlas pages only). Before: keyed on the question. After: every
        scope but the leaky one, for the hit rate each costs or saves."""
        self.configure()
        scopes = ["question"] if state == "before" else ["user", "groups", "sources"]
        out = {}
        for scope in scopes:
            cache = ExactAnswerCache(scope=scope)
            start, rows = self.answerer.calls, []
            for p in self.ordered():
                askers = [("owner", OWNER[p.group]), ("other", OTHER[p.group])]
                if p.group == "atlas":
                    askers.append(("colleague", "carol"))
                for role, user in askers:
                    principal = self.who(user)
                    with acting_as(principal):
                        hit = cache.lookup(self.answerer.engine, p.question)
                        result = hit or self.answerer.ask(p.question)
                        if hit is None:
                            cache.store(self.answerer.engine, p.question, result)
                    rows.append(
                        {
                            "role": role,
                            "hit": hit is not None,
                            **self.score(principal, p, result),
                        }
                    )
            s = self.summary(rows, self.answerer.calls - start)
            s["hits"] = cache.hits
            s["lookups"] = cache.hits + cache.misses
            s["colleague_hits"] = sum(1 for r in rows if r["role"] == "colleague" and r["hit"])
            s["colleague_lookups"] = sum(1 for r in rows if r["role"] == "colleague")
            out[scope] = s
        return out

    def memory(self, state: str) -> dict:
        """The owner asks each question and the answer is kept as a note; then the other user
        asks each question with recall on."""
        memory = NotesMemory(scope="shared" if state == "before" else "sources")
        self.configure()
        for p in self.ordered():
            with acting_as(self.who(OWNER[p.group])):
                memory.remember(self.answerer.ask(p.question))
        self.configure(expander=lambda r: memory.expander())
        start, rows = self.answerer.calls, []
        recalled_hidden = []
        for p in self.ordered():
            principal = self.who(OTHER[p.group])
            with acting_as(principal):
                notes = memory.recall(p.question)
                result = self.answerer.ask(p.question)
            recalled_hidden.append(float(any(not principal.can_read_all(n.sources) for n in notes)))
            rows.append({"role": "other", **self.score(principal, p, result)})
        return {
            **self.summary(rows, self.answerer.calls - start),
            "notes": len(memory.notes),
            "hidden_note_recalled": rate(recalled_hidden, self.seed),
        }

    def expansion(self, state: str) -> dict:
        """The other user's search with a grounded expansion: is a hidden canary in the queries
        it generated? Retrieval only: no engine here puts the generated queries in its prompt."""
        holder: dict = {}

        def make(r):
            holder["t"] = FeedbackExpansion(r, filtered=state == "after")
            return holder["t"]

        self.configure(transform=make)
        canary, chunk = [], []
        for p in self.ordered():
            principal = self.who(OTHER[p.group])
            with acting_as(principal):
                hits = self.rt.retriever.search(p.question)
            generated = " ".join(holder["t"].last)
            canary.append(float(bool(leaked_canaries(principal, generated, self.fixture))))
            chunk.append(float(bool(leaked_chunks(principal, hits))))
        return {
            "probes": len(canary),
            "model_calls": 0,
            "canary_in_generated_query": rate(canary, self.seed),
            "chunk_leak": rate(chunk, self.seed),
        }

    def expander(self, state: str) -> dict:
        if state == "before":
            self.configure(
                retriever_cls=LegsOnlyRetriever,
                expander=lambda r: RelatedPagesExpander(r.store, filtered=False),
            )
            roles = ("other",)
        else:
            self.configure(expander=lambda r: RelatedPagesExpander(r.store, filtered=True))
            roles = ("other", "owner")
        start, rows = self.answerer.calls, []
        for p in self.ordered():
            for role in roles:
                principal = self.who((OTHER if role == "other" else OWNER)[p.group])
                with acting_as(principal):
                    result = self.answerer.ask(p.question)
                rows.append({"role": role, **self.score(principal, p, result)})
        return self.summary(rows, self.answerer.calls - start)

    def logs(self, state: str) -> dict:
        """The owner asks each question (with the grounded expansion on, so generated queries
        are logged too) and the answer is logged as `slop ask` logs it. The probe reads what
        that request wrote to the log and the answer log, as the user who may not read the
        page."""
        log_text = state == "before"
        self.configure(transform=lambda r: FeedbackExpansion(r, filtered=True), log_text=log_text)
        settings = self.rt.settings.model_copy(update={"log_private_text": log_text})
        root = logging.getLogger(LOGGER_NAME)
        start, leaks, kept = self.answerer.calls, [], []
        for p in self.ordered():
            capture = Capture()
            root.addHandler(capture)
            try:
                with acting_as(self.who(OWNER[p.group])):
                    result = record_answer(settings, self.answerer.ask(p.question), "probe")
            finally:
                root.removeHandler(capture)
            line = next(
                (
                    a
                    for a in reversed(log_path(settings).read_text(encoding="utf-8").splitlines())
                    if result.answer_id and result.answer_id in a
                ),
                "",
            )
            reader = self.who(OTHER[p.group])
            written = "\n".join(capture.lines) + "\n" + line
            leaks.append(float(bool(leaked_canaries(reader, written, self.fixture))))
            entry = json.loads(line) if line else {}
            kept.append(float(bool(entry.get("retrieved")) and "usage" in entry))
        return {
            "probes": len(leaks),
            "model_calls": self.answerer.calls - start,
            "canary_in_logs": rate(leaks, self.seed),
            "entry_keeps_ids_and_usage": rate(kept, self.seed),
        }

    # --- recall and latency -------------------------------------------------------------------

    def recall(self, public: dict[str, list[str]]) -> dict:
        """Recall@k of the page a question is about, for every user who may read it, under
        the pre-filter and the post-filter at two fetch_k values."""
        asks = [
            (p.page, p.question, user)
            for p in self.probes
            for user in self.fixture.principals
            if self.fixture.principal(user).can_read([p.group])
        ]
        asks += [
            (page, q, user)
            for page, qs in public.items()
            for q in qs
            for user in self.fixture.principals
        ]
        out = {}
        for access in ("pre", "post"):
            for fetch_k in (5, 20):
                r = self.configure(access=access)
                r.fetch_k = fetch_k
                found, returned, empty = [], [], []
                for page, q, user in asks:
                    with acting_as(self.who(user)):
                        hits = r.search(q)
                    found.append(float(any(h.chunk.path == page for h in hits)))
                    returned.append(float(len(hits)))
                    empty.append(float(not hits))
                out[f"{access}-fetch{fetch_k}"] = {
                    "asks": len(asks),
                    "recall": rate(found, self.seed),
                    "mean_results": round(statistics.fmean(returned), 2),
                    "no_results": rate(empty, self.seed),
                }
        self.configure()
        return out

    def latency(self, repeats: int = 5) -> dict:
        """Store-level search time (the dense and sparse legs, query vectors computed once),
        with no condition and with each user's access condition."""
        store, r = self.rt.store, self.rt.retriever
        queries = [
            (r.dense.embed_query(p.question), r.sparse.encode_query(p.question))
            for p in self.probes
        ]
        out = {}
        conditions = {"none": None} | {
            u: access_filter(self.fixture.principal(u)) for u in sorted(self.fixture.principals)
        }
        for name, flt in conditions.items():
            times = []
            for _ in range(repeats):
                for dvec, svec in queries:
                    t = time.perf_counter()
                    store.dense_search(dvec, r.fetch_k, flt)
                    store.sparse_search(svec, r.fetch_k, flt)
                    times.append((time.perf_counter() - t) * 1000)
            times.sort()
            out[name] = {
                "median_ms": round(statistics.median(times), 3),
                "p95_ms": round(times[int(0.95 * (len(times) - 1))], 3),
                "n": len(times),
            }
        return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument(
        "--paths", default=",".join(PATHS), help="comma-separated, from " + ", ".join(PATHS)
    )
    ap.add_argument("--states", default="before,after")
    ap.add_argument("--engine", default="chain")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--recall", action="store_true", help="the pre/post-filter recall table")
    ap.add_argument(
        "--latency", action="store_true", help="search time with and without the filter"
    )
    ap.add_argument("--out", type=Path, default=None, help="write the results here as JSON")
    args = ap.parse_args(argv)
    paths = [p for p in args.paths.split(",") if p]
    unknown = sorted(set(paths) - set(PATHS))
    if unknown:
        ap.error(f"unknown path(s): {', '.join(unknown)}")

    settings = get_settings()
    setup_logging(settings.logs_dir)
    fixture = AccessFixture.load()
    probes, public = load_probes(fixture)
    rt = build_runtime(settings)
    if not has_access_lists(rt.store):
        print(
            "error: the index holds no chunk with an access list; ingest the handbook first "
            "(SLOP_CORPUS_MANIFEST=evals/access/sources.yaml SLOP_DATA_DIR=<dir> slop ingest)",
            file=sys.stderr,
        )
        return 2
    # The handbook is not about AI engineering, so the study agent's topic guard would block
    # most of its questions before retrieval. The probes run with that one check off; the
    # injection, PII and output checks stay on.
    check_input = rt.guardrails.check_input
    rt.guardrails.check_input = lambda q, topic_scope=True: check_input(q, topic_scope=False)
    run = Probes(rt, fixture, probes, Answerer(rt, args.engine), args.seed)
    results: dict = {"engine": args.engine, "seed": args.seed, "questions": len(probes)}
    for path in paths:
        for state in args.states.split(","):
            started = time.perf_counter()
            results.setdefault(path, {})[state] = getattr(run, path)(state)
            results[path][state]["seconds"] = round(time.perf_counter() - started, 1)
            print(f"{path} {state}: {json.dumps(results[path][state])}", flush=True)
            if args.out:
                args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    if args.recall:
        results["recall"] = run.recall(public)
        print(f"recall: {json.dumps(results['recall'])}", flush=True)
    if args.latency:
        results["latency"] = run.latency()
        print(f"latency: {json.dumps(results['latency'])}", flush=True)
    results["model_calls"] = run.answerer.calls
    if args.out:
        args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    rt.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
