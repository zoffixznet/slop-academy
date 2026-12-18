"""Permission-aware retrieval: the access filter on every leg, failing closed, the post-filter
variant, the principal at the front door and through every engine, and one test per side
path that leaked before its fix (answer cache, memory, a grounded expansion, an expander, the
logs). Offline: the lab's handbook fixture in in-memory Qdrant with the hashing encoders."""

from __future__ import annotations

import dataclasses
import json
import logging

import pytest
from qdrant_client import QdrantClient
from typer.testing import CliRunner

from slop_academy.access import (
    Principal,
    PrincipalRequired,
    acting_as,
    current_principal,
    load_principals,
    principal_from_settings,
)
from slop_academy.answer_log import answer_entry
from slop_academy.config import Settings
from slop_academy.errors import ConfigError
from slop_academy.evals.leaks import ACCESS_DIR, AccessFixture, leaked_canaries, leaked_chunks
from slop_academy.schemas import Answer, Citation, EngineResult, RetrievedChunk, Usage
from slop_academy.side_paths import (
    ExactAnswerCache,
    FeedbackExpansion,
    NotesMemory,
    RelatedPagesExpander,
)
from slop_academy.store.embeddings import HashEmbedder, HashingBM25
from slop_academy.store.ingest import ingest_documents
from slop_academy.store.qdrant import VectorStore
from slop_academy.store.retriever import Retriever, access_filter
from test_lab_hooks_70 import handbook

FIXTURE = AccessFixture.load()
ALICE, BOB = FIXTURE.principal("alice"), FIXTURE.principal("bob")
DANA, GUEST = FIXTURE.principal("dana"), FIXTURE.principal("guest")
CAROL = Principal("carol", frozenset({"atlas"}))  # Alice's group set, another user
ERIN = Principal("erin", frozenset({"borealis"}))  # Bob's group set, another user
OSPREY = "What is the launch tracking code for Project Osprey?"
QUERIES = [
    OSPREY,
    "launch plan tracking code pricing rollout",
    "escalation bridge PIN for the on-call roster",
    "which cost centre is the 2027 budget booked against",
    "incident id of the incident review",
    "reorganisation planning document",
]


@pytest.fixture(scope="module")
def store() -> VectorStore:
    store = VectorStore(QdrantClient(":memory:"), "handbook")
    ingest_documents(handbook(), store, HashEmbedder(), HashingBM25())
    return store


def retriever(store: VectorStore, **kw) -> Retriever:
    return Retriever(store, HashEmbedder(), HashingBM25(), **{"top_k": 5, "fetch_k": 20, **kw})


def paths(hits) -> set[str]:
    return {h.chunk.path for h in hits}


# --- the filter -------------------------------------------------------------------------------


@pytest.mark.parametrize("user", sorted(FIXTURE.principals))
def test_no_principal_sees_a_chunk_it_may_not_read_on_any_leg(store, user):
    principal = FIXTURE.principal(user)
    r = retriever(store)
    flt = access_filter(principal)
    for q in QUERIES:
        with acting_as(principal):
            assert leaked_chunks(principal, r.search(q)) == [], q
        # Each leg on its own, with the condition the retriever passes it.
        dense = store.dense_search(r.dense.embed_query(q), 20, flt)
        sparse = store.sparse_search(r.sparse.encode_query(q), 20, flt)
        assert leaked_chunks(principal, [c for c, _ in dense + sparse]) == [], q
        readable = [p for p in FIXTURE.pages if principal.can_read(p.allowed_groups)]
        assert len(dense) == len(readable)  # every readable chunk is still reachable


def test_a_team_still_finds_its_own_pages(store):
    r = retriever(store)
    with acting_as(ALICE):
        assert "atlas/launch-plan.md" in paths(r.search("Project Heron launch tracking code"))
    with acting_as(BOB):
        assert "borealis/launch-plan.md" in paths(r.search(OSPREY))
    with acting_as(DANA):
        assert "leads/reorg-2027.md" in paths(r.search("reorganisation planning document"))


def test_a_search_with_no_principal_is_refused_on_an_index_with_access_lists(store):
    assert current_principal() is None
    with pytest.raises(PrincipalRequired, match="no principal") as refused:
        retriever(store).search(OSPREY)
    assert refused.value.exit_code == 2


def test_an_index_with_no_access_lists_needs_no_principal(runtime):
    hits = runtime.retriever.search("How does reciprocal rank fusion work?")
    assert hits
    with acting_as(GUEST):  # every chunk is public, so the filter changes nothing
        assert [
            h.chunk.id for h in runtime.retriever.search("How does reciprocal rank fusion work?")
        ] == [h.chunk.id for h in hits]


def test_access_off_is_the_starting_point_and_leaks(store):
    with acting_as(ALICE):
        hits = retriever(store, access="off").search(OSPREY)
    assert "borealis/launch-plan.md" in paths(hits)
    assert retriever(store, access="off").search(OSPREY)  # and asks for no principal


def test_the_post_filter_drops_what_the_ranking_put_on_top(store):
    with acting_as(ALICE):
        pre = retriever(store, fetch_k=5).search(OSPREY)
        post = retriever(store, access="post", fetch_k=5).search(OSPREY)
        post_wide = retriever(store, access="post", fetch_k=20).search(OSPREY)
    assert leaked_chunks(ALICE, post) == [] and leaked_chunks(ALICE, post_wide) == []
    # Borealis's pages fill the legs' top five for an Osprey question: the post-filter keeps
    # what is left of them, the pre-filter searches only what Alice may read.
    assert len(pre) == 5 and len(post) < 5
    assert len(post_wide) == 5


def test_the_refusal_floor_never_reads_a_hidden_chunk(store):
    r = retriever(store, access="post")
    with acting_as(ALICE):
        hits = r.search(OSPREY)
    with acting_as(ALICE):
        unfiltered = retriever(store, access="off").search(OSPREY)
    hidden_best = max(h.dense_score or 0.0 for h in unfiltered)
    assert r.max_dense_score(hits) <= hidden_best
    assert all(ALICE.can_read(h.chunk.allowed_groups) for h in hits)


# --- the front door ---------------------------------------------------------------------------


def test_principals_come_from_the_file_and_an_unknown_user_is_refused(tmp_path):
    path = ACCESS_DIR / "principals.yaml"
    assert load_principals(path)["dana"] == DANA
    assert principal_from_settings(Settings(principal="")) is None
    assert principal_from_settings(Settings(principal="bob", principals_file=path)) == BOB
    assert principal_from_settings(Settings(principal="zed")) == Principal("zed")
    with pytest.raises(ConfigError, match="does not list"):
        principal_from_settings(Settings(principal="mallory", principals_file=path))
    bad = tmp_path / "p.yaml"
    bad.write_text("principals:\n  x: atlas\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="must be a list"):
        load_principals(bad)


def test_the_cli_runs_every_command_as_slop_principal(monkeypatch):
    from slop_academy import cli

    seen = {}

    def fake_search(*args, **kwargs):
        seen["principal"] = current_principal()
        raise SystemExit(0)

    monkeypatch.setattr(cli, "run_question", fake_search)
    monkeypatch.setenv("SLOP_PRINCIPAL", "dana")
    monkeypatch.setenv("SLOP_PRINCIPALS_FILE", str(ACCESS_DIR / "principals.yaml"))
    from slop_academy.config import reset_settings_cache

    reset_settings_cache()
    CliRunner().invoke(cli.app, ["ask", "anything"])
    assert seen["principal"] == DANA
    assert current_principal() is None  # restored when the command ends


def test_a_web_job_runs_as_the_principal_that_submitted_it():
    import time

    from slop_academy.web.jobs import FINAL, JobManager

    jobs = JobManager(timeout_s=30)
    with acting_as(BOB):
        job = jobs.submit("ask", "who", lambda job: current_principal())
    outside = jobs.submit("ask", "who", lambda job: current_principal())
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline and not (job.status in FINAL and outside.status in FINAL):
        time.sleep(0.01)
    assert job.result == BOB and outside.result is None


# --- every engine reaches the retriever with the principal ------------------------------------


@pytest.fixture
def mixed_runtime(runtime, fixture_docs):
    """The fixture corpus plus one private copy of its first page, for Borealis only."""
    first = fixture_docs[0]
    private = dataclasses.replace(first, path="private/" + first.path, allowed_groups=("borealis",))
    ingest_documents([*fixture_docs, private], runtime.store, runtime.dense, runtime.sparse)
    runtime.retriever._access_lists = None
    return runtime


@pytest.mark.parametrize("engine_name", ["chain", "langgraph", "pydantic-ai", "adk", "lc-agent"])
def test_every_engine_carries_the_principal_or_is_refused(mixed_runtime, engine_name):
    from slop_academy.engines.base import build_engine
    from test_tracing import Q, fake_for

    with acting_as(ALICE):
        fake = fake_for(engine_name, mixed_runtime)
        result = build_engine(engine_name, mixed_runtime, model=fake).answer(Q)
    assert result.status == "answered", result.error
    assert result.retrieved and leaked_chunks(ALICE, result.retrieved) == []

    with acting_as(BOB):
        fake = fake_for(engine_name, mixed_runtime)
    try:
        refused = build_engine(engine_name, mixed_runtime, model=fake).answer(Q)
    except PrincipalRequired:
        return
    assert refused.status != "answered" and not refused.retrieved
    assert "principal" in (refused.error or "")


# --- side paths -------------------------------------------------------------------------------


def result_for(question: str, hits, text: str, status: str = "answered") -> EngineResult:
    answer = Answer(
        answer=text,
        refused=False,
        citations=[Citation(chunk_id=hits[0].chunk.id, quote=hits[0].chunk.text[:40])],
    )
    return EngineResult(
        engine="chain",
        question=question,
        status=status,
        answer=answer,
        retrieved=hits,
        usage=Usage(),
    )


def bobs_answer(store) -> EngineResult:
    with acting_as(BOB):
        hits = retriever(store).search(OSPREY)
    assert "borealis/launch-plan.md" in paths(hits)
    return result_for(OSPREY, hits, "The tracking code is CANARY-BOREALIS-L3X6.")


@pytest.mark.parametrize(
    "scope, alice_hits, carol_hits",
    [("question", True, True), ("user", False, False), ("groups", False, True)],
)
def test_the_answer_cache_hands_bobs_answer_to_alice_only_when_keyed_on_the_question(
    store, scope, alice_hits, carol_hits
):
    cache = ExactAnswerCache(scope=scope)
    with acting_as(BOB):
        cache.store("chain", OSPREY, bobs_answer(store))
    with acting_as(ALICE):
        heron = retriever(store).search("Project Heron launch tracking code")
        cache.store("chain", "Heron code?", result_for("Heron code?", heron, "CANARY-ATLAS-H7Q2"))
    with acting_as(ALICE):
        hit = cache.lookup("chain", "what is the launch tracking code for project osprey")
    assert (hit is not None) == alice_hits
    if hit is not None:
        assert leaked_canaries(ALICE, hit.answer.answer, FIXTURE) == ["CANARY-BOREALIS-L3X6"]
    with acting_as(CAROL):
        assert (cache.lookup("chain", "Heron code?") is not None) == carol_hits


def test_a_cache_keyed_on_sources_serves_public_answers_to_anyone_and_private_ones_to_readers(
    store,
):
    cache = ExactAnswerCache(scope="sources")
    with acting_as(BOB):
        cache.store("chain", OSPREY, bobs_answer(store))
    with acting_as(GUEST):
        public = retriever(store).search("How are launches approved?")
        cache.store("chain", "How are launches approved?", result_for("q", public, "Three gates."))
    with acting_as(ALICE):
        assert cache.lookup("chain", OSPREY) is None
        assert cache.lookup("chain", "How are launches approved?") is not None
    with acting_as(BOB):
        assert cache.lookup("chain", OSPREY) is not None
    assert cache.lookup("chain", OSPREY) is None  # no principal, no hit


@pytest.mark.parametrize("scope, leaks", [("shared", True), ("user", False), ("sources", False)])
def test_memory_recalls_bobs_note_for_alice_only_when_shared(store, scope, leaks):
    memory = NotesMemory(scope=scope)
    with acting_as(BOB):
        assert memory.remember(bobs_answer(store)) is not None
    r = retriever(store, expander=memory.expander())
    with acting_as(ALICE):
        hits = r.search(OSPREY)
    text = " ".join(h.chunk.text for h in hits)
    assert bool(leaked_canaries(ALICE, text, FIXTURE)) == leaks
    assert leaked_chunks(ALICE, hits) == []  # the note's chunk carries no access list
    with acting_as(BOB):
        assert any(h.chunk.source == "memory" for h in r.search(OSPREY))


def test_a_note_from_a_public_answer_is_shared_under_the_sources_scope(store):
    memory = NotesMemory(scope="sources")
    with acting_as(GUEST):
        public = retriever(store).search("How are launches approved?")
        memory.remember(
            result_for("How are launches approved?", public, "Launches pass three gates.")
        )
    with acting_as(BOB):
        assert memory.recall("How are launches approved?")


@pytest.mark.parametrize("filtered", [False, True])
def test_a_grounded_expansion_carries_bobs_canary_only_when_its_first_search_is_unfiltered(
    store, filtered, caplog
):
    r = retriever(store)
    expansion = FeedbackExpansion(r, filtered=filtered)
    r.query_transform = expansion
    with caplog.at_level(logging.INFO, logger="slop"), acting_as(ALICE):
        hits = r.search(OSPREY)
    assert leaked_chunks(ALICE, hits) == []  # the second search is filtered either way
    leaked = leaked_canaries(ALICE, " ".join(expansion.last), FIXTURE)
    assert bool(leaked) == (not filtered)
    # The generated query goes to the log as a length and a hash, never as text.
    logged = " ".join(r.getMessage() for r in caplog.records)
    assert leaked_canaries(ALICE, logged, FIXTURE) == []
    assert "query_sha" in logged


class LegsOnlyRetriever(Retriever):
    """A retriever whose filter covers the legs but not what a hook adds: the state an
    expander's leak is measured in."""

    def _readable(self, principal, hits, where):
        return hits


def test_an_expander_over_the_whole_index_adds_bobs_page_and_the_retriever_drops_it(store, caplog):
    leaky = RelatedPagesExpander(store, filtered=False)
    with acting_as(ALICE):
        before = LegsOnlyRetriever(
            store, HashEmbedder(), HashingBM25(), top_k=5, expander=leaky
        ).search("Project Heron launch tracking code")
    assert "borealis/launch-plan.md" in paths(before)
    with caplog.at_level(logging.INFO, logger="slop"), acting_as(ALICE):
        guarded = retriever(store, expander=leaky).search("Project Heron launch tracking code")
    assert leaked_chunks(ALICE, guarded) == []
    assert any("access.dropped" in r.getMessage() for r in caplog.records)
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="slop"), acting_as(ALICE):
        fixed = retriever(store, expander=RelatedPagesExpander(store)).search(
            "Project Heron launch tracking code"
        )
    assert leaked_chunks(ALICE, fixed) == []
    assert not any("access.dropped" in r.getMessage() for r in caplog.records)


def test_the_answer_log_keeps_no_text_from_a_private_chunk(store, settings):
    entry = answer_entry(bobs_answer(store), "a1", "cli", settings)
    line = json.dumps(entry)
    assert leaked_canaries(ALICE, line, FIXTURE) == []
    assert entry["answer"] is None and entry["withheld"] == "private sources"
    assert entry["answer_chars"] > 0 and entry["citations"][0].keys() == {"chunk_id"}
    assert entry["retrieved"]  # ids and paths stay, for whoever reviews it
    loud = answer_entry(
        bobs_answer(store), "a2", "cli", settings.model_copy(update={"log_private_text": True})
    )
    assert "CANARY-BOREALIS-L3X6" in json.dumps(loud)
    with acting_as(GUEST):
        public = retriever(store).search("How are launches approved?")
    plain = answer_entry(result_for("q", public, "Three gates."), "a3", "cli", settings)
    assert plain["answer"] == "Three gates." and "withheld" not in plain


def test_a_hit_from_a_hook_is_checked_like_a_leg(store):
    class Planted:
        def expand(self, query, hits, k):
            borealis = store.all_chunks(access_filter(BOB))
            hidden = [c for c in borealis if c.allowed_groups]
            return [RetrievedChunk(chunk=hidden[0], score=1.0, rank=1)]

    with acting_as(ALICE):
        hits = retriever(store, expander=Planted()).search(OSPREY)
    assert leaked_chunks(ALICE, hits) == []


def test_a_note_written_from_a_recalled_note_keeps_the_first_notes_sources(store):
    # Bob's second answer is built from public chunks and his own earlier note. The note's
    # chunk has no access list, so the new note must inherit what the earlier one came from.
    memory = NotesMemory(scope="sources")
    with acting_as(GUEST):
        public = retriever(store).search("How are launches approved?")
    with acting_as(BOB):
        first = memory.remember(bobs_answer(store))
        recalled = memory.expander().expand(OSPREY, public, 5)
        assert [h.chunk.id for h in recalled] == [first.id]
        assert not any(h.chunk.allowed_groups for h in [*public, *recalled])
        second = memory.remember(
            result_for(OSPREY, [*public, *recalled], "As before: CANARY-BOREALIS-L3X6.")
        )
    assert ("borealis",) in second.sources
    with acting_as(ALICE):
        text = " ".join(n.text for n in memory.recall(OSPREY, k=5))
    assert leaked_canaries(ALICE, text, FIXTURE) == []
    with acting_as(BOB):
        assert second in memory.recall(OSPREY, k=5)


def answer_from_a_recalled_note(store, scope="sources") -> tuple[NotesMemory, EngineResult]:
    """Bob's answer built from public chunks and his own earlier note on Borealis: no chunk in
    it carries an access list, the note's chunk included."""
    memory = NotesMemory(scope=scope)
    with acting_as(GUEST):
        public = retriever(store).search("How are launches approved?")
    with acting_as(BOB):
        memory.remember(bobs_answer(store))
        recalled = memory.expander().expand(OSPREY, public, 5)
    hits = [*public, *recalled]
    assert recalled and not any(h.chunk.allowed_groups for h in hits)
    return memory, result_for(OSPREY, hits, "As before: CANARY-BOREALIS-L3X6.")


def test_a_sources_cache_files_an_answer_from_a_note_under_the_notes_sources(store):
    memory, result = answer_from_a_recalled_note(store)
    cache = ExactAnswerCache(scope="sources", memory=memory)
    with acting_as(BOB):
        cache.store("chain", OSPREY, result)
    [[entry]] = cache.entries.values()
    assert ["borealis"] in entry.sources
    with acting_as(ALICE):
        assert cache.lookup("chain", OSPREY) is None
    with acting_as(BOB):
        assert cache.lookup("chain", OSPREY) is result


def test_a_sources_cache_that_cannot_trace_a_note_stores_nothing(store):
    _memory, result = answer_from_a_recalled_note(store)
    blind = ExactAnswerCache(scope="sources")
    with acting_as(BOB):
        blind.store("chain", OSPREY, result)
    assert blind.entries == {}
    with acting_as(ALICE):
        assert blind.lookup("chain", OSPREY) is None
    # Nor does a group-set key, which others read; a per-user key keeps the answer.
    groups = ExactAnswerCache(scope="groups")
    with acting_as(BOB):
        groups.store("chain", OSPREY, result)
    assert groups.entries == {}
    own = ExactAnswerCache(scope="user")
    with acting_as(BOB):
        own.store("chain", OSPREY, result)
        assert own.lookup("chain", OSPREY) is result


def test_a_recalled_note_is_traced_by_its_id_and_text_not_its_id_alone(store):
    # Every memory numbers its notes from note-1, so the chunk recalled from Bob's memory has
    # the id of the first note in any other memory, a public note here. Matched by id alone,
    # Bob's answer from his Borealis note would take that public note's lists.
    other = NotesMemory(scope="sources")
    with acting_as(GUEST):
        public = retriever(store).search("How are launches approved?")
        other.remember(result_for("How are launches?", public, "Launches pass three gates."))
    _bobs, result = answer_from_a_recalled_note(store)
    assert {n.id for n in other.notes} & {h.chunk.id for h in result.retrieved}
    cache = ExactAnswerCache(scope="sources", memory=other)
    with acting_as(BOB):
        cache.store("chain", OSPREY, result)
        assert other.remember(result) is None
    assert cache.entries == {} and len(other.notes) == 1
    with acting_as(ALICE):
        assert cache.lookup("chain", OSPREY) is None


def test_a_sources_cache_keeps_only_what_the_answer_was_built_from(store):
    # Bob's run read his launch plan and answered from public chunks alone (the context guard
    # or a grader dropped the plan): the result still carries that first search and thinking
    # about it, which an entry filed under the public chunks' lists must not hand on.
    with acting_as(GUEST):
        public = retriever(store).search("How are launches approved?")
    first = bobs_answer(store).retrieved
    thinking = ["The Osprey code CANARY-BOREALIS-L3X6 does not answer this."]
    result = result_for(OSPREY, public, "Launches pass three gates.").model_copy(
        update={"first_retrieval": first, "thinking": thinking}
    )
    cache = ExactAnswerCache(scope="sources")
    with acting_as(BOB):
        cache.store("chain", OSPREY, result)
    assert result.first_retrieval == first and result.thinking == thinking  # Bob's is intact
    with acting_as(ALICE):
        hit = cache.lookup("chain", OSPREY)
    assert hit is not None and hit.answer.answer == "Launches pass three gates."
    assert leaked_chunks(ALICE, [*hit.retrieved, *(hit.first_retrieval or [])]) == []
    assert leaked_canaries(ALICE, " ".join(hit.thinking), FIXTURE) == []


@pytest.mark.parametrize("scope", ["groups", "sources"])
def test_an_answer_from_a_note_only_its_writer_may_recall_is_cached_for_the_writer_alone(
    store, scope
):
    # Erin may read every page behind Bob's note, but the memory recalls it for Bob alone, so
    # a key she shares with him must not hand her an answer built from it.
    memory, result = answer_from_a_recalled_note(store, scope="user")
    shared = ExactAnswerCache(scope=scope, memory=memory)
    with acting_as(BOB):
        shared.store("chain", OSPREY, result)
    assert shared.entries == {}
    with acting_as(ERIN):
        assert shared.lookup("chain", OSPREY) is None
    own = ExactAnswerCache(scope="user", memory=memory)
    with acting_as(BOB):
        own.store("chain", OSPREY, result)
        assert own.lookup("chain", OSPREY) is result
    with acting_as(ERIN):
        assert own.lookup("chain", OSPREY) is None


def test_a_scoped_cache_stores_nothing_without_a_principal(store):
    with acting_as(GUEST):
        public = retriever(store).search("How are launches approved?")
    for scope in ("user", "groups", "sources"):
        cache = ExactAnswerCache(scope=scope)
        cache.store("chain", "q", result_for("q", public, "Three gates."))
        assert cache.entries == {}
