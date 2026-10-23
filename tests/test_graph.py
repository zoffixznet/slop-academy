"""The knowledge graph store, the extraction loop, and the graph-neighbourhood expander,
over a hand-built graph on the fixture corpus."""

from __future__ import annotations

import pytest

from fakes import FakeStructuredChat, ai
from slop_academy.config import Settings
from slop_academy.errors import ConfigError
from slop_academy.evals.experiments import SETTING_KEYS
from slop_academy.runtime import build_runtime
from slop_academy.schemas import RetrievedChunk
from slop_academy.store.graph import (
    GraphExpander,
    GraphStore,
    normalize,
    query_identifiers,
)
from slop_academy.store.graph_extract import (
    Extraction,
    clean,
    extract_chunks,
    identifier_entities,
)


def by_heading(rt, heading):
    return next(c for c in rt.store.all_chunks() if c.heading == heading)


@pytest.fixture
def chunks(runtime):
    return {
        "hitl": by_heading(runtime, "LangGraph graph API > Human in the loop"),
        "persist": by_heading(runtime, "LangGraph graph API > Persistence and checkpointers"),
        "state": by_heading(runtime, "LangGraph graph API > State and reducers"),
        "edges": by_heading(runtime, "LangGraph graph API > Edges and conditional edges"),
        "callbacks": by_heading(runtime, "Google ADK agents > Callbacks"),
    }


@pytest.fixture
def graph(tmp_path, chunks):
    """interrupt (HITL chunk) -configures- checkpointer (persistence chunk); LangGraph is
    mentioned by four chunks and is a hub."""
    g = GraphStore(tmp_path / "graph.sqlite")
    fw = ("LangGraph", "framework")
    g.save(
        chunks["hitl"],
        [("interrupt()", "function"), ("checkpointer", "parameter"), fw],
        [("checkpointer", "configures", "interrupt")],
        model="m",
        seconds=1.0,
    )
    g.save(
        chunks["persist"],
        [("checkpointer", "parameter"), ("thread_id", "parameter"), fw],
        [],
        model="m",
        seconds=1.0,
    )
    g.save(chunks["state"], [("reducer", "concept"), fw], [], model="m", seconds=1.0)
    g.save(chunks["edges"], [("add_conditional_edges", "function"), fw], [], model="m", seconds=1.0)
    g.save(
        chunks["callbacks"],
        [("before_model_callback", "function"), ("Google ADK", "framework")],
        [],
        model="m",
        seconds=1.0,
    )
    yield g
    g.close()


def test_normalize_merges_the_spellings_of_one_name():
    for raw in [
        "interrupt",
        "interrupt()",
        "`interrupt(value)`",
        "langgraph.types.interrupt",
        "the interrupt function",
        "Interrupt",
    ]:
        assert normalize(raw) == "interrupt", raw
    assert normalize("thread_id") == normalize("thread id") == normalize("thread-id") == "thread id"
    assert normalize("graph.py") == "graph.py"  # a file name keeps its extension
    assert normalize("Agent.run_sync()") == "run sync"
    assert normalize("  ") == ""


def test_query_identifiers_finds_code_shaped_names():
    q = "Does `Command(resume=...)` use thread_id, StateGraph or langgraph.types.interrupt()?"
    assert query_identifiers(q) == [
        "Command(resume=...)",
        "thread_id",
        "StateGraph",
        "langgraph.types.interrupt",
    ]


def test_store_keeps_one_entity_per_name_and_replaces_a_chunk_on_save(graph, chunks):
    data = graph.load()
    eid = data.keys["interrupt"]
    assert data.keys["interrupt()"] == eid  # the surface form is an alias
    assert data.mentions[data.keys["checkpointer"]] == {chunks["hitl"].id, chunks["persist"].id}
    assert data.neighbours[eid] == {data.keys["checkpointer"]}
    assert graph.extracted()[chunks["hitl"].id] == chunks["hitl"].doc_hash

    # Re-extracting a chunk replaces its mentions and edges instead of adding to them.
    graph.save(chunks["hitl"], [("interrupt", "function")], [], model="m", seconds=1.0)
    data = graph.load()
    assert data.mentions[data.keys["checkpointer"]] == {chunks["persist"].id}
    assert eid not in data.neighbours
    stats = graph.stats()
    assert stats["chunks"] == 5 and stats["edges"] == 0 and stats["failed"] == 0


def test_prune_forgets_chunks_that_left_the_index(graph, chunks):
    assert graph.prune({c.id for c in chunks.values() if c is not chunks["persist"]}) == 1
    assert chunks["persist"].id not in graph.extracted()
    assert graph.load().chunks == 4


def test_top_entities_shows_the_hubs_first(graph):
    top = graph.top_entities(2)
    assert top[0][:3] == ("LangGraph", "framework", 4)


def test_clean_drops_duplicates_and_relations_to_unknown_entities():
    raw = Extraction.model_validate(
        {
            "entities": [
                {"name": "interrupt()", "type": "function"},
                {"name": "`interrupt`", "type": "function"},
                {"name": "Command", "type": "class"},
            ],
            "relations": [
                {"subject": "Command", "relation": "configures", "object": "interrupt"},
                {"subject": "Command", "relation": "returns", "object": "StateGraph"},
                {"subject": "interrupt", "relation": "part_of", "object": "interrupt()"},
            ],
        }
    )
    entities, relations = clean(raw)
    assert entities == [("interrupt()", "function"), ("Command", "class")]
    assert relations == [("Command", "configures", "interrupt")]


def test_extract_chunks_saves_each_chunk_and_records_failures(tmp_path, chunks):
    good = {
        "entities": [
            {"name": "interrupt", "type": "function"},
            {"name": "Command", "type": "class"},
        ],
        "relations": [{"subject": "Command", "relation": "configures", "object": "interrupt"}],
    }
    model = FakeStructuredChat(responses=[ai(good), ai("not json"), ai('{"entities": 3}')])
    g = GraphStore(tmp_path / "g.sqlite")
    seen = []
    n = extract_chunks(
        model,
        g,
        [chunks["hitl"], chunks["persist"]],
        model="m",
        progress=lambda i, c, s: seen.append((i, c.id)),
    )
    assert n == 2 and seen == [(1, chunks["hitl"].id), (2, chunks["persist"].id)]
    assert set(g.extracted()) == {chunks["hitl"].id}  # the failed chunk is retried next run
    stats = g.stats()
    assert stats["failed"] == 1 and stats["edges"] == 1 and stats["entities"] == 2


def test_rank_follows_named_entities_and_their_neighbours(runtime, graph, chunks):
    exp = GraphExpander(graph, runtime.store)
    ranked = exp.rank("How do I resume after `interrupt()`?", [])
    assert [cid for cid, _ in ranked] == [chunks["hitl"].id, chunks["persist"].id]
    assert ranked[0][1] > ranked[1][1] > 0


def test_hub_entities_link_nothing(runtime, graph):
    exp = GraphExpander(graph, runtime.store)
    assert exp.link("What is LangGraph?") == {}
    assert set(exp.link("How do reducers merge?")) == {graph.load().keys["reducer"]}
    assert exp.expand("What is LangGraph?", [], 5) == []


def test_one_and_two_letter_keys_link_nothing(runtime, graph, chunks):
    graph.save(
        chunks["edges"],
        [("re.S", "setting"), ("add_conditional_edges", "function")],
        [],
        model="m",
        seconds=1.0,
    )
    exp = GraphExpander(graph, runtime.store)
    assert graph.load().keys["s"]
    assert exp.link("What's the flag for a dotall match?") == {}


def test_rank_seeds_from_the_top_hits(runtime, graph, chunks):
    hits = runtime.retriever.search("interrupt pauses the graph", k=5)
    hitl = next(h for h in hits if h.chunk.id == chunks["hitl"].id)
    exp = GraphExpander(graph, runtime.store, seed_hits=1)
    assert [c for c, _ in exp.rank("an unrelated question", [hitl])] == [
        chunks["hitl"].id,
        chunks["persist"].id,
    ]


def test_entity_name_embeddings_link_paraphrases(runtime, graph):
    data = graph.load()
    eid = data.keys["before model callback"]
    vec = runtime.dense.embed_documents(["before model callback"])[0]
    graph.set_vectors(runtime.dense.name, {eid: vec})
    exp = GraphExpander(graph, runtime.store, runtime.dense, embed_min=0.3)
    q = "which callback runs before the model call"
    assert exp.link(q) == {eid: pytest.approx(exp._nearest(q)[0][1])}
    # without vectors for the dense encoder's name, linking falls back to names only
    assert GraphExpander(graph, runtime.store, None).link(q) == {}


def as_hits(chunk_list):
    return [
        RetrievedChunk(chunk=c, score=1.0 / (60 + i), rank=i, dense_score=0.8)
        for i, c in enumerate(chunk_list, start=1)
    ]


def other_hits(runtime, n=5):
    """Hits from documents the hand-built graph does not cover."""
    away = [c for c in runtime.store.all_chunks() if c.path not in {"graphs.md", "workflows.md"}]
    return as_hits(sorted(away, key=lambda c: c.id)[:n])


def test_expand_claims_one_slot_for_a_chunk_the_query_names(runtime, graph, chunks):
    hits = other_hits(runtime)
    q = "Compare `before_model_callback` with a `reducer`"
    out = GraphExpander(graph, runtime.store).expand(q, hits, 5)
    # the first k - 2 hits are repeated to hold their places, then the one new chunk
    assert [h.chunk.id for h in out] == [h.chunk.id for h in hits[:3]] + [chunks["callbacks"].id]
    assert [h.rank for h in out] == [1, 2, 3, 4]
    assert out[-1].dense_score is None
    two = GraphExpander(graph, runtime.store, slots=2).expand(q, hits, 5)
    assert [h.chunk.id for h in two] == [h.chunk.id for h in hits[:2]] + [
        chunks["callbacks"].id,
        chunks["state"].id,
    ]


def test_expand_adds_nothing_the_query_does_not_name(runtime, graph, chunks):
    hits = as_hits([chunks["hitl"]])
    exp = GraphExpander(graph, runtime.store)
    # the hit's entities lead to the persistence chunk, but the query names none of them
    assert [c for c, _ in exp.rank("an unrelated question", hits)][1] == chunks["persist"].id
    assert exp.expand("an unrelated question", hits, 5) == []


def test_expand_skips_documents_the_hits_already_cover(runtime, graph, chunks):
    hits = as_hits([chunks["hitl"]])
    q = "Where does the `checkpointer` go?"
    assert GraphExpander(graph, runtime.store).expand(q, hits, 5) == []
    out = GraphExpander(graph, runtime.store, other_docs=False).expand(q, hits, 5)
    assert [h.chunk.id for h in out] == [chunks["hitl"].id, chunks["persist"].id]


def test_gap_only_adds_a_chunk_only_for_a_named_entity_no_hit_mentions(runtime, graph, chunks):
    hits = as_hits([chunks["hitl"]])
    covered = "How does `interrupt()` use its `checkpointer`?"
    plain = GraphExpander(graph, runtime.store, other_docs=False)
    assert [h.chunk.id for h in plain.expand(covered, hits, 5)][-1] == chunks["persist"].id
    gap = GraphExpander(graph, runtime.store, other_docs=False, gap_only=True)
    assert gap.expand(covered, hits, 5) == []  # the hit already mentions both
    out = gap.expand("`interrupt()` versus `before_model_callback`", hits, 5)
    assert [h.chunk.id for h in out] == [chunks["hitl"].id, chunks["callbacks"].id]


def test_zero_slots_returns_the_whole_neighbourhood(runtime, graph, chunks):
    out = GraphExpander(graph, runtime.store, slots=0).expand("`interrupt()`", [], 5)
    assert [h.chunk.id for h in out] == [chunks["hitl"].id, chunks["persist"].id]
    assert all(h.dense_score is None for h in out)


def test_stale_mentions_are_skipped(runtime, graph, chunks):
    from slop_academy.schemas import Chunk

    ghost = Chunk(id="gone", source="langgraph", path="x.md", text="interrupt", doc_hash="h")
    graph.save(ghost, [("interrupt", "function")], [], model="m", seconds=0.1)
    out = GraphExpander(graph, runtime.store).expand("`interrupt`", [], 5)
    assert [h.chunk.id for h in out] == [chunks["hitl"].id]


def test_graph_hits_are_fused_into_retrieval(runtime, graph, chunks):
    # An entity whose name is not in the chunk's text, as a model extraction can produce.
    graph.save(
        chunks["callbacks"],
        [("before_model_callback", "function"), ("canned reply", "concept")],
        [],
        model="m",
        seconds=1.0,
    )
    r = runtime.retriever
    q = "How do I serve a canned reply?"
    plain = [h.chunk.id for h in r.search(q, k=5)]
    assert chunks["callbacks"].id not in plain
    r.expander = GraphExpander(graph, runtime.store)
    try:
        fused = r.search(q, k=5)
    finally:
        r.expander = None
    ids = [h.chunk.id for h in fused]
    # hits 1 to 3 hold their places; the new chunk ties with hit 4 and hit 5 drops out
    assert ids[:3] == plain[:3] and set(ids[3:]) == {plain[3], chunks["callbacks"].id}
    assert [h.rank for h in fused] == [1, 2, 3, 4, 5]
    added = next(h for h in fused if h.chunk.id == chunks["callbacks"].id)
    assert added.dense_score is None  # no lift for the refusal floor


def test_the_setting_wires_the_expander(tmp_path, graph):
    from qdrant_client import QdrantClient

    from slop_academy.store.embeddings import HashEmbedder, HashingBM25

    def rt(**kw):
        return build_runtime(
            Settings(data_dir=tmp_path / "data", **kw),
            client=QdrantClient(":memory:"),
            dense=HashEmbedder(),
            sparse=HashingBM25(),
        )

    assert rt().retriever.expander is None
    with pytest.raises(ConfigError, match="no knowledge graph"):
        rt(expander="graph", graph_db=tmp_path / "missing.sqlite")
    wired = rt(expander="graph", graph_db=graph.path).retriever.expander
    assert isinstance(wired, GraphExpander) and wired.graph.path == graph.path
    assert wired.slots == 1
    fused = rt(expander="graph", graph_db=graph.path, graph_slots=0).retriever.expander
    assert fused.slots == 0
    assert not wired.gap_only
    assert rt(
        expander="graph", graph_db=graph.path, graph_gap_only=True
    ).retriever.expander.gap_only
    assert {"expander", "graph_db", "graph_slots", "graph_gap_only"} <= set(SETTING_KEYS)


def test_identifier_entities_types_names_by_shape(chunks):
    from slop_academy.schemas import Chunk

    c = Chunk(
        id="x",
        source="s",
        path="p.md",
        text="Set `OLLAMA_KEEP_ALIVE`, call `interrupt()` or langgraph.types.interrupt, "
        "build a StateGraph with thread_id; run `uv run slop eval run --case x`. A b.",
    )
    assert identifier_entities(c) == [
        ("OLLAMA_KEEP_ALIVE", "setting"),
        ("interrupt()", "function"),
        ("StateGraph", "class"),
        ("thread_id", "function"),
    ]


def test_extraction_stops_at_the_deadline(tmp_path, chunks):
    model = FakeStructuredChat(responses=[])
    g = GraphStore(tmp_path / "g.sqlite")
    assert extract_chunks(model, g, [chunks["hitl"]], model="m", deadline=0.0) == 0
    assert g.extracted() == {}
