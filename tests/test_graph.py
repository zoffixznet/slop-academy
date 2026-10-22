"""The knowledge graph store, the extraction loop, and the graph-neighbourhood expander,
over a hand-built graph on the fixture corpus."""

from __future__ import annotations

import pytest

from fakes import FakeStructuredChat, ai
from slop_academy.config import Settings
from slop_academy.errors import ConfigError
from slop_academy.evals.experiments import SETTING_KEYS
from slop_academy.runtime import build_runtime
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


def test_expander_follows_named_entities_and_their_neighbours(runtime, graph, chunks):
    exp = GraphExpander(graph, runtime.store)
    out = exp.expand("How do I resume after `interrupt()`?", [], 5)
    assert [h.chunk.id for h in out] == [chunks["hitl"].id, chunks["persist"].id]
    assert [h.rank for h in out] == [1, 2]
    assert all(h.dense_score is None for h in out)
    assert out[0].chunk == chunks["hitl"]


def test_hub_entities_link_nothing(runtime, graph):
    exp = GraphExpander(graph, runtime.store)
    assert exp.link("What is LangGraph?") == {}
    assert exp.expand("What is LangGraph?", [], 5) == []


def test_expander_seeds_from_the_top_hits(runtime, graph, chunks):
    hit = runtime.retriever.search("interrupt pauses the graph", k=5)
    hitl = next(h for h in hit if h.chunk.id == chunks["hitl"].id)
    exp = GraphExpander(graph, runtime.store, seed_hits=1)
    out = exp.expand("an unrelated question", [hitl], 5)
    assert [h.chunk.id for h in out] == [chunks["hitl"].id, chunks["persist"].id]
    assert out[0].chunk is hitl.chunk  # chunks already in the hits are not fetched again


def test_entity_name_embeddings_link_paraphrases(runtime, graph):
    data = graph.load()
    eid = data.keys["before model callback"]
    graph.set_vectors(
        runtime.dense.name, {eid: runtime.dense.embed_documents(["before model callback"])[0]}
    )
    exp = GraphExpander(graph, runtime.store, runtime.dense, embed_min=0.3)
    assert exp.link("which callback runs before the model call") == {
        eid: pytest.approx(exp._nearest("which callback runs before the model call")[0][1])
    }
    # without vectors for the dense encoder's name, linking falls back to names only
    other = GraphExpander(graph, runtime.store, None)
    assert other.link("which callback runs before the model call") == {}


def test_stale_mentions_are_skipped(runtime, graph, chunks):
    from slop_academy.schemas import Chunk

    ghost = Chunk(id="gone", source="langgraph", path="x.md", text="interrupt", doc_hash="h")
    graph.save(ghost, [("interrupt", "function")], [], model="m", seconds=0.1)
    out = GraphExpander(graph, runtime.store).expand("`interrupt`", [], 5)
    assert "gone" not in {h.chunk.id for h in out}
    assert chunks["hitl"].id in {h.chunk.id for h in out}


def test_graph_hits_are_fused_into_retrieval(runtime, graph, chunks):
    # A cross-framework edge: the ADK callbacks chunk is one hop from `interrupt`.
    graph.save(
        chunks["hitl"],
        [("interrupt", "function"), ("before_model_callback", "function")],
        [("interrupt", "alternative_to", "before_model_callback")],
        model="m",
        seconds=1.0,
    )
    r = runtime.retriever
    q = "How do I resume after `interrupt()`?"
    plain = [h.chunk.id for h in r.search(q, k=4)]
    assert chunks["callbacks"].id not in plain
    r.expander = GraphExpander(graph, runtime.store)
    try:
        fused = r.search(q, k=4)
    finally:
        r.expander = None
    added = next(h for h in fused if h.chunk.id == chunks["callbacks"].id)
    assert added.dense_score is None  # no lift for the refusal floor
    assert [h.rank for h in fused] == [1, 2, 3, 4]
    assert fused[0].chunk.id == chunks["hitl"].id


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
    assert "expander" in SETTING_KEYS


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
