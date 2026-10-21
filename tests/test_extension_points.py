"""The hooks the labs plug into: a long-term store on the screener graph and a streaming
view of an engine run. Neither changes behaviour until a lab uses it."""

from __future__ import annotations

from langgraph.store.memory import InMemoryStore

from fakes import FakeStructuredChat, ai, answer_json
from slop_academy.screener.session import ScreenerSession

Q = "How does interrupt and Command resume work in LangGraph?"


def test_screener_graph_accepts_a_long_term_store(runtime):
    from test_screener import DocGroundedChat

    store = InMemoryStore()
    store.put(("memory", "jane"), "weak-topics", {"topics": ["adk"]})
    with ScreenerSession(runtime, model=DocGroundedChat(), store=store) as session:
        assert session.graph.store is store
        sid = session.start(1)
        pending = session.pending(sid)
        assert pending.prompt
    # The store outlives the session and is shared across threads, unlike the checkpointer.
    assert store.get(("memory", "jane"), "weak-topics").value == {"topics": ["adk"]}
    with ScreenerSession(runtime, model=DocGroundedChat()) as plain:
        assert plain.graph.store is None


def test_default_stream_yields_only_the_final_result(runtime):
    from slop_academy.engines.base import Engine
    from slop_academy.engines.chain import ChainEngine

    class Plain(ChainEngine):
        name = "plain"
        stream = Engine.stream  # an engine that has not wired streaming up

    chunk = runtime.retriever.search(Q)[0].chunk
    engine = Plain(runtime, model=FakeStructuredChat(responses=[ai(answer_json(chunk))]))
    events = list(engine.stream(Q))
    assert [e for e, _ in events] == ["result"]
    result = events[0][1]
    assert result.status == "answered" and result.answer.citations[0].chunk_id == chunk.id


def test_an_engine_can_override_stream_with_tokens(runtime):
    from slop_academy.engines.chain import ChainEngine

    class Streaming(ChainEngine):
        name = "chain-stream"

        def stream(self, question):
            for word in ("one", "two"):
                yield "token", word
            yield "step", "output_guard"
            yield "result", self.answer(question)

    chunk = runtime.retriever.search(Q)[0].chunk
    engine = Streaming(runtime, model=FakeStructuredChat(responses=[ai(answer_json(chunk))]))
    events = list(engine.stream(Q))
    assert events[:3] == [("token", "one"), ("token", "two"), ("step", "output_guard")]
    assert events[-1][0] == "result" and events[-1][1].engine == "chain-stream"
