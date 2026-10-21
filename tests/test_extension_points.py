"""The hooks the labs plug into: a long-term store on the screener graph and a streaming
view of an engine run. Neither changes behaviour until a lab uses it."""

from __future__ import annotations

from langgraph.store.memory import InMemoryStore

from slop_academy.engines.base import Engine
from slop_academy.engines.common import RunState
from slop_academy.schemas import Answer, Citation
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


class Unstreamed(Engine):
    """An engine that only implements answer(): the base class streams it in the loosest sense."""

    name = "unstreamed"

    def answer(self, question):
        run = RunState(self.name, question, self.rt.guardrails)
        run.guard_input()
        kept = run.set_retrieved(self.rt.retriever.search(run.clean_question))
        top = kept[0].chunk
        quote = " ".join(top.text.split()[:6])
        citation = Citation(chunk_id=top.id, quote=quote)
        return run.finish(Answer(answer="An answer.", citations=[citation], refused=False))


def test_default_stream_yields_only_the_final_result(runtime):
    chunk = runtime.retriever.search(Q)[0].chunk
    events = list(Unstreamed(runtime).stream(Q))
    assert [e for e, _ in events] == ["result"]
    result = events[0][1]
    assert result.status == "answered" and result.answer.citations[0].chunk_id == chunk.id
    assert result.usage.first_token_s is None  # nothing was streamed


def test_an_engine_can_override_stream_with_tokens(runtime):
    class Streaming(Unstreamed):
        name = "streamed"

        def stream(self, question):
            for word in ("one", "two"):
                yield "token", word
            yield "step", "output_guard"
            yield from super().stream(question)

    events = list(Streaming(runtime).stream(Q))
    assert events[:3] == [("token", "one"), ("token", "two"), ("step", "output_guard")]
    assert events[-1][0] == "result" and events[-1][1].engine == "streamed"
