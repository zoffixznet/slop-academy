"""`lg-multi` engine: a LangGraph supervisor that fans out retrieval workers with `Send`.

`plan` searches the original question once, the way every other engine does, then asks the
model for up to MAX_WORKERS sub-questions. The conditional edge after it returns one
`Send("worker", {...})` per sub-question; each worker is a retrieval-only node (no model) that
searches its sub-question, runs the context guard and appends what it kept to `findings`, a
state key with an `operator.add` reducer, which is what lets several tasks write to one key.
`synthesize` runs once after the whole fan-out: it interleaves the searches by rank into a
pool of POOL_LIMIT chunks and hands it to the `langgraph` engine's own generate, validate and
output-guard nodes, retry loop included.

The workers run one at a time (`max_concurrency` 1): the retriever and the embedding model
behind it are one local server, and `RunState` is not built for concurrent writers. The
fan-out is still real (one task per `Send`); only the executor is throttled.
"""

from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict

from langchain_core.messages import BaseMessage
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from langgraph.types import Send

from ..llm import langchain_chat_model, translate_errors, usage_from_langchain
from ..schemas import Answer, EngineResult, RetrievedChunk
from .base import Engine
from .common import RunState
from .langgraph_rag import (
    GENERATE,
    INPUT_GUARD,
    OUTPUT_GUARD,
    VALIDATE,
    LangGraphEngine,
    RunContext,
    _run,
    answer_prompt,
)
from .supervisor import SubQuestions, clean_sub_questions, plan_prompt, pool_chunks

PLAN = "plan"
WORKER = "worker"
SYNTHESIZE = "synthesize"

# The deepest path is plan, one super-step of workers, synthesize, and the generate/validate
# retry budget; well under this.
RECURSION_LIMIT = 25


class MultiState(TypedDict, total=False):
    query: str  # the question after the input guard
    sub_questions: list[str]  # the supervisor's decomposition, at most MAX_WORKERS
    # (search index, kept chunks) per search: index 0 is the original question, 1.. the
    # workers. The reducer appends; synthesize sorts by index, so the pool does not depend on
    # the order the workers finished in.
    findings: Annotated[list[tuple[int, list[RetrievedChunk]]], operator.add]
    relevant: list[RetrievedChunk]  # the pooled context generate is shown
    answer: Answer | None
    schema_problems: list[str]
    problems: list[str]
    feedback: list[BaseMessage]
    attempt: int
    raw: Any
    result: EngineResult | None


class WorkerState(TypedDict):
    """What a `Send` carries to one worker: not the graph state, just its own job."""

    index: int
    sub_question: str


class LangGraphMultiEngine(LangGraphEngine):
    name = "lg-multi"
    description = "LangGraph supervisor: sub-questions fanned out to retrieval workers with Send"

    def __init__(self, rt, model: Any = None) -> None:
        Engine.__init__(self, rt, model)
        llm = model or langchain_chat_model(self.settings.chat, self.settings)
        structured_answer = llm.with_structured_output(
            Answer, method="json_schema", include_raw=True
        )
        structured_plan = llm.with_structured_output(
            SubQuestions, method="json_schema", include_raw=True
        )
        self._generate_chain = answer_prompt() | structured_answer
        prompt = ChatPromptTemplate.from_messages(
            [("system", plan_prompt()), ("human", "Question: {question}")]
        )
        self._plan_chain = prompt | structured_plan
        self._graph = _build_graph(
            self._nodes(), self._route_input_guard, self._fan_out, self._route_validate
        ).compile()

    def _nodes(self) -> dict[str, Any]:
        return {
            INPUT_GUARD: self._input_guard_node,
            PLAN: self._plan_node,
            WORKER: self._worker_node,
            SYNTHESIZE: self._synthesize_node,
            GENERATE: self._generate_node,
            VALIDATE: self._validate_node,
            OUTPUT_GUARD: self._output_guard_node,
        }

    # -- nodes ------------------------------------------------------------------------

    def _plan_node(self, state: MultiState, runtime: Runtime[RunContext]) -> dict:
        run = _run(runtime)
        run.step(PLAN)
        # The first search is the original question, so hit@k and MRR measure the same
        # retrieval as every other engine; only the pool synthesize sees is wider.
        kept = run.set_retrieved(self.rt.retriever.search(state["query"]))
        out = self._plan_chain.invoke({"question": run.clean_question})
        run.usage.llm_calls += 1
        run.usage.add_tokens(*usage_from_langchain(out.get("raw")))
        parsed = out.get("parsed")
        subs = clean_sub_questions(parsed.questions if parsed else [])
        return {"sub_questions": subs, "findings": [(0, kept)]}

    def _worker_node(self, state: WorkerState, runtime: Runtime[RunContext]) -> dict:
        run = _run(runtime)
        run.step(WORKER)
        kept = run.set_retrieved(self.rt.retriever.search(state["sub_question"]))
        return {"findings": [(state["index"], kept)]}

    def _synthesize_node(self, state: MultiState, runtime: Runtime[RunContext]) -> dict:
        run = _run(runtime)
        run.step(SYNTHESIZE)
        groups = [kept for _, kept in sorted(state["findings"], key=lambda f: f[0])]
        pool = pool_chunks(groups)
        run.top_dense = max((r.dense_score or 0.0 for r in pool), default=0.0)
        return {"relevant": pool}

    # -- routing ------------------------------------------------------------------------

    def _fan_out(self, state: MultiState) -> str | list[Send]:
        subs = state.get("sub_questions") or []
        if not subs:
            return SYNTHESIZE  # no decomposition: answer from the first search alone
        return [Send(WORKER, WorkerState(index=i, sub_question=q)) for i, q in enumerate(subs, 1)]

    # -- entry point ------------------------------------------------------------------

    def answer(self, question: str) -> EngineResult:
        run = RunState(self.name, question, self.rt.guardrails)
        with translate_errors(self.settings):
            final_state: MultiState = self._graph.invoke(
                MultiState(),
                config={"recursion_limit": RECURSION_LIMIT, "max_concurrency": 1},
                context=RunContext(run),
            )
        return final_state["result"]


def _build_graph(nodes: dict[str, Any], route_input, fan_out, route_validate) -> StateGraph:
    """Wire the fixed node/edge structure. Shared by the engine and `mermaid()`."""
    g: StateGraph = StateGraph(MultiState, context_schema=RunContext)
    for name, fn in nodes.items():
        g.add_node(name, fn)
    g.add_edge(START, INPUT_GUARD)
    g.add_conditional_edges(INPUT_GUARD, route_input, {"blocked": END, "ok": PLAN})
    # A list, not a dict: the edge returns Send objects (one worker task each) or the name
    # of the synthesize node when there is nothing to fan out.
    g.add_conditional_edges(PLAN, fan_out, [WORKER, SYNTHESIZE])
    g.add_edge(WORKER, SYNTHESIZE)  # runs once, after every worker of the super-step
    g.add_edge(SYNTHESIZE, GENERATE)
    g.add_edge(GENERATE, VALIDATE)
    g.add_conditional_edges(
        VALIDATE, route_validate, {"retry": GENERATE, "ok": OUTPUT_GUARD, "fail": END}
    )
    g.add_edge(OUTPUT_GUARD, END)
    return g


def mermaid() -> str:
    """Diagram of the graph's structure, built with inert placeholders."""

    def _placeholder_node(state: MultiState) -> dict:
        return {}

    def _placeholder_route(state: MultiState) -> str:
        return "ok"

    names = [INPUT_GUARD, PLAN, WORKER, SYNTHESIZE, GENERATE, VALIDATE, OUTPUT_GUARD]
    graph = _build_graph(
        {name: _placeholder_node for name in names},
        _placeholder_route,
        _placeholder_route,
        _placeholder_route,
    ).compile()
    return graph.get_graph().draw_mermaid()
