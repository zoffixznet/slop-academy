"""`langgraph` engine: LangGraph StateGraph doing corrective RAG with guardrail nodes.

Retrieval is graded by one structured-output call per round, covering every retrieved
chunk at once so the grading budget stays flat regardless of how many chunks come back.
When fewer than two chunks grade relevant the query is rewritten and retrieval runs
again, bounded to two rewrites. After that budget the engine answers from whatever was
graded relevant, and refuses only when nothing was. Citation problems on the
generated answer trigger a bounded retry through the same generate node, the graph
equivalent of the chain engine's Python retry loop.

Per-run state (`RunState`, the retriever, the model runnables) is not part of the graph
state, since it does not need to be serialised for a single-shot, checkpointer-less run.
The graph declares `context_schema=RunContext`, `answer()` passes `context=RunContext(run)`,
and node methods take `runtime: Runtime[RunContext]` and read `runtime.context.run` (the
LangGraph 1.x way to pass run-scoped dependencies). They reach the retriever and the LCEL
chains through the closure over `self`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Annotated, Any, Literal, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from pydantic import BaseModel, Field

from ..citations import citation_problems
from ..llm import (
    Sampling,
    langchain_chat_model,
    thinking_from_langchain,
    translate_errors,
    usage_from_langchain,
)
from ..schemas import Answer, EngineResult, RetrievedChunk
from .base import Engine
from .common import RunState, format_context, retry_feedback, system_prompt

# Node names, also used as the mermaid diagram's node labels.
INPUT_GUARD = "input_guard"
RETRIEVE = "retrieve"
GRADE_DOCUMENTS = "grade_documents"
REWRITE_QUERY = "rewrite_query"
GENERATE = "generate"
VALIDATE = "validate"
OUTPUT_GUARD = "output_guard"
REFUSE = "refuse"

# Corrective RAG rewrites the query at most this many times before giving up.
MAX_REWRITES = 2
# The floor of the step budget: generous headroom over the deepest real path at the default
# retry budget; catches a genuine bug as GraphRecursionError instead of letting a broken
# conditional edge spin until the default limit. recursion_limit() raises it when
# SLOP_OUTPUT_RETRIES makes the deepest path longer.
RECURSION_LIMIT = 25


def recursion_limit(output_retries: int) -> int:
    """The step budget for one run: the deepest real path (input guard, every retrieve/grade
    round with a rewrite between them, every generate/validate attempt, output guard) plus
    headroom, never below RECURSION_LIMIT."""
    deepest = 1 + 2 * (MAX_REWRITES + 1) + MAX_REWRITES + 2 * (output_retries + 1) + 1
    return max(RECURSION_LIMIT, deepest + 5)


REFUSAL_WEAK_RETRIEVAL = (
    "The documentation still doesn't look relevant enough after rewriting the search, "
    "so I won't guess at an answer."
)

GRADE_SYSTEM_PROMPT = """\
You grade retrieved documentation excerpts for relevance to a question.

Look at each excerpt in the <documents> block and decide which ones actually help answer \
the question below. An excerpt that only mentions the topic in passing, without a useful \
detail, is not relevant. Return the ids of the relevant excerpts only.
"""

REWRITE_SYSTEM_PROMPT = """\
The search query below did not retrieve enough relevant documentation. Rewrite it into a \
better search query: more specific, using terminology likely to appear in the docs, still \
about the same underlying question.
"""


class DocGrade(BaseModel):
    """Which retrieved chunks are relevant enough to answer the question."""

    relevant_ids: list[str] = Field(
        description="ids of the retrieved chunks (the id attribute on each <doc> tag) that "
        "are relevant and useful for answering the question; empty if none are"
    )


class RewriteQuery(BaseModel):
    """A rewritten search query for a round where retrieval came back weak."""

    query: str = Field(description="a better search query, still about the same question")


def _merge_chunks(
    existing: list[RetrievedChunk], new: list[RetrievedChunk]
) -> list[RetrievedChunk]:
    """The `pool` reducer: dedupe by chunk id, keeping the first occurrence (earlier rounds
    ranked it higher). Merging a list already in the pool is a no-op, so a node may return
    either its own new chunks or the whole pool."""
    seen = {r.chunk.id for r in existing}
    merged = list(existing)
    for r in new:
        if r.chunk.id not in seen:
            merged.append(r)
            seen.add(r.chunk.id)
    return merged


def _higher(current: float, new: float) -> float:
    """The `top_dense` reducer. Builtin `max` cannot stand in: LangGraph inspects a reducer's
    signature, and builtins have none."""
    return max(current, new)


class GraphState(TypedDict, total=False):
    query: str  # current search query, replaced on each rewrite
    rewrites: int  # number of rewrite_query rounds spent so far
    # The two keys every retrieve round adds to rather than replaces. Each round returns only
    # its own results and the reducer folds them in, so the accumulation lives in the schema,
    # and several writers in one step (a Send fan-out) merge instead of raising
    # InvalidUpdateError.
    pool: Annotated[list[RetrievedChunk], _merge_chunks]  # every kept chunk, deduped by id
    top_dense: Annotated[float, _higher]  # best dense score seen across all retrieve rounds
    relevant: list[RetrievedChunk]  # chunks the last grading round kept
    answer: Answer | None
    schema_problems: list[str]  # set when generate's output failed schema validation
    problems: list[str]  # validate's findings for the current answer
    # Extra turns fed back to generate on a citation retry. A plain value, not an append
    # reducer: _validate_node returns the whole list, so it also works unchanged in a graph
    # whose state schema declares no reducer for it.
    feedback: list[BaseMessage]
    attempt: int  # number of generate calls made so far
    raw: Any  # the raw AIMessage from the last generate call, for retry feedback
    result: EngineResult | None  # set by whichever terminal node ends the run


class RunOutput(TypedDict):
    """What `invoke` returns (the graph's output schema): the result alone, not the working
    state (pools, raw model messages, retry feedback) the nodes pass between them."""

    result: EngineResult


@dataclass
class RunContext:
    """Run-scoped dependencies, passed with `invoke(..., context=...)` and kept out of the
    graph state."""

    run: RunState


def _run(runtime: Runtime[RunContext]) -> RunState:
    return runtime.context.run


class LangGraphEngine(Engine):
    name = "langgraph"
    description = "LangGraph StateGraph: corrective RAG with guardrail nodes and conditional edges"

    def __init__(self, rt, model: Any = None) -> None:
        super().__init__(rt, model)
        llm = model or langchain_chat_model(
            self.settings.chat,
            self.settings,
            reasoning=self.settings.reasoning,
            sampling=Sampling.from_settings(self.settings),
        )
        # json_schema is the with_structured_output method that actually enforces the
        # schema on Ollama; see llm.py and the other engines for the same choice.
        structured_answer = llm.with_structured_output(
            Answer, method="json_schema", include_raw=True
        )
        structured_grade = llm.with_structured_output(
            DocGrade, method="json_schema", include_raw=True
        )
        structured_rewrite = llm.with_structured_output(
            RewriteQuery, method="json_schema", include_raw=True
        )

        answer_prompt = ChatPromptTemplate.from_messages(
            [
                ("system", "{system}"),
                ("human", "{context}\n\nQuestion: {question}"),
                MessagesPlaceholder("feedback", optional=True),
            ]
        )
        self._generate_chain = answer_prompt | structured_answer

        grade_prompt = ChatPromptTemplate.from_messages(
            [("system", GRADE_SYSTEM_PROMPT), ("human", "{context}\n\nQuestion: {question}")]
        )
        self._grade_chain = grade_prompt | structured_grade

        rewrite_prompt = ChatPromptTemplate.from_messages(
            [
                ("system", REWRITE_SYSTEM_PROMPT),
                ("human", "Original question: {question}\nCurrent search query: {query}"),
            ]
        )
        self._rewrite_chain = rewrite_prompt | structured_rewrite

        self._graph = _build_graph(
            self._nodes(), self._route_input_guard, self._route_grade, self._route_validate
        ).compile()

    def _nodes(self) -> dict[str, Any]:
        return {
            INPUT_GUARD: self._input_guard_node,
            RETRIEVE: self._retrieve_node,
            GRADE_DOCUMENTS: self._grade_node,
            REWRITE_QUERY: self._rewrite_node,
            GENERATE: self._generate_node,
            VALIDATE: self._validate_node,
            OUTPUT_GUARD: self._output_guard_node,
            REFUSE: self._refuse_node,
        }

    # -- nodes ------------------------------------------------------------------------

    def _input_guard_node(self, state: GraphState, runtime: Runtime[RunContext]) -> dict:
        run = _run(runtime)
        decision = run.guard_input()
        if decision.blocked:
            return {"result": _in_state(run, run.blocked(decision.message))}
        return {"query": run.clean_question}

    def _retrieve_node(self, state: GraphState, runtime: Runtime[RunContext]) -> dict:
        run = _run(runtime)
        run.step(RETRIEVE)
        hits = self.rt.retriever.search(state["query"])
        kept = run.set_retrieved(hits)  # applies the indirect-injection context guard
        # Only this round's results: the reducers on `pool` and `top_dense` fold them in.
        return {"pool": kept, "top_dense": run.top_dense}

    def _grade_node(self, state: GraphState, runtime: Runtime[RunContext]) -> dict:
        run = _run(runtime)
        run.step(GRADE_DOCUMENTS)
        pool = state["pool"]  # every round so far, merged by the reducer
        # run.retrieved holds the whole pool until generate narrows it to the chunks graded
        # relevant; citations are then checked against exactly the chunks generate was shown.
        run.retrieved = pool
        run.top_dense = state["top_dense"]
        out = self._grade_chain.invoke(
            {"context": format_context(pool), "question": run.clean_question}
        )
        run.usage.llm_calls += 1
        run.usage.add_tokens(*usage_from_langchain(out.get("raw")))
        run.note_thinking(thinking_from_langchain(out.get("raw")))
        graded = out.get("parsed")
        valid_ids = {r.chunk.id for r in pool}
        relevant_ids = {i for i in graded.relevant_ids if i in valid_ids} if graded else set()
        relevant = [r for r in pool if r.chunk.id in relevant_ids]
        return {"relevant": relevant}

    def _rewrite_node(self, state: GraphState, runtime: Runtime[RunContext]) -> dict:
        run = _run(runtime)
        run.step(REWRITE_QUERY)
        run.usage.retries += 1
        out = self._rewrite_chain.invoke({"question": run.clean_question, "query": state["query"]})
        run.usage.llm_calls += 1
        run.usage.add_tokens(*usage_from_langchain(out.get("raw")))
        run.note_thinking(thinking_from_langchain(out.get("raw")))
        parsed = out.get("parsed")
        new_query = parsed.query if parsed and parsed.query.strip() else state["query"]
        return {"query": new_query, "rewrites": state.get("rewrites", 0) + 1}

    def _generate_node(self, state: GraphState, runtime: Runtime[RunContext]) -> dict:
        run = _run(runtime)
        attempt = state.get("attempt", 0)
        run.step(GENERATE if attempt == 0 else "generate_retry")
        if attempt:
            run.usage.retries += 1
        relevant = state["relevant"]
        run.retrieved = relevant  # exactly what the model is about to see
        out = self._generate_chain.invoke(
            {
                "system": system_prompt(self.rt.guardrails, self.settings),
                "context": format_context(relevant),
                "question": run.clean_question,
                "feedback": state.get("feedback", []),
            }
        )
        run.usage.llm_calls += 1
        raw = out.get("raw")
        run.usage.add_tokens(*usage_from_langchain(raw))
        run.note_thinking(thinking_from_langchain(raw))
        parsed = out.get("parsed")
        schema_problems: list[str] = []
        if parsed is None:
            err = out.get("parsing_error")
            schema_problems = [run.schema_problem(err, raw)]
        return {
            "answer": parsed,
            "schema_problems": schema_problems,
            "attempt": attempt + 1,
            "raw": raw,
        }

    def _validate_node(self, state: GraphState, runtime: Runtime[RunContext]) -> dict:
        run = _run(runtime)
        run.step(VALIDATE)
        answer = state.get("answer")
        if answer is None:
            problems = state.get("schema_problems") or ["no schema-valid answer was produced"]
        else:
            problems = citation_problems(answer, run.retrieved)
        if not problems:
            return {"problems": []}
        if state.get("attempt", 0) <= self.settings.output_retries:
            raw = state.get("raw")
            feedback = [
                *state.get("feedback", []),
                raw if isinstance(raw, AIMessage) else AIMessage(content=str(raw)),
                HumanMessage(content=retry_feedback(problems)),
            ]
            return {"problems": problems, "feedback": feedback}
        if answer is None:
            # No schema-valid answer ever came back; nothing left to hand the output guard.
            return {"problems": problems, "result": _in_state(run, run.schema_failure(problems))}
        # Schema-valid but still badly cited: the output guard removes bad quotes with a
        # warning and refuses only for unknown or missing citations.
        return {"problems": problems}

    def _output_guard_node(self, state: GraphState, runtime: Runtime[RunContext]) -> dict:
        run = _run(runtime)
        return {"result": _in_state(run, run.finish(state["answer"]))}

    def _refuse_node(self, state: GraphState, runtime: Runtime[RunContext]) -> dict:
        run = _run(runtime)
        run.step(REFUSE)
        refusal = Answer(answer=REFUSAL_WEAK_RETRIEVAL, citations=[], refused=True)
        # run.finish still runs the output guard on this refusal, so its verdicts (and the
        # "output_guard" step) are recorded exactly as they would be for a real answer.
        return {"result": _in_state(run, run.finish(refusal))}

    # -- routing ------------------------------------------------------------------------

    def _route_input_guard(self, state: GraphState) -> Literal["blocked", "ok"]:
        return "blocked" if state.get("result") is not None else "ok"

    def _route_grade(self, state: GraphState) -> Literal["generate", "rewrite", "refuse"]:
        relevant = len(state.get("relevant", []))
        if relevant >= 2:
            return "generate"
        if state.get("rewrites", 0) < MAX_REWRITES:
            return "rewrite"
        # Out of rewrites: one relevant chunk is still worth answering from; none is not.
        return "generate" if relevant else "refuse"

    def _route_validate(self, state: GraphState) -> Literal["retry", "ok", "fail"]:
        if state.get("result") is not None:
            return "fail"
        if not state.get("problems"):
            return "ok"
        if state.get("attempt", 0) <= self.settings.output_retries:
            return "retry"
        return "ok" if state.get("answer") is not None else "fail"

    # -- entry point ------------------------------------------------------------------

    def answer(self, question: str) -> EngineResult:
        run = RunState(self.name, question, self.rt.guardrails)
        with translate_errors(self.settings):
            output: RunOutput = self._graph.invoke(
                GraphState(),
                config={"recursion_limit": recursion_limit(self.settings.output_retries)},
                context=RunContext(run),
            )
        return output["result"].model_copy(update={"question": question})


def _in_state(run: RunState, result: EngineResult) -> EngineResult:
    """The result as it travels through the graph state: with the input guard's redacted
    question instead of the raw one. Tracing records every node's output, so the raw question
    (an email address, a key) would otherwise reach a span; `answer` puts it back."""
    return result.model_copy(update={"question": run.clean_question})


def _build_graph(nodes: dict[str, Any], route_input, route_grade, route_validate) -> StateGraph:
    """Wire the fixed node/edge structure. Shared by the engine and `mermaid()` so the
    diagram can never drift from what actually runs."""
    g: StateGraph = StateGraph(GraphState, context_schema=RunContext, output_schema=RunOutput)
    for name, fn in nodes.items():
        g.add_node(name, fn)
    g.add_edge(START, INPUT_GUARD)
    g.add_conditional_edges(INPUT_GUARD, route_input, {"blocked": END, "ok": RETRIEVE})
    g.add_edge(RETRIEVE, GRADE_DOCUMENTS)
    g.add_conditional_edges(
        GRADE_DOCUMENTS,
        route_grade,
        {"generate": GENERATE, "rewrite": REWRITE_QUERY, "refuse": REFUSE},
    )
    g.add_edge(REWRITE_QUERY, RETRIEVE)
    g.add_edge(GENERATE, VALIDATE)
    g.add_conditional_edges(
        VALIDATE, route_validate, {"retry": GENERATE, "ok": OUTPUT_GUARD, "fail": END}
    )
    g.add_edge(OUTPUT_GUARD, END)
    g.add_edge(REFUSE, END)
    return g


def mermaid() -> str:
    """Diagram of the compiled graph's structure, for the field guide.

    Builds the same node/edge layout with inert placeholders, so it never needs a model
    or a runtime: the diagram only depends on the graph shape, not on what the nodes do.
    """

    def _placeholder_node(state: GraphState) -> dict:
        return {}

    def _placeholder_route(state: GraphState) -> str:
        return "ok"

    names = [
        INPUT_GUARD,
        RETRIEVE,
        GRADE_DOCUMENTS,
        REWRITE_QUERY,
        GENERATE,
        VALIDATE,
        OUTPUT_GUARD,
        REFUSE,
    ]
    graph = _build_graph(
        {name: _placeholder_node for name in names},
        _placeholder_route,
        _placeholder_route,
        _placeholder_route,
    ).compile()
    return graph.get_graph().draw_mermaid()
