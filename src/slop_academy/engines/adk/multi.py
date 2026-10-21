"""`adk-multi` engine: a supervisor, three retrieval workers and a join, as an ADK Workflow.

The graph has a fixed width. `plan` fans out to all three worker nodes every time and a
`JoinNode` waits for all three, so the join's predecessor set never changes; a worker whose
sub-question does not exist returns an empty finding, because a node that feeds a join must
produce an output. The planner and the synthesizer are two `Agent`s without tools (the
workers do the searching, with no model), and `guard_input`, `validate` (with its retry loop)
and `finalize` are the `adk` engine's own nodes.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from google.adk import Agent, Runner
from google.adk.agents.context import Context
from google.adk.sessions import InMemorySessionService
from google.adk.workflow import START, FunctionNode, JoinNode, Workflow

from ...llm import adk_model
from ...schemas import RetrievedChunk
from ..base import Engine
from ..common import ANSWER_FORMAT_HINT, format_context, system_prompt
from ..supervisor import (
    MAX_WORKERS,
    PLAN_FORMAT_HINT,
    parse_sub_questions,
    plan_prompt,
    pool_chunks,
)
from .agent import (
    after_model_guard,
    finalize_node,
    guard_input_node,
    refuse_node,
    validate_node,
)
from .engine import APP_NAME, ADKEngine

if TYPE_CHECKING:
    from ...runtime import Runtime


class ADKMultiEngine(ADKEngine):
    name = "adk-multi"
    description = "Google ADK Workflow: planner agent, three retrieval workers, JoinNode, synthesis"

    def __init__(self, rt: Runtime, model: Any = None) -> None:
        Engine.__init__(self, rt, model)
        llm = model or adk_model(self.settings.chat, self.settings)
        self._uses_litellm = model is None and not isinstance(llm, str)
        self.run = None
        self.final = None
        self.input_guard_ran = False
        self.canary_leak = False
        # One group of kept chunks per search: index 0 the original question, 1.. the workers.
        self.findings: list[list[RetrievedChunk]] = []

        self.planner = build_planner(self, llm)
        self.synthesizer = build_synthesizer(self, llm)
        self.workflow = build_multi_workflow(self, self.planner, self.synthesizer)
        self.session_service = InMemorySessionService()
        self.runner = Runner(
            app_name=APP_NAME, node=self.workflow, session_service=self.session_service
        )

    def begin(self, question: str) -> None:
        super().begin(question)
        self.findings = [[] for _ in range(MAX_WORKERS + 1)]


def build_planner(engine: ADKMultiEngine, model: Any) -> Agent:
    """The supervisor: no tools, asked for a JSON list of sub-questions (parsed by hand, the
    way the study agent's answer is, since a schema is not enforced on every provider)."""
    return Agent(
        name="planner",
        model=model,
        instruction=f"{plan_prompt()}\n{PLAN_FORMAT_HINT}",
        after_model_callback=after_model_guard(engine),
    )


def build_synthesizer(engine: ADKMultiEngine, model: Any) -> Agent:
    """Writes the cited answer from the pooled excerpts; the same rules as every engine's
    system prompt, with no search tool because the workers already searched."""
    return Agent(
        name="synthesizer",
        model=model,
        instruction=f"{system_prompt(engine.rt.guardrails)}{ANSWER_FORMAT_HINT}",
        after_model_callback=after_model_guard(engine),
    )


def build_multi_workflow(engine: ADKMultiEngine, planner: Agent, synthesizer: Agent) -> Workflow:
    guard_input = guard_input_node(engine)
    refuse = refuse_node(engine)
    validate = validate_node(engine)
    finalize = finalize_node(engine)

    def retrieve(ctx: Context, node_input: str) -> str:
        # The first search is the original question, so hit@k and MRR measure the same
        # retrieval as every other engine; the workers only widen what synthesis sees.
        run = engine.run
        run.step("retrieve")
        engine.findings[0] = run.set_retrieved(engine.rt.retriever.search(node_input))
        return f"Question: {node_input}"  # the planner's input

    def plan(ctx: Context, node_input: str) -> list[str]:
        engine.run.step("plan")
        return parse_sub_questions(node_input)  # every worker receives this list

    def worker_node(index: int) -> FunctionNode:
        def worker(ctx: Context, node_input: list[str]) -> dict:
            if index > len(node_input):
                return {"sub_question": None, "chunks": 0}  # the join still needs an output
            run = engine.run
            run.step("worker")
            sub_question = node_input[index - 1]
            kept = run.set_retrieved(engine.rt.retriever.search(sub_question))
            engine.findings[index] = kept
            return {"sub_question": sub_question, "chunks": len(kept)}

        return FunctionNode(func=worker, name=f"worker_{index}")

    workers = tuple(worker_node(i) for i in range(1, MAX_WORKERS + 1))
    join = JoinNode(name="join")

    def synthesize(ctx: Context, node_input: dict) -> str:
        # node_input is the join's output, keyed by worker name; the chunks themselves are
        # on the engine, so the session events stay small.
        run = engine.run
        run.step("synthesize")
        pool = pool_chunks(engine.findings)
        run.retrieved = pool
        run.top_dense = max((r.dense_score or 0.0 for r in pool), default=0.0)
        return f"{format_context(pool)}\n\nQuestion: {run.clean_question}"

    return Workflow(
        name="slop_multi_workflow",
        edges=[
            (START, guard_input),
            (guard_input, {"blocked": refuse, "ok": retrieve}),
            (retrieve, planner),
            (planner, plan),
            (plan, workers),  # a tuple of targets is a fan-out: all three, every time
            *[(w, join) for w in workers],
            (join, synthesize),
            (synthesize, synthesizer),
            (synthesizer, validate),
            (validate, {"done": finalize, "retry": synthesizer}),
            (refuse, finalize),
        ],
    )
