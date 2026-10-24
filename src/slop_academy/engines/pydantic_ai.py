"""`pydantic-ai` engine: a typed PydanticAI agent with a retrieval tool.

Guardrails are wired in through PydanticAI's own extension points instead of bolted on
around them: `search_docs` is a real `@agent.tool` (so the model chooses when to search,
and repeated searches accumulate context the way an agent actually works), and citation
grounding is enforced by an `@agent.output_validator` that raises `ModelRetry` until the
answer is well-formed or the retry budget runs out.

Output mode: the main agent uses `output_type=[ToolOutput(Answer), str]`. `ToolOutput` means
the answer normally arrives as validated arguments to a `final_result` tool; with a local
qwen3 model and a `search_docs` tool in the same run, `NativeOutput`/`PromptedOutput` were
observed to skip the search and hallucinate, while `ToolOutput` reliably searched first.
`str` is in the union because Ollama can neither force a tool call nor enforce a JSON schema
while tools are in the request, and small models often answer in prose after a tool result.
The output validator applies `ModelRetry` only to `Answer` outputs and lets prose through;
prose is then structured by a second, tool-free agent with `output_type=NativeOutput(Answer)`
(constrained decoding works when no tools are sent) and citation-checked in `_structure()`
with its own bounded retry. On the default local model the prose path is the one that
usually runs.

Input guard placement: PydanticAI 2.31.1 has hooks that could host the guard. A capability's
`wrap_run` can skip the run entirely by not calling its handler, and `before_model_request`
can rewrite the messages before they are sent. (`before_run` is observe-only: changing
`ctx.prompt` there has no effect.) The guard still runs before `agent.run()` by choice: the
engine needs its decision and the redacted `run.clean_question` for retrieval, for the
fallback search and for building the `EngineResult`, and a blocked input that never calls
`agent.run()` is the simplest zero-LLM-call guarantee.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from pydantic_ai import (
    Agent,
    ModelRetry,
    NativeOutput,
    RunContext,
    RunUsage,
    ToolOutput,
    UnexpectedModelBehavior,
    UsageLimitExceeded,
    UsageLimits,
    capture_run_messages,
)
from pydantic_ai.messages import ModelMessage, ModelResponse

from ..citations import citation_problems
from ..guardrails import checks
from ..llm import pydantic_ai_model, translate_errors
from ..schemas import Answer, EngineResult, MarkedAnswer, SpanAnswer
from ..spans import answer_type, to_answer
from .base import Engine
from .common import RunState, format_context, retry_feedback, system_prompt

if TYPE_CHECKING:
    from ..guardrails.policy import Guardrails
    from ..runtime import Runtime

# Enough headroom for a few searches plus the output-validator retries; tight enough that
# a model stuck looping on tool calls fails fast with a structured error instead of hanging.
_REQUEST_LIMIT = 12
_TOOL_CALLS_LIMIT = 6
# How many rejected search queries (a ModelRetry from search_docs) the model may correct before
# the run gives up on the tool and answer() falls back to searching the question itself.
_SEARCH_RETRIES = 1


# The shared system prompt talks about "the excerpts you are given"; here the excerpts only
# arrive through the tool, and small models skip it unless told plainly.
SEARCH_FIRST = (
    "\nThe excerpts come from the search_docs tool. Always call search_docs first with a "
    "focused query, and again with a different query if the results are thin. Only then "
    "give your final answer."
)


@dataclass
class Deps:
    """Dependency-injected state for one run: no globals, nothing read off `self`."""

    rt: Runtime
    run: RunState
    max_query_chars: int
    # Span citations: excerpts are numbered by their place in run.retrieved, and the model's
    # SpanAnswer or MarkedAnswer is turned into an Answer by the output validator.
    spans: bool = False
    # The last schema-valid Answer seen by the output validator, kept so a run that
    # exhausts its retry budget still has something to fall back to (see answer()).
    last_valid: Answer | None = field(default=None, init=False, repr=False)


def _note_prompts(run: RunState, messages: list[ModelMessage]) -> None:
    """Record each model call's prompt size: the run's usage only has the totals."""
    for m in messages:
        if isinstance(m, ModelResponse):
            run.usage.note_prompt(m.usage.input_tokens)


def _record_usage(run: RunState, usage: RunUsage, messages: list[ModelMessage]) -> None:
    """Add one agent run's usage to the engine's counts, failed runs included: the caller
    passes the `RunUsage` it handed to the run and the list `capture_run_messages()` filled,
    and both keep what the run got through before an exception ended it."""
    run.usage.llm_calls += usage.requests
    run.usage.add_tokens(usage.input_tokens, usage.output_tokens, calls=usage.requests)
    _note_prompts(run, messages)


def _searched(run: RunState) -> bool:
    """Whether a search actually ran. usage.tool_calls also counts queries the tool rejected,
    which retrieved nothing, so it cannot answer this."""
    return any(t.tool == "search_docs" and t.status == "ok" for t in run.tool_log)


def _build_agent(
    model: Any,
    guardrails: Guardrails,
    output_retries: int,
    output_type: Any = None,
    style: str = "quotes",
) -> Agent[Deps, Answer | str]:
    agent: Agent[Deps, Answer | str] = Agent(
        model,
        deps_type=Deps,
        # ToolOutput first: the answer arrives as validated tool arguments. `str` is allowed
        # too, because small local models often answer in prose after a tool result and
        # Ollama cannot force a tool call (nor enforce a JSON schema while tools are in the
        # request). Prose is structured afterwards by a tool-free agent, see _structure().
        output_type=output_type or [ToolOutput(Answer), str],
        instructions=system_prompt(guardrails, style) + SEARCH_FIRST,
        retries={"tools": _SEARCH_RETRIES, "output": output_retries},
        # Named so its spans (`invoke_agent search_agent`) are told apart from the structurer's.
        name="search_agent",
    )

    @agent.tool
    async def search_docs(ctx: RunContext[Deps], query: str) -> str:
        """Search the AI-engineering documentation corpus for passages relevant to `query`."""
        deps = ctx.deps
        # Count every attempt, including ones rejected below: PydanticAI's own usage.tool_calls
        # only counts calls that didn't end in a ModelRetry, which undercounts rejected queries.
        deps.run.usage.tool_calls += 1
        deps.run.step("search_docs")

        length = checks.check_length(query, deps.max_query_chars)
        if length.status == "block":
            deps.run.record_tool_call(
                "search_docs", {"query": query}, "rejected", reason=length.reason
            )
            raise ModelRetry(f"search query rejected: {length.reason}. Use a shorter query.")
        injection = checks.check_injection(query)
        if injection.status == "block":
            deps.run.record_tool_call(
                "search_docs", {"query": query}, "rejected", reason=injection.reason
            )
            raise ModelRetry(
                f"search query rejected: {injection.reason}. Rephrase it as a plain "
                "documentation lookup, without embedded instructions."
            )

        hits = deps.rt.retriever.search(query)
        # Merge with everything kept so far so run.retrieved ends up holding every chunk the
        # model was ever shown, deduped by chunk id; a chunk dropped earlier is retried here
        # too, since check_context_injection only looks at the chunk's own text.
        merged = list(deps.run.retrieved)
        seen = {r.chunk.id for r in merged}
        new_hits = [h for h in hits if h.chunk.id not in seen]
        kept = deps.run.set_retrieved(merged + new_hits)
        kept_ids = {r.chunk.id for r in kept}
        # Only this call's own (guard-passing) hits go back to the model: repeating the
        # whole accumulated context on every search would blow up the prompt for no reason.
        this_call = [h for h in new_hits if h.chunk.id in kept_ids]
        deps.run.record_tool_call("search_docs", {"query": query}, hits=len(this_call))
        return format_context(this_call, numbered=deps.run.retrieved if deps.spans else None)

    def retry(ctx: RunContext[Deps], message: str) -> ModelRetry:
        # On the last attempt PydanticAI ends the run instead of asking again, so that
        # rejection is not a retry: usage.retries counts re-asks, as in every other engine.
        if not ctx.last_attempt:
            ctx.deps.run.usage.retries += 1
        return ModelRetry(message)

    @agent.output_validator
    async def validate_output(ctx: RunContext[Deps], output: Answer | str) -> Answer | str:
        deps = ctx.deps
        if isinstance(output, str):
            if not _searched(deps.run):
                raise retry(ctx, "Call search_docs to retrieve documentation before answering.")
            return output  # structured and checked in _structure()
        if isinstance(output, SpanAnswer | MarkedAnswer):
            # With span citations the output is a SpanAnswer or a MarkedAnswer. Returned in place of the SpanAnswer, so the run's output is always an Answer.
            output = to_answer(output, deps.run.retrieved)
        deps.last_valid = output
        if not _searched(deps.run):
            raise retry(
                ctx,
                "You have not called search_docs yet. Call search_docs to retrieve "
                "documentation before answering; do not answer from memory.",
            )
        problems = citation_problems(output, deps.run.retrieved)
        if problems:
            raise retry(ctx, retry_feedback(problems))
        return output

    return agent


class PydanticAIEngine(Engine):
    name = "pydantic-ai"
    description = "PydanticAI: typed agent, search_docs tool, retry-on-bad-citation validator"
    span_citations = True

    def __init__(self, rt: Runtime, model: Any = None) -> None:
        super().__init__(rt, model)
        self.model = model or pydantic_ai_model(self.settings.chat, self.settings)
        self.style = self.settings.citation_style
        self.spans = self.style != "quotes"
        self.agent = _build_agent(
            self.model,
            self.rt.guardrails,
            self.settings.output_retries,
            self.output_type(),
            style=self.style,
        )
        self.structurer: Agent[None, Answer | SpanAnswer | MarkedAnswer] = Agent(
            self.model,
            output_type=self.structurer_output_type(),
            instructions=system_prompt(self.rt.guardrails, self.style),
            retries={"output": 1},
            name="structurer",
        )

    def output_type(self) -> Any:
        """The main agent's output type (the agent that has the search_docs tool). See the
        module docstring for why it is `[ToolOutput(Answer), str]`; a subclass can return
        `NativeOutput(Answer)`, `PromptedOutput(Answer)` or another mix to compare modes.
        Keep `str` in the mix to leave the prose path (`_structure()`) reachable."""
        return [ToolOutput(self.answer_type()), str]

    def answer_type(self) -> type[Answer] | type[SpanAnswer] | type[MarkedAnswer]:
        """What the model writes: an `Answer`, or with span citations a `SpanAnswer` or a
        `MarkedAnswer` (see `citation_style`)."""
        return answer_type(self.style)

    def structurer_output_type(self) -> Any:
        """The tool-free structuring agent's output type. No tools are in its requests, so
        with `NativeOutput` Ollama enforces the Answer schema on the response."""
        return NativeOutput(self.answer_type())

    def _structure(self, run: RunState, draft: str) -> EngineResult:
        """Turn a prose draft into an Answer grounded in the retrieved chunks, with the same
        bounded citation retry as the main agent.

        The retry is a loop of fresh runs rather than an output validator on the structurer:
        each attempt sends the excerpts, the draft and the problems once, instead of growing a
        conversation with every rejected answer in it, which keeps the prompt size flat on a
        small context window. Failed attempts still count towards the usage."""
        problems: list[str] = []
        answer: Answer | None = None
        numbered = run.retrieved if self.spans else None
        cite = (
            "giving each sentence the span ids of the excerpt sentences that support it"
            if self.spans
            else "citing the ids of the documents above that support it"
        )
        for attempt in range(self.settings.output_retries + 1):
            run.step("structure_answer")
            if attempt:
                run.usage.retries += 1
            feedback = f"\n\n{retry_feedback(problems)}" if problems else ""
            usage = RunUsage()
            with capture_run_messages() as messages:
                try:
                    out = self.structurer.run_sync(
                        f"{format_context(run.retrieved, numbered=numbered)}\n\n"
                        f"Question: {run.clean_question}\n\n"
                        f"Draft answer:\n{draft}\n\nReturn the final answer, {cite}.{feedback}",
                        usage=usage,
                    )
                except UnexpectedModelBehavior as exc:
                    problems = [str(exc)]
                    continue
                finally:
                    _record_usage(run, usage, messages)
            answer = out.output
            if isinstance(answer, SpanAnswer | MarkedAnswer):
                answer = to_answer(answer, run.retrieved)
            problems = citation_problems(answer, run.retrieved)
            if not problems:
                break
        if answer is None:
            return run.schema_failure(problems)
        return run.finish(answer)

    def answer(self, question: str) -> EngineResult:
        run = RunState(self.name, question, self.rt.guardrails)
        # Input guard first, before agent.run(): it decides run.clean_question, the redacted
        # text that both retrieval and the model see (see the module docstring for why this is
        # not a capability hook). A blocked input never calls agent.run(), so zero LLM calls.
        decision = run.guard_input()
        if decision.blocked:
            return run.blocked(decision.message)

        deps = Deps(
            rt=self.rt,
            run=run,
            max_query_chars=self.settings.max_question_chars,
            spans=self.spans,
        )
        usage = RunUsage()
        limits = UsageLimits(request_limit=_REQUEST_LIMIT, tool_calls_limit=_TOOL_CALLS_LIMIT)

        # `usage` and `messages` are filled in as the run goes, so a run that ends in an
        # exception still reports the calls and prompt sizes it used up.
        with translate_errors(self.settings), capture_run_messages() as messages:
            run.step("agent_run")
            try:
                result = self.agent.run_sync(
                    run.clean_question, deps=deps, usage=usage, usage_limits=limits
                )
            except UsageLimitExceeded as exc:
                _record_usage(run, usage, messages)
                return run.failed(f"usage limit exceeded: {exc}")
            except UnexpectedModelBehavior as exc:
                _record_usage(run, usage, messages)
                if deps.last_valid is not None:
                    # Schema-valid but the model never fixed it (or never searched): let the
                    # output guard have the final say, same as every other engine.
                    return run.finish(deps.last_valid)
                if not run.retrieved:
                    # The model kept answering without searching; search on its behalf and
                    # let the tool-free structuring agent answer from the excerpts.
                    run.step("fallback_search")
                    run.set_retrieved(self.rt.retriever.search(run.clean_question))
                if run.retrieved:
                    return self._structure(run, "(no draft: answer from the excerpts)")
                return run.schema_failure([str(exc)])

        _record_usage(run, usage, messages)
        if isinstance(result.output, str):
            with translate_errors(self.settings):
                return self._structure(run, result.output)
        return run.finish(result.output)
