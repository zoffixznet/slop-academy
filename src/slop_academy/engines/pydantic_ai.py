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

import json
from collections.abc import AsyncIterator, Iterator
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from pydantic_ai import (
    Agent,
    AgentRunResultEvent,
    FunctionToolCallEvent,
    ModelRetry,
    NativeOutput,
    PartDeltaEvent,
    PartStartEvent,
    RunContext,
    RunUsage,
    TextPart,
    TextPartDelta,
    ToolCallPart,
    ToolCallPartDelta,
    ToolOutput,
    UnexpectedModelBehavior,
    UsageLimitExceeded,
    UsageLimits,
)
from pydantic_ai.messages import ModelMessage, ModelResponse

from ..citations import citation_problems
from ..guardrails import checks
from ..llm import pydantic_ai_model, translate_errors
from ..schemas import Answer, EngineResult
from .base import Engine, drain
from .common import RunState, format_context, retry_feedback, system_prompt
from .streaming import AnswerTap, drive

if TYPE_CHECKING:
    from ..guardrails.policy import Guardrails
    from ..runtime import Runtime

# Enough headroom for a few searches plus the output-validator retries; tight enough that
# a model stuck looping on tool calls fails fast with a structured error instead of hanging.
_REQUEST_LIMIT = 12
_TOOL_CALLS_LIMIT = 6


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
    # The last schema-valid Answer seen by the output validator, kept so a run that
    # exhausts its retry budget still has something to fall back to (see answer()).
    last_valid: Answer | None = field(default=None, init=False, repr=False)


def _note_prompts(run: RunState, messages: list[ModelMessage]) -> None:
    """Record each model call's prompt size: the run's usage only has the totals."""
    for m in messages:
        if isinstance(m, ModelResponse):
            run.usage.note_prompt(m.usage.input_tokens)


def _build_agent(
    model: Any, guardrails: Guardrails, output_retries: int, output_type: Any = None
) -> Agent[Deps, Answer | str]:
    agent: Agent[Deps, Answer | str] = Agent(
        model,
        deps_type=Deps,
        # ToolOutput first: the answer arrives as validated tool arguments. `str` is allowed
        # too, because small local models often answer in prose after a tool result and
        # Ollama cannot force a tool call (nor enforce a JSON schema while tools are in the
        # request). Prose is structured afterwards by a tool-free agent, see _structure().
        output_type=output_type or [ToolOutput(Answer), str],
        instructions=system_prompt(guardrails) + SEARCH_FIRST,
        retries={"output": output_retries},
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
        return format_context(this_call)

    @agent.output_validator
    async def validate_output(ctx: RunContext[Deps], output: Answer | str) -> Answer | str:
        deps = ctx.deps
        if isinstance(output, str):
            if deps.run.usage.tool_calls == 0:
                deps.run.usage.retries += 1
                raise ModelRetry("Call search_docs to retrieve documentation before answering.")
            return output  # structured and checked in _structure()
        deps.last_valid = output
        if deps.run.usage.tool_calls == 0:
            deps.run.usage.retries += 1
            raise ModelRetry(
                "You have not called search_docs yet. Call search_docs to retrieve "
                "documentation before answering; do not answer from memory."
            )
        problems = citation_problems(output, deps.run.retrieved)
        if problems:
            deps.run.usage.retries += 1
            raise ModelRetry(retry_feedback(problems))
        return output

    return agent


async def _events(agent: Agent, prompt: str, **kwargs: Any) -> AsyncIterator[Any]:
    """Every event of one agent run, ending with the `AgentRunResultEvent`. Unlike
    `run_stream`, this runs the graph to completion: a tool call after some text is still
    executed, and the output validator still gets its retries."""
    async with agent.run_stream_events(prompt, **kwargs) as events:
        async for event in events:
            yield event


class _Parts:
    """Routes a run's part events to answer taps. A text part is the prose draft; a
    `final_result` tool call carries the Answer as JSON arguments; a search call or a thought
    is not answer text. Parts are numbered per model response, so a new response's part 0
    replaces the last one's."""

    def __init__(self) -> None:
        self.names: dict[int, str] = {}
        self.taps: dict[int, AnswerTap] = {}

    def feed(self, event: Any) -> str:
        if isinstance(event, PartStartEvent):
            part = event.part
            self.taps[event.index] = AnswerTap()
            if isinstance(part, TextPart):
                self.names[event.index] = ""
                return self.taps[event.index].feed(part.content)
            if isinstance(part, ToolCallPart):
                self.names[event.index] = part.tool_name
                return self._args(event.index, part.args)
            self.names[event.index] = "-"
        elif isinstance(event, PartDeltaEvent):
            delta = event.delta
            if isinstance(delta, TextPartDelta) and self.names.get(event.index) == "":
                return self.taps[event.index].feed(delta.content_delta)
            if isinstance(delta, ToolCallPartDelta):
                if delta.tool_name_delta:
                    self.names[event.index] = (
                        self.names.get(event.index, "") + delta.tool_name_delta
                    )
                return self._args(event.index, delta.args_delta)
        return ""

    def _args(self, index: int, args: Any) -> str:
        if self.names.get(index) != "final_result" or not args:
            return ""
        tap = self.taps.setdefault(index, AnswerTap())
        return tap.feed(args if isinstance(args, str) else json.dumps(args))


class PydanticAIEngine(Engine):
    name = "pydantic-ai"
    description = "PydanticAI: typed agent, search_docs tool, retry-on-bad-citation validator"

    def __init__(self, rt: Runtime, model: Any = None) -> None:
        super().__init__(rt, model)
        self.model = model or pydantic_ai_model(self.settings.chat, self.settings)
        self.agent = _build_agent(
            self.model, self.rt.guardrails, self.settings.output_retries, self.output_type()
        )
        self.structurer: Agent[None, Answer] = Agent(
            self.model,
            output_type=self.structurer_output_type(),
            instructions=system_prompt(self.rt.guardrails),
            retries={"output": 1},
        )

    def output_type(self) -> Any:
        """The main agent's output type (the agent that has the search_docs tool). See the
        module docstring for why it is `[ToolOutput(Answer), str]`; a subclass can return
        `NativeOutput(Answer)`, `PromptedOutput(Answer)` or another mix to compare modes.
        Keep `str` in the mix to leave the prose path (`_structure()`) reachable."""
        return [ToolOutput(Answer), str]

    def structurer_output_type(self) -> Any:
        """The tool-free structuring agent's output type. No tools are in its requests, so
        with `NativeOutput` Ollama enforces the Answer schema on the response."""
        return NativeOutput(Answer)

    def _structure(self, run: RunState, draft: str) -> Iterator[tuple[str, Any]]:
        """Turn a prose draft into an Answer grounded in the retrieved chunks, with the same
        bounded citation retry as the main agent. The structured answer streams too: with
        `NativeOutput` it arrives as one text part of JSON, which the tap reads."""
        problems: list[str] = []
        answer: Answer | None = None
        for attempt in range(self.settings.output_retries + 1):
            yield "step", run.step("structure_answer")
            if attempt:
                run.usage.retries += 1
            feedback = f"\n\n{retry_feedback(problems)}" if problems else ""
            prompt = (
                f"{format_context(run.retrieved)}\n\nQuestion: {run.clean_question}\n\n"
                f"Draft answer:\n{draft}\n\nReturn the final answer, citing the ids of "
                f"the documents above that support it.{feedback}"
            )
            parts, out = _Parts(), None
            try:
                for event in drive(_events(self.structurer, prompt)):
                    if isinstance(event, AgentRunResultEvent):
                        out = event.result
                    elif text := parts.feed(event):
                        yield run.token(text)
            except UnexpectedModelBehavior as exc:
                problems = [str(exc)]
                continue
            run.usage.llm_calls += out.usage.requests
            run.usage.add_tokens(
                out.usage.input_tokens, out.usage.output_tokens, calls=out.usage.requests
            )
            _note_prompts(run, out.all_messages())
            answer = out.output
            problems = citation_problems(answer, run.retrieved)
            if not problems:
                break
        if answer is None:
            yield "result", run.schema_failure(problems)
            return
        yield "result", run.finish(answer)

    def stream(self, question: str) -> Iterator[tuple[str, Any]]:
        run = RunState(self.name, question, self.rt.guardrails)
        # Input guard first, before the agent runs: it decides run.clean_question, the redacted
        # text that both retrieval and the model see (see the module docstring for why this is
        # not a capability hook). A blocked input never starts the agent, so zero LLM calls.
        decision = run.guard_input()
        if decision.blocked:
            yield "result", run.blocked(decision.message)
            return

        deps = Deps(rt=self.rt, run=run, max_query_chars=self.settings.max_question_chars)
        usage = RunUsage()
        limits = UsageLimits(request_limit=_REQUEST_LIMIT, tool_calls_limit=_TOOL_CALLS_LIMIT)

        with translate_errors(self.settings):
            yield "step", run.step("agent_run")
            parts, result = _Parts(), None
            try:
                events = _events(
                    self.agent, run.clean_question, deps=deps, usage=usage, usage_limits=limits
                )
                for event in drive(events):
                    if isinstance(event, FunctionToolCallEvent):
                        yield "step", event.part.tool_name
                    elif isinstance(event, AgentRunResultEvent):
                        result = event.result
                    elif text := parts.feed(event):
                        yield run.token(text)
            except UsageLimitExceeded as exc:
                run.usage.llm_calls = usage.requests
                run.usage.add_tokens(usage.input_tokens, usage.output_tokens, calls=usage.requests)
                yield "result", run.failed(f"usage limit exceeded: {exc}")
                return
            except UnexpectedModelBehavior as exc:
                run.usage.llm_calls = usage.requests
                run.usage.add_tokens(usage.input_tokens, usage.output_tokens, calls=usage.requests)
                if deps.last_valid is not None:
                    # Schema-valid but the model never fixed it (or never searched): let the
                    # output guard have the final say, same as every other engine.
                    yield "result", run.finish(deps.last_valid)
                    return
                if not run.retrieved:
                    # The model kept answering without searching; search on its behalf and
                    # let the tool-free structuring agent answer from the excerpts.
                    yield "step", run.step("fallback_search")
                    run.set_retrieved(self.rt.retriever.search(run.clean_question))
                if run.retrieved:
                    yield from self._structure(run, "(no draft: answer from the excerpts)")
                    return
                yield "result", run.schema_failure([str(exc)])
                return
        if result is None:
            raise RuntimeError("pydantic-ai run finished without a result")

        run.usage.llm_calls = result.usage.requests
        run.usage.add_tokens(
            result.usage.input_tokens, result.usage.output_tokens, calls=result.usage.requests
        )
        _note_prompts(run, result.all_messages())
        if isinstance(result.output, str):
            with translate_errors(self.settings):
                yield from self._structure(run, result.output)
            return
        yield "result", run.finish(result.output)

    def answer(self, question: str) -> EngineResult:
        return drain(self.stream(question))
