"""`lc-agent` engine: LangChain 1.x `create_agent` with tool-calling and middleware.

The retrieval tool and the guardrail middleware both need the `RunState` for the
question being answered right now, so the agent graph is rebuilt on every `answer()`
call instead of once in `__init__`. `create_agent` compiles a small graph; rebuilding
it per call is cheap next to a model round trip.
"""

from __future__ import annotations

from typing import Any

from langchain.agents import create_agent
from langchain.agents.middleware import (
    AgentMiddleware,
    ModelCallLimitMiddleware,
    PIIMiddleware,
    ToolCallLimitMiddleware,
    hook_config,
)
from langchain.agents.middleware.model_call_limit import ModelCallLimitExceededError
from langchain.agents.structured_output import ToolStrategy
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage

from ..citations import citation_problems
from ..guardrails import checks
from ..guardrails.policy import REFUSAL_BLOCKED, Guardrails
from ..llm import (
    langchain_chat_model,
    thinking_from_langchain,
    translate_errors,
    usage_from_langchain,
)
from ..schemas import Answer, EngineResult, RetrievedChunk
from .base import Engine
from .common import RunState, format_context, retry_feedback, system_prompt

# ChatOllama accepts create_agent's tool_choice="any" but ignores it (bind_tools does not
# support tool_choice on Ollama), so the usual "force a tool call" mechanism is a no-op.
# Spelling the final step out in the system prompt is what actually gets the model to
# call the structured-output tool instead of answering in plain text.
FINAL_STEP_HINT = (
    "\n\nUse the search_docs tool to gather documentation before you answer. Once you "
    "have enough to answer, or are sure the documents do not cover the question, you "
    "MUST call the Answer tool exactly once with your final structured answer instead "
    "of replying in plain text."
)

# Same budget as the pydantic-ai engine's UsageLimits, per agent invocation. create_agent
# compiles its graph with a recursion limit of 9,999, so without these a small model stuck
# calling search_docs would run for thousands of rounds before anything stopped it. Past
# the tool limit the tool answers with an error message; past the model limit the run fails.
_REQUEST_LIMIT = 12
_TOOL_CALLS_LIMIT = 6


def _merge_retrieved(
    existing: list[RetrievedChunk], new: list[RetrievedChunk]
) -> list[RetrievedChunk]:
    """Union of two retrieved-chunk lists, deduped by chunk id, existing chunks first."""
    seen = {r.chunk.id for r in existing}
    merged = list(existing)
    for r in new:
        if r.chunk.id not in seen:
            seen.add(r.chunk.id)
            merged.append(r)
    return merged


def _message_text(message: BaseMessage) -> str:
    """Content plus any tool-call arguments, so a canary hidden inside a structured
    Answer tool call is caught just as reliably as one written in plain text."""
    parts = [message.content if isinstance(message.content, str) else str(message.content)]
    for call in getattr(message, "tool_calls", None) or []:
        parts.append(str(call.get("args", "")))
    return " ".join(parts)


class GuardrailMiddleware(AgentMiddleware):
    """Runs the shared guardrails as native `create_agent` hooks.

    `before_agent` runs the input guard (length, shape, injection, topic scope) before
    the model is ever called, jumping straight to `end` on a block so a bad question
    costs zero LLM calls. `after_model` scans every model turn for the system-prompt
    canary. `wrap_model_call` counts LLM calls and tokens. Verdicts land on the shared
    `RunState` for this run so they show up in the final `EngineResult`.
    """

    def __init__(self, run: RunState, guardrails: Guardrails) -> None:
        super().__init__()
        self._run = run
        self._guardrails = guardrails
        self._input_checked = False
        self.blocked_message: str | None = None

    @hook_config(can_jump_to=["end"])
    def before_agent(self, state: Any, runtime: Any) -> dict[str, Any] | None:
        # A citation retry re-invokes the agent from scratch, so before_agent fires again.
        # The input itself did not change, so only run the check once per question.
        if self._input_checked:
            return None
        self._input_checked = True
        decision = self._run.guard_input()
        if not decision.blocked:
            return self._redacted_question(state)
        self.blocked_message = decision.message
        return {"jump_to": "end", "messages": [AIMessage(content=decision.message)]}

    def _redacted_question(self, state: Any) -> dict[str, Any] | None:
        # The shared guard has already redacted the question (API keys, email, cards and phone
        # numbers). Swap the user's message for that text: the add_messages reducer replaces a
        # message that has the same id, so the model never sees the raw one. The built-in
        # PIIMiddlewares run later, in before_model, so they only ever see the redacted text.
        clean = self._run.clean_question
        first = next((m for m in state["messages"] if isinstance(m, HumanMessage)), None)
        if first is None or clean == first.content:
            return None
        return {"messages": [HumanMessage(content=clean, id=first.id)]}

    @hook_config(can_jump_to=["end"])
    def after_model(self, state: Any, runtime: Any) -> dict[str, Any] | None:
        # The model's own turn, not messages[-1]: for a structured Answer, create_agent appends
        # a synthetic ToolMessage after the AIMessage that carries the tool call.
        last_ai = next((m for m in reversed(state["messages"]) if isinstance(m, AIMessage)), None)
        if last_ai is None:
            return None
        verdict = checks.check_canary(_message_text(last_ai), self._guardrails.canary)
        self._run.verdicts.append(verdict)
        if verdict.status != "block":
            return None
        self.blocked_message = REFUSAL_BLOCKED
        return {"jump_to": "end", "messages": [AIMessage(content=REFUSAL_BLOCKED)]}

    def wrap_model_call(self, request: Any, handler: Any) -> Any:
        return self._count(handler(request))

    async def awrap_model_call(self, request: Any, handler: Any) -> Any:
        # create_agent has no sync fallback for wrap hooks: without this twin, `ainvoke` and
        # `astream` on the agent raise NotImplementedError.
        return self._count(await handler(request))

    def _count(self, response: Any) -> Any:
        self._run.usage.llm_calls += 1
        for msg in response.result:
            if isinstance(msg, AIMessage):
                inp, out = usage_from_langchain(msg)
                self._run.usage.add_tokens(inp, out)
                self._run.note_thinking(thinking_from_langchain(msg))
        return response


class LCAgentEngine(Engine):
    name = "lc-agent"
    description = "LangChain 1.x create_agent with a retrieval tool and middleware"
    # Whether the agent reaches the corpus through the index: the `search_docs` tool, its call
    # limit, and the engine's own search when the model answers without searching. A subclass
    # whose `extra_tools` reach the corpus another way (file tools over the checkouts, say)
    # sets this False and says in `final_step_hint()` which tools to use.
    search_index: bool = True

    def __init__(self, rt, model: Any = None) -> None:
        super().__init__(rt, model)
        self.model = model or langchain_chat_model(
            self.settings.chat, self.settings, reasoning=self.settings.reasoning
        )
        prompt = system_prompt(self.rt.guardrails, self.settings)
        self._system_prompt = prompt + self.final_step_hint()

    def _search_docs_tool(self, run: RunState, by: str = "model"):
        def search_docs(query: str) -> str:
            """Search the Slop Academy documentation corpus for chunks relevant to query."""
            run.usage.tool_calls += 1
            hits = self.rt.retriever.search(query)
            kept = run.set_retrieved(_merge_retrieved(run.retrieved, hits))
            run.record_tool_call("search_docs", {"query": query}, hits=len(kept), by=by)
            return format_context(kept)

        return search_docs

    def _build_agent(self, run: RunState, guard: GuardrailMiddleware):
        return create_agent(
            model=self.model,
            tools=[*self._index_tools(run), *self.extra_tools(run)],
            system_prompt=self._system_prompt,
            middleware=[
                # LangChain's own PII layer, kept alongside the shared guard. before_agent
                # runs before any before_model, so these see the already-redacted question.
                PIIMiddleware("email", strategy="redact", apply_to_input=True),
                PIIMiddleware("credit_card", strategy="redact", apply_to_input=True),
                guard,
                *self.extra_middleware(run),
                *self._index_limits(),
                ModelCallLimitMiddleware(run_limit=_REQUEST_LIMIT, exit_behavior="error"),
            ],
            response_format=self.response_format(),
        )

    def _index_tools(self, run: RunState) -> list[Any]:
        return [self._search_docs_tool(run)] if self.search_index else []

    def _index_limits(self) -> list[AgentMiddleware]:
        if not self.search_index:
            return []
        return [ToolCallLimitMiddleware(tool_name="search_docs", run_limit=_TOOL_CALLS_LIMIT)]

    def final_step_hint(self) -> str:
        """The end of the system prompt: which tools gather the documents, and that the final
        answer goes through the Answer tool. Small local models follow tool names spelled out
        here far more reliably than a tool's description alone. `FINAL_STEP_HINT` by default."""
        return FINAL_STEP_HINT

    def fallback_search(self, run: RunState) -> None:
        """Gather context on the model's behalf when a turn ended with no answer and nothing
        retrieved: `search_docs` with the question, logged as the engine's call. Nothing with
        the index off; a subclass with other tools can search them instead."""
        if self.search_index:
            run.step("fallback_search")
            self._search_docs_tool(run, by="engine")(run.clean_question)

    def no_answer_problem(self, run: RunState) -> str:
        """What the retry tells the model when a turn ended with no Answer and nothing to
        structure one from. A subclass whose tools the model skipped can say which to call."""
        return "the agent finished without calling the Answer tool"

    def extra_tools(self, run: RunState) -> list[Any]:
        """Tools a subclass gives the agent next to `search_docs` (or in its place, with
        `search_index` off): plain functions with type hints and a docstring (the model sees
        the docstring as the tool's description), or LangChain tools. Called once per
        question with that question's `RunState`, so a tool can count itself in
        `run.usage.tool_calls` and log its calls with `run.record_tool_call()`, the way
        `search_docs` does. The call limit below covers
        `search_docs` only; a new tool needs its own `ToolCallLimitMiddleware` (from
        `extra_middleware`) if a looping model must not run it unbounded. None by default."""
        return []

    def extra_middleware(self, run: RunState) -> list[AgentMiddleware]:
        """Middleware a subclass adds to the agent, for example LangChain's
        `SummarizationMiddleware` or a hook that trims old tool results to keep the
        conversation inside the context window. Called once per question with that
        question's `RunState`; the list sits after the guardrail middleware and before the
        call limits. The guardrail middleware counts the agent's own model calls; a call a
        middleware makes to a model by itself is not counted unless it adds to
        `run.usage`. None by default."""
        return []

    def response_format(self) -> Any:
        """How `create_agent` asks for the final Answer. `ToolStrategy` adds an Answer tool
        the model must call; `ProviderStrategy` (from langchain.agents.structured_output)
        uses the provider's native structured output instead. A subclass can switch."""
        return ToolStrategy(Answer)

    def _structure_prose(self, run: RunState, messages: list[BaseMessage]) -> Answer | None:
        """The agent answered in prose instead of calling the Answer tool. Small local models
        often do, and Ollama cannot force a tool call, so one schema-constrained call turns
        the draft into an Answer. It still goes through the same citation checks."""
        # `.text` rather than `.content`: providers that answer in content blocks (a list)
        # would otherwise put the list's repr into the prompt.
        draft = next(
            (m.text for m in reversed(messages) if isinstance(m, AIMessage) and m.text),
            "",
        )
        if not draft:
            return None
        run.step("structure_answer")
        structurer = self.model.with_structured_output(
            Answer, method="json_schema", include_raw=True
        )
        out = structurer.invoke(
            [
                SystemMessage(content=self._system_prompt),
                HumanMessage(
                    content=f"{format_context(run.retrieved)}\n\nQuestion: {run.clean_question}"
                    f"\n\nDraft answer:\n{draft}\n\nReturn the final answer as the Answer "
                    "object, citing the ids of the documents above that support it."
                ),
            ]
        )
        run.usage.llm_calls += 1
        run.usage.add_tokens(*usage_from_langchain(out.get("raw")))
        run.note_thinking(thinking_from_langchain(out.get("raw")))
        return out.get("parsed")

    def answer(self, question: str) -> EngineResult:
        run = RunState(self.name, question, self.rt.guardrails)
        guard = GuardrailMiddleware(run, self.rt.guardrails)
        agent = self._build_agent(run, guard)

        # The agent's input is recorded on the trace spans before any middleware runs, so it
        # gets the PII-redacted text (the same text the input guard settles on); the guard in
        # before_agent still checks the original question.
        messages: list[BaseMessage] = [HumanMessage(content=checks.redact_pii(question)[0])]
        structured: Answer | None = None
        # The last schema-valid answer, kept even when a later retry comes back malformed.
        last_valid: Answer | None = None
        problems: list[str] = []
        with translate_errors(self.settings):
            for attempt in range(self.settings.output_retries + 1):
                if attempt:
                    run.usage.retries += 1
                try:
                    result = agent.invoke({"messages": messages})
                except ModelCallLimitExceededError as exc:
                    if last_valid is not None:
                        # A retry ran out of model calls; the earlier answer still stands.
                        return run.finish(last_valid)
                    return run.failed(f"usage limit exceeded: {exc}")
                if guard.blocked_message is not None:
                    return run.blocked(guard.blocked_message)
                run.step("agent_turn" if attempt == 0 else "agent_turn_retry")
                structured = result.get("structured_response")
                if structured is None and not run.retrieved:
                    # The model answered without searching at all (common with small local
                    # models); search on its behalf so the structuring step has context.
                    self.fallback_search(run)
                if structured is None and run.retrieved:
                    structured = self._structure_prose(run, result["messages"])
                if structured is None:
                    problems = [self.no_answer_problem(run)]
                else:
                    last_valid = structured
                    problems = citation_problems(structured, run.retrieved)
                if not problems:
                    return run.finish(structured)
                messages = [*result["messages"], HumanMessage(content=retry_feedback(problems))]
        if last_valid is not None:
            # Schema-valid but still badly cited: the output guard removes bad quotes with a
            # warning and refuses only for unknown or missing citations.
            return run.finish(last_valid)
        return run.schema_failure(problems)
