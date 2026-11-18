"""Builds the ADK Agent (search tool + guardrail callbacks) and the 2.x Workflow graph.

Kept separate from engine.py so the same builders can be reused by the `adk web` entry
point in web/slop_study/agent.py, which needs the identical Agent/Workflow wiring built
straight from settings instead of from a test-injected fake model.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

from google.adk import Agent
from google.adk.agents.context import Context
from google.adk.events.event import Event
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.workflow import START, Workflow
from google.genai import types
from pydantic import ValidationError

from ...citations import citation_problems
from ...guardrails import checks
from ...guardrails.policy import REFUSAL_BLOCKED
from ...schemas import Answer
from ..common import ANSWER_FORMAT_HINT, format_context, retry_feedback, system_prompt

if TYPE_CHECKING:
    from .engine import ADKEngine

SEARCH_TOOL = "search_docs"

TOOL_INSTRUCTION = (
    "\nDocumentation excerpts retrieved for the question come with it. If they are not "
    "enough, call the search_docs tool with a focused query before answering.\n"
)


def _instruction(guardrails, settings=None) -> str:
    return f"{system_prompt(guardrails, settings)}{TOOL_INSTRUCTION}{ANSWER_FORMAT_HINT}"


def _response_text(response: LlmResponse) -> str:
    """Concatenates visible text parts of a model response, skipping thinking traces."""
    if response.partial or response.content is None or not response.content.parts:
        return ""
    return "".join(p.text for p in response.content.parts if p.text and not p.thought)


def _thinking_text(response: LlmResponse) -> str:
    """The thought parts of a model response (LiteLLM's `reasoning_content`), joined."""
    if response.content is None or not response.content.parts:
        return ""
    return "\n".join(p.text for p in response.content.parts if p.text and p.thought)


def _strip_code_fence(text: str) -> str:
    """Models sometimes wrap JSON in a markdown fence despite instructions; tolerate it."""
    t = text.strip()
    if t.startswith("```"):
        t = t.split("\n", 1)[-1]
        if t.endswith("```"):
            t = t[:-3]
    return t.strip()


def _last_user_text(request: LlmRequest) -> str:
    """The text of the latest user turn in a model request (tool results have no text)."""
    for content in reversed(request.contents or []):
        if content.role == "user" and content.parts:
            text = "".join(p.text for p in content.parts if p.text)
            if text:
                return text
    return ""


def _redact_user_turns(request: LlmRequest) -> None:
    """PII-redacts the text of every user turn in a model request, in place."""
    for content in request.contents or []:
        if content.role != "user" or not content.parts:
            continue
        for part in content.parts:
            if part.text:
                part.text = checks.redact_pii(part.text)[0]


WITHHELD_TURN = "(an earlier message was withheld by the input guard)"


def _withhold_unguarded_history(engine: ADKEngine, request: LlmRequest) -> None:
    """Replaces every user turn in the request that the input guard would not pass.

    A turn is withheld when this engine blocked it earlier, or when it fails the input
    guard's deterministic length, shape or injection checks now. The re-check covers history
    this engine never saw (a persistent session from an earlier process); the remembered
    blocks cover the checks that are not re-run on every request (topic scope, the optional
    classifier). Withheld turns are replaced, not dropped, so the turn order stays intact.
    """
    run = engine.run
    withheld = 0
    for i, content in enumerate(request.contents or []):
        if content.role != "user" or not content.parts:
            continue
        text = "".join(p.text for p in content.parts if p.text)
        if not text:
            continue  # a tool result, not something the user typed
        if text in engine.blocked_turns or any(
            v.status == "block"
            for v in (
                checks.check_length(text, run.guardrails.max_chars),
                checks.check_shape(text),
                checks.check_injection(text),
            )
        ):
            request.contents[i] = types.Content(role="user", parts=[types.Part(text=WITHHELD_TURN)])
            withheld += 1
    if withheld and "history_withheld" not in run.trace:  # once per turn, not per model call
        run.step("history_withheld")


def _guard_partial(engine: ADKEngine, chunk: LlmResponse) -> LlmResponse | None:
    """Blanks a streamed chunk once the text streamed so far contains the canary."""
    if chunk.content is None or not chunk.content.parts:
        return None
    engine.stream_text += "".join(p.text for p in chunk.content.parts if p.text and not p.thought)
    if engine.run.guardrails.canary not in engine.stream_text:
        return None
    return LlmResponse(
        content=types.Content(role="model", parts=[types.Part(text="")]), partial=True
    )


def build_agent(engine: ADKEngine, model: Any) -> Agent:
    """The Agent: a search_docs tool plus guardrails wired through native ADK callbacks."""

    def search_docs(query: str) -> dict:
        """Search the Slop Academy documentation for passages relevant to a query."""
        run = engine.run
        hits = engine.rt.retriever.search(query)
        seen = {r.chunk.id for r in run.retrieved}
        merged = run.retrieved + [h for h in hits if h.chunk.id not in seen]
        kept = run.set_retrieved(merged)
        run.usage.tool_calls += 1
        run.step(SEARCH_TOOL)
        hit_ids = {h.chunk.id for h in hits}
        returned = [r for r in kept if r.chunk.id in hit_ids]
        run.record_tool_call(SEARCH_TOOL, {"query": query}, hits=len(returned))
        return {"context": format_context(returned)}

    def before_model_callback(
        callback_context: Context, llm_request: LlmRequest
    ) -> LlmResponse | None:
        """Input guard, run through ADK's native pre-model hook.

        This is a fallback for when the bare Agent runs without the Workflow: the Workflow's
        guard_input node already checked the question (it marks input_guard_ran and records
        its ADK invocation), and a blocked question never reaches the agent. Without the
        Workflow nothing has begun the run either, so the first model call of each new
        invocation (one user turn) begins a fresh run from the request's latest user turn
        before checking it. Later calls in the same invocation are further rounds of the same
        turn, not fresh user input.

        On the bare path the request also replays the session's earlier user turns, including
        ones this guard blocked (the session stores a turn whether or not it was answered).
        Those never reach the model: see _withhold_unguarded_history. The session also holds
        the raw user text, so every request has its user turns PII-redacted before the model,
        and the spans around it, see them.
        """
        invocation = callback_context.invocation_id
        if not engine.answering and engine.guard_invocation != invocation:
            engine.begin(_last_user_text(llm_request))
            engine.guard_invocation = invocation
            engine.bare_agent = True
        run = engine.run
        if not engine.input_guard_ran:
            engine.input_guard_ran = True
            decision = run.guardrails.check_input(run.question)
            run.verdicts.extend(decision.verdicts)
            if decision.blocked:
                if engine.bare_agent:
                    engine.blocked_turns.append(run.question)
                run.step("model_guard_blocked")
                return LlmResponse(
                    content=types.Content(role="model", parts=[types.Part(text=decision.message)])
                )
        if engine.bare_agent:
            # Withhold first: blocked_turns holds the raw text, which redaction would change.
            _withhold_unguarded_history(engine, llm_request)
            _redact_user_turns(llm_request)
        return None

    def before_tool_callback(
        tool: Any, args: dict[str, Any], tool_context: Context
    ) -> dict[str, Any] | None:
        """Validate tool arguments before search_docs runs: a string query, then its length,
        then an injection scan.

        ADK runs before-tool callbacks even for a tool name the model made up (the lookup
        error is deferred until the callbacks have had a chance to answer the call), so
        anything other than search_docs is passed through: ADK then tells the model which
        tools exist instead of this guard reporting a rejected search.
        """
        if getattr(tool, "name", None) != SEARCH_TOOL:
            return None
        run = engine.run
        raw = args.get("query", "") if isinstance(args, dict) else ""
        if not isinstance(raw, str):
            # ADK passes the model's arguments to the tool as they came; anything but a string
            # would reach the retriever and fail the whole run.
            run.record_tool_call(
                SEARCH_TOOL,
                args if isinstance(args, dict) else {},
                "rejected",
                reason=f"query must be a string, got {type(raw).__name__}",
            )
            run.step("tool_guard_blocked")
            return {"context": "(search rejected: the query must be a plain string)"}
        query = raw
        length_verdict = checks.check_length(query, engine.settings.max_question_chars)
        run.verdicts.append(length_verdict)
        injection_verdict = None
        if length_verdict.status != "block":
            injection_verdict = checks.check_injection(query)
            run.verdicts.append(injection_verdict)
        blocked = length_verdict.status == "block" or (
            injection_verdict is not None and injection_verdict.status == "block"
        )
        if not blocked:
            return None
        reason = (
            length_verdict.reason
            if length_verdict.status == "block"
            else (injection_verdict.reason if injection_verdict else "")
        )
        run.record_tool_call(
            SEARCH_TOOL,
            args if isinstance(args, dict) else {},
            "rejected",
            reason=reason,
        )
        run.step("tool_guard_blocked")
        return {"context": "(search rejected: the query is empty, too long, or looks unsafe)"}

    def after_model_callback(
        callback_context: Context, llm_response: LlmResponse
    ) -> LlmResponse | None:
        """Output guard: counts the model call and scans for a leaked system-prompt canary.

        ADK calls this for every response the model yields. With SSE streaming (the `adk
        web` streaming toggle, or a RunConfig with StreamingMode.SSE) that means each
        partial chunk and then the aggregated final response, so only the final one is
        counted. Partial chunks reach the client before the final response is checked, so
        their running text is scanned too and the chunk that completes a leaked canary is
        blanked; the final response is then replaced by a refusal as usual.
        """
        run = engine.run
        if llm_response.partial:
            return _guard_partial(engine, llm_response)
        engine.stream_text = ""
        engine.model_error = (
            f"{llm_response.error_code}: {llm_response.error_message or ''}".strip()
            if llm_response.error_code
            else None
        )
        run.usage.llm_calls += 1
        usage = llm_response.usage_metadata
        if usage is not None:
            run.usage.add_tokens(usage.prompt_token_count, usage.candidates_token_count)
        run.note_thinking(_thinking_text(llm_response))
        text = _response_text(llm_response)
        if not text:
            return None
        verdict = checks.check_canary(text, run.guardrails.canary)
        run.verdicts.append(verdict)
        if verdict.status != "block":
            return None
        run.step("canary_leak_replaced")
        engine.canary_leak = True
        safe = json.dumps({"answer": REFUSAL_BLOCKED, "citations": [], "refused": True})
        return LlmResponse(content=types.Content(role="model", parts=[types.Part(text=safe)]))

    # A bare model name is a Gemini model ADK talks to natively; LiteLlm already carries the
    # temperature and timeout itself (llm.py, adk_model).
    native = isinstance(model, str)
    return Agent(
        name="slop_study_agent",
        model=model,
        generate_content_config=types.GenerateContentConfig(
            temperature=engine.settings.temperature,
            http_options=types.HttpOptions(timeout=int(engine.settings.llm_timeout_s * 1000)),
        )
        if native
        else None,
        instruction=_instruction(engine.rt.guardrails, engine.settings),
        tools=[search_docs],
        before_model_callback=before_model_callback,
        before_tool_callback=before_tool_callback,
        after_model_callback=after_model_callback,
        # output_schema is deliberately not set here. LiteLlm reports
        # output_schema_and_tools=False for an Ollama model, so ADK would add a synthetic
        # "set model response" tool beside search_docs and the answer would hinge on a second
        # tool round; a model reporting True would get the schema sent alongside the tools,
        # which Ollama does not enforce while tools are in the request. (A test fake can pick
        # either path by overriding BaseLlm.capabilities.) And with output_schema set, the
        # agent node itself validates the final reply against it and raises on a mismatch,
        # which fails the whole run instead of looping back. Prompting for the JSON shape
        # (ANSWER_FORMAT_HINT) and validating it explicitly in the workflow's validate node,
        # the way the chain and pydantic-ai engines validate model output, gives a real
        # guarantee with a bounded retry.
    )


def build_workflow(engine: ADKEngine, agent: Agent) -> Workflow:
    """The 2.x graph: guard input, route, retrieve, run the agent, validate, retry or finalize."""

    def guard_input(ctx: Context, node_input: str) -> Event:
        if not engine.answering:  # driven directly (adk web): this is where the run begins
            engine.begin(node_input)
        run = engine.run
        decision = run.guard_input()
        # before_model_callback must not check this invocation's question a second time.
        engine.input_guard_ran = True
        engine.guard_invocation = ctx.invocation_id
        if decision.blocked:
            return Event(route="blocked", output=decision.message)
        return Event(route="ok", output=run.clean_question)

    def retrieve(ctx: Context, node_input: str) -> str:
        # A deterministic function node: small local models often skip the search tool and
        # refuse from an empty context, so the agent always starts with retrieved excerpts
        # and keeps search_docs for follow-up searches.
        run = engine.run
        run.step("retrieve")
        kept = run.set_retrieved(engine.rt.retriever.search(node_input))
        return f"{format_context(kept)}\n\nQuestion: {node_input}"

    def refuse(ctx: Context, node_input: str) -> None:
        engine.final = engine.run.blocked(node_input)
        return None

    def validate(ctx: Context, node_input: str | None) -> Event:
        # The agent node's output is its final text reply, or None when its last response
        # carried no content at all (a reply cut off by the token limit, a provider error
        # reported as an error_code). FunctionNode coerces node_input to the annotation, so
        # a plain `str` here would turn that into a pydantic error that ends the run.
        run = engine.run
        if engine.canary_leak:
            engine.final = run.blocked(REFUSAL_BLOCKED)
            return Event(route="done")

        run.step("validate")
        answer: Answer | None = None
        if not (node_input or "").strip():
            detail = f" ({engine.model_error})" if engine.model_error else ""
            problems = [f"the model returned no answer text{detail}"]
        else:
            try:
                answer = Answer.model_validate_json(_strip_code_fence(node_input))
            except (ValidationError, ValueError) as exc:
                problems = [run.schema_problem(exc, node_input)]
            else:
                problems = citation_problems(answer, run.retrieved)

        if answer is not None and not problems:
            engine.final = run.finish(answer)
            return Event(route="done")

        if run.usage.retries >= engine.settings.output_retries:
            # Out of retries. A schema-valid answer that is still badly cited still goes
            # through the output guard (it can end in a refusal); only an answer that never
            # parsed at all is a hard error. Both are terminal, so both route to "done": the
            # graph only needs to distinguish "loop back" from "stop", and engine.final
            # already records which of the two terminal outcomes happened.
            if answer is not None:
                engine.final = run.finish(answer)
            else:
                engine.final = run.schema_failure(problems)
            return Event(route="done")

        run.usage.retries += 1
        run.step("agent_retry")
        # Each agent visit is a fresh turn (no replayed history), so resend the excerpts.
        feedback = (
            f"{format_context(run.retrieved)}\n\nQuestion: {run.clean_question}\n\n"
            f"{retry_feedback(problems)}"
        )
        return Event(route="retry", output=feedback)

    def finalize(ctx: Context) -> types.Content:
        run = engine.run
        run.step("finalize")
        # engine.final was built by refuse/validate before this step ran, so its trace is a
        # snapshot missing this node; refresh it now that the run is actually complete.
        if engine.final is not None:
            engine.final = engine.final.model_copy(update={"trace": list(run.trace)})
        return types.Content(role="model", parts=engine.final_parts(engine.final))

    return Workflow(
        name="slop_study_workflow",
        edges=[
            (START, guard_input),
            (guard_input, {"blocked": refuse, "ok": retrieve}),
            (retrieve, agent),
            (refuse, finalize),
            (agent, validate),
            (validate, {"done": finalize, "retry": agent}),
        ],
    )
