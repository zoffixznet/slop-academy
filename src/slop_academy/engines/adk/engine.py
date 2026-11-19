"""`adk` engine: a Google ADK Agent with a search tool, run through a 2.x graph Workflow.

Guardrails are wired through ADK's native callback hooks (before_model_callback,
before_tool_callback, after_model_callback) rather than bolted on around the framework, so
the callback mechanism is genuinely exercised, not just the graph.
"""

from __future__ import annotations

import asyncio
from collections import deque
from typing import TYPE_CHECKING, Any

from google.adk import Runner
from google.adk.agents.invocation_context import LlmCallsLimitExceededError
from google.adk.agents.run_config import RunConfig
from google.adk.apps import App
from google.adk.sessions import InMemorySessionService
from google.genai import types

from ...guardrails import checks
from ...llm import Sampling, adk_model, quiet_litellm, translate_errors
from ...schemas import EngineResult
from ..base import Engine
from ..common import RunState
from .agent import build_agent, build_workflow

if TYPE_CHECKING:
    from ...runtime import Runtime

APP_NAME = "slop_academy"
_USER = "study"

# Same request budget as the pydantic-ai engine's UsageLimits. ADK's own default allows 500
# model calls per run, which at local-model speeds looks like a hang, not a failure.
_REQUEST_LIMIT = 12

# How many user turns the bare Agent's input guard blocked are remembered, so they can be
# withheld when a later turn in the same session replays them as history.
_BLOCKED_TURNS_KEPT = 256


class ADKEngine(Engine):
    name = "adk"
    description = "Google ADK: an Agent with a search tool inside a 2.x graph Workflow"

    def __init__(self, rt: Runtime, model: Any = None) -> None:
        super().__init__(rt, model)
        llm = model or adk_model(
            self.settings.chat,
            self.settings,
            reasoning=self.settings.reasoning,
            sampling=Sampling.from_settings(self.settings),
        )
        self._uses_litellm = model is None and not isinstance(llm, str)

        # Per-run state, read and written by the Agent's callbacks and the Workflow's node
        # closures (agent.py). Reset at the top of every answer() call. This engine answers
        # one question at a time, the same assumption every other engine here makes.
        self.run: RunState | None = None
        self.final: EngineResult | None = None
        self.input_guard_ran = False
        # The ADK invocation (one user turn) whose question was checked, and whether the bare
        # Agent began that run itself (no Workflow): before_model_callback begins a new run
        # for every invocation it has not seen, so each user turn is guarded.
        self.guard_invocation: str | None = None
        self.bare_agent = False
        # User turns the bare Agent's input guard blocked. Not reset per run: the session
        # keeps those turns and replays them as history on the next turn.
        self.blocked_turns: deque[str] = deque(maxlen=_BLOCKED_TURNS_KEPT)
        self.canary_leak = False
        self.stream_text = ""  # text of the model call being streamed so far (SSE only)
        self.model_error: str | None = None  # error_code of the last model response, if any
        # True while answer() drives the graph: answer() has already begun the run with the
        # original question, and the graph only ever sees the redacted one.
        self.answering = False

        self.agent = build_agent(self, llm)
        self.workflow = build_workflow(self, self.agent)
        # An App is the container ADK's Runner is built around (passing node= wraps one
        # internally); plugins, context caching and compaction would be configured on it.
        self.app = App(name=APP_NAME, root_agent=self.workflow)
        self.session_service = InMemorySessionService()
        self.runner = Runner(app=self.app, session_service=self.session_service)

    def begin(self, question: str) -> None:
        """Reset per-run state. Called by answer(), by the workflow's first node when the
        graph is driven directly (for example by `adk web`), and by the agent's
        before_model_callback when the bare Agent runs without the workflow."""
        self.run = RunState(self.name, question, self.rt.guardrails)
        self.final = None
        self.input_guard_ran = False
        self.guard_invocation = None
        self.bare_agent = False
        self.canary_leak = False
        self.stream_text = ""
        self.model_error = None

    def final_parts(self, result: EngineResult | None) -> list[types.Part]:
        """Extension point: the parts of the message the workflow ends with.

        `answer()` reads the run's outcome from `self.final`, so these parts only matter when
        something else drives the workflow and sees nothing but its events: `adk web`, or an
        A2A server built around `self.workflow`, whose client gets these parts as the task's
        result. The default is the answer text alone (or the error, when there is no answer);
        citations, the retrieved chunks and the guard verdicts stay behind. Override it to
        send them along, for example as a JSON data part next to the text.
        """
        text = (result.answer.answer if result and result.answer else None) or (
            result.error if result else "no result"
        )
        return [types.Part(text=text)]

    def answer(self, question: str) -> EngineResult:
        self.begin(question)
        if self._uses_litellm:
            quiet_litellm()

        # The runner's input is recorded on the trace spans, so it gets the PII-redacted text
        # (the same text the input guard settles on); the guard node checks the original.
        self.answering = True
        try:
            with translate_errors(self.settings):
                try:
                    asyncio.run(self._drive(checks.redact_pii(question)[0]))
                except LlmCallsLimitExceededError as exc:
                    self.final = self.run.failed(f"usage limit exceeded: {exc}")
        finally:
            self.answering = False

        if self.final is None:
            raise RuntimeError("adk workflow finished without producing a result")
        return self.final

    async def _drive(self, question: str) -> None:
        session = await self.session_service.create_session(app_name=APP_NAME, user_id=_USER)
        message = types.Content(role="user", parts=[types.Part(text=question)])
        try:
            async for _event in self.runner.run_async(
                user_id=_USER,
                session_id=session.id,
                new_message=message,
                run_config=RunConfig(max_llm_calls=_REQUEST_LIMIT),
            ):
                pass  # the run's outcome is collected on self.final by the workflow's nodes
        finally:
            # Every question is its own session, and InMemorySessionService keeps each one
            # (with all its events) for the life of the process. An eval run answers every
            # case through one engine, so drop the session once the run is over.
            await self.session_service.delete_session(
                app_name=APP_NAME, user_id=_USER, session_id=session.id
            )
