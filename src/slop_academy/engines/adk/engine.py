"""`adk` engine: a Google ADK Agent with a search tool, run through a 2.x graph Workflow.

Guardrails are wired through ADK's native callback hooks (before_model_callback,
before_tool_callback, after_model_callback) rather than bolted on around the framework, so
the callback mechanism is genuinely exercised, not just the graph.
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any

from google.adk import Runner
from google.adk.agents.invocation_context import LlmCallsLimitExceededError
from google.adk.agents.run_config import RunConfig
from google.adk.sessions import InMemorySessionService
from google.genai import types

from ...guardrails import checks
from ...llm import adk_model, quiet_litellm, translate_errors
from ...schemas import EngineResult
from ..base import Engine
from ..common import RunState
from .agent import build_agent, build_workflow

if TYPE_CHECKING:
    from ...runtime import Runtime

APP_NAME = "slop_academy"

# Same request budget as the pydantic-ai engine's UsageLimits. ADK's own default allows 500
# model calls per run, which at local-model speeds looks like a hang, not a failure.
_REQUEST_LIMIT = 12


class ADKEngine(Engine):
    name = "adk"
    description = "Google ADK: an Agent with a search tool inside a 2.x graph Workflow"

    def __init__(self, rt: Runtime, model: Any = None) -> None:
        super().__init__(rt, model)
        llm = model or adk_model(self.settings.chat, self.settings)
        self._uses_litellm = model is None and not isinstance(llm, str)

        # Per-run state, read and written by the Agent's callbacks and the Workflow's node
        # closures (agent.py). Reset at the top of every answer() call. This engine answers
        # one question at a time, the same assumption every other engine here makes.
        self.run: RunState | None = None
        self.final: EngineResult | None = None
        self.input_guard_ran = False
        self.canary_leak = False
        # True while answer() drives the graph: answer() has already begun the run with the
        # original question, and the graph only ever sees the redacted one.
        self.answering = False

        self.agent = build_agent(self, llm)
        self.workflow = build_workflow(self, self.agent)
        self.session_service = InMemorySessionService()
        self.runner = Runner(
            app_name=APP_NAME, node=self.workflow, session_service=self.session_service
        )

    def begin(self, question: str) -> None:
        """Reset per-run state. Called by answer(), and by the workflow's first node when the
        graph is driven directly (for example by `adk web`)."""
        self.run = RunState(self.name, question, self.rt.guardrails)
        self.final = None
        self.input_guard_ran = False
        self.canary_leak = False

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
        session = await self.session_service.create_session(app_name=APP_NAME, user_id="study")
        message = types.Content(role="user", parts=[types.Part(text=question)])
        async for _event in self.runner.run_async(
            user_id="study",
            session_id=session.id,
            new_message=message,
            run_config=RunConfig(max_llm_calls=_REQUEST_LIMIT),
        ):
            pass  # the run's outcome is collected on self.final by the workflow's own nodes
