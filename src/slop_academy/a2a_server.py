"""The `adk` engine's guarded Workflow served as an Agent2Agent (A2A) agent.

`slop a2a` runs it with uvicorn. ADK's `to_a2a()` does the protocol work: the agent card
route, the JSON-RPC endpoint, the task store, and `A2aAgentExecutor`, which turns every ADK
event of a run into A2A status updates and ends the task with the last one as its artifact.
What this module adds on top:

- A hand-written agent card. The one `to_a2a()` builds from a Workflow lists the graph's
  nodes (`guard_input`, `retrieve`, `validate`) as skills, which tells a caller nothing it
  can act on.
- The run's whole `EngineResult` as a data part of the final message, next to the answer
  text, so a client can score citations and retrieval (`A2AStudyEngine.final_parts`).
  `send_result=False` serves the text alone, which is what the Workflow sends by default.
- One request at a time. Every A2A request gets its own ADK session, but the per-run state
  lives on the one shared `ADKEngine`, so two concurrent requests would overwrite each
  other's run. The executor holds a lock around each request.
- The same model-call cap `ADKEngine.answer()` uses; `to_a2a()`'s runner would otherwise use
  ADK's default of 500 calls per run.
- Only the final message leaves the server. Without the filter every ADK event becomes a
  status update, including the model's raw replies before `validate` has checked them and
  the search tool's call and response.
"""

from __future__ import annotations

import asyncio
import json
import os
from typing import TYPE_CHECKING, Any

from a2a.types import AgentCapabilities, AgentCard, AgentInterface, AgentSkill
from google.adk.a2a.converters.part_converter import (
    A2A_DATA_PART_END_TAG,
    A2A_DATA_PART_START_TAG,
    A2A_DATA_PART_TEXT_MIME_TYPE,
)
from google.adk.a2a.converters.request_converter import (
    convert_a2a_request_to_agent_run_request,
)
from google.adk.a2a.executor.a2a_agent_executor import A2aAgentExecutor
from google.adk.a2a.executor.config import (
    A2aAgentExecutorConfig,
    ExecuteInterceptor,
)
from google.adk.a2a.utils.agent_to_a2a import to_a2a
from google.genai import types

from .engines.adk.engine import _REQUEST_LIMIT, ADKEngine
from .llm import adk_model, quiet_litellm

if TYPE_CHECKING:
    from starlette.applications import Starlette

    from .runtime import Runtime
    from .schemas import EngineResult

# Metadata on the data part that carries the EngineResult, so a client can tell it apart
# from any other data part (ADK sends function calls and responses as data parts too).
RESULT_KIND_KEY = "slop_kind"
RESULT_KIND = "engine_result"
# The version of what the card promises (the skill and the result shape), not of the package.
CARD_VERSION = "1.0.0"

SKILL_EXAMPLES = [
    "How do I resume a LangGraph graph that paused on interrupt()?",
    "What does PydanticAI do when a structured output fails validation?",
    "How does a Google ADK Workflow route between nodes?",
]


class A2AStudyEngine(ADKEngine):
    """The `adk` engine whose final message also carries the run's EngineResult."""

    def __init__(self, rt: Runtime, model: Any = None, *, send_result: bool = True) -> None:
        super().__init__(rt, model)
        self.send_result = send_result

    def final_parts(self, result: EngineResult | None) -> list[types.Part]:
        parts = super().final_parts(result)
        if self.send_result and result is not None:
            parts.append(result_part(result))
        return parts


def result_part(result: EngineResult) -> types.Part:
    """A genai part that ADK's part converter turns into an A2A data part.

    A plain JSON text part would arrive as text the client has to recognise; an
    `inline_data` blob wrapped in ADK's data-part tags is converted to a real `data` part
    (`convert_genai_part_to_a2a_part`), with the metadata carried along.
    """
    payload = json.dumps(result.model_dump(mode="json")).encode()
    return types.Part(
        inline_data=types.Blob(
            mime_type=A2A_DATA_PART_TEXT_MIME_TYPE,
            data=A2A_DATA_PART_START_TAG + payload + A2A_DATA_PART_END_TAG,
        ),
        part_metadata={RESULT_KIND_KEY: RESULT_KIND},
    )


def agent_card(url: str, *, send_result: bool = True) -> AgentCard:
    output_modes = ["text/plain", "application/json"] if send_result else ["text/plain"]
    skill = AgentSkill(
        id="answer_from_docs",
        name="Answer AI-engineering questions from the documentation",
        description=(
            "Answers one question about LangGraph, LangChain, PydanticAI, Google ADK, "
            "retrieval, evals, guardrails or running local models, from an indexed copy of "
            "their documentation, with citations to the passages used. Refuses questions the "
            "documentation does not answer. Blocks prompt-injection attempts and over-long "
            "input, and redacts personal data before anything reaches the model. One "
            "question per message; earlier messages are not remembered."
            + (
                " The final message has the answer as text and the whole run (status, "
                "citations, retrieved passages with scores, guard verdicts, usage) as a "
                "JSON data part with metadata slop_kind=engine_result."
                if send_result
                else " The final message is the answer text alone."
            )
        ),
        tags=["documentation", "rag", "citations", "ai-engineering"],
        examples=SKILL_EXAMPLES,
        input_modes=["text/plain"],
        output_modes=output_modes,
    )
    return AgentCard(
        name="slop-academy-study",
        description=(
            "Study assistant for AI engineering: a guarded retrieval agent over framework "
            "documentation. It answers or refuses; it never acts outside its own index."
        ),
        version=CARD_VERSION,
        supported_interfaces=[
            AgentInterface(url=url, protocol_binding="JSONRPC", protocol_version="1.0")
        ],
        capabilities=AgentCapabilities(streaming=True, push_notifications=False),
        default_input_modes=["text/plain"],
        default_output_modes=output_modes,
        skills=[skill],
    )


def _capped_request(request, part_converter):
    run_request = convert_a2a_request_to_agent_run_request(request, part_converter)
    run_request.run_config.max_llm_calls = _REQUEST_LIMIT
    return run_request


async def _final_message_only(executor_context, a2a_event, adk_event):
    """Drop every converted event but the Workflow's last one (the finalize node's output).

    The status updates ADK sends while a run is in progress carry the model's raw replies,
    which `validate` has not checked yet (a retry's rejected draft among them), and the
    search tool's arguments and results. Returning None drops an event."""
    node = getattr(adk_event, "node_info", None)
    return a2a_event if getattr(node, "name", None) == "finalize" else None


class OneRunAtATime(A2aAgentExecutor):
    """An executor that runs one request at a time: the engine's run state is shared."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._lock = asyncio.Lock()

    async def execute(self, context, event_queue) -> None:
        async with self._lock:
            await super().execute(context, event_queue)


def build_app(
    rt: Runtime,
    *,
    host: str = "127.0.0.1",
    port: int = 8430,
    model: Any = None,
    send_result: bool = True,
    final_only: bool = True,
    serialize: bool = True,
) -> Starlette:
    """The Starlette app `slop a2a` serves. `model` lets tests inject a scripted ADK model.

    `final_only` and `serialize` exist so their absence can be measured: without them the
    client sees unvalidated intermediate text, and concurrent requests share one run."""
    # ADK warns that its A2A layer is experimental on every request it serves (the check
    # reads this variable at call time).
    os.environ.setdefault("ADK_SUPPRESS_A2A_EXPERIMENTAL_FEATURE_WARNINGS", "1")
    if model is None:
        model = adk_model(rt.settings.chat, rt.settings)
        if not isinstance(model, str):
            quiet_litellm()
    engine = A2AStudyEngine(rt, model=model, send_result=send_result)
    config = A2aAgentExecutorConfig(
        request_converter=_capped_request,
        execute_interceptors=[ExecuteInterceptor(after_event=_final_message_only)]
        if final_only
        else None,
    )
    executor_cls = OneRunAtATime if serialize else A2aAgentExecutor
    url = f"http://{host}:{port}"
    app = to_a2a(
        engine.workflow,
        host=host,
        port=port,
        agent_card=agent_card(url, send_result=send_result),
        agent_executor_factory=lambda runner: executor_cls(runner=runner, config=config),
    )
    app.state.engine = engine
    return app
