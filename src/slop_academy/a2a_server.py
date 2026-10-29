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
- Request checks in front of all of it. The agent answers questions with the user's index and
  model, so anything that can reach the port can use it:
  - Host check (Starlette's TrustedHostMiddleware): a web page can point its own domain at
    127.0.0.1 (DNS rebinding) and then talk to the agent as same-origin, but the browser still
    sends that domain as the Host header.
  - Origin check (`OriginAllowList`): an agent has no pages of its own, so a request that
    carries an Origin header came from a script on some other site. It is refused unless that
    origin is listed. Non-browser clients send no Origin and pass.
  - Bearer token (`BearerToken`): required on every route but the agent card when a token is
    configured, and a bind to anything but a loopback address refuses to start without one.
"""

from __future__ import annotations

import asyncio
import hmac
import ipaddress
import json
import os
from typing import TYPE_CHECKING, Any

from a2a.types import (
    AgentCapabilities,
    AgentCard,
    AgentInterface,
    AgentSkill,
    HTTPAuthSecurityScheme,
    SecurityRequirement,
    SecurityScheme,
    StringList,
)
from a2a.utils.constants import AGENT_CARD_WELL_KNOWN_PATH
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
from starlette.datastructures import Headers
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.responses import PlainTextResponse

from .engines.adk.engine import _REQUEST_LIMIT, ADKEngine
from .errors import ConfigError
from .llm import adk_model, quiet_litellm
from .logs import get_logger

if TYPE_CHECKING:
    from starlette.applications import Starlette
    from starlette.types import ASGIApp, Receive, Scope, Send

    from .runtime import Runtime
    from .schemas import EngineResult

# Metadata on the data part that carries the EngineResult, so a client can tell it apart
# from any other data part (ADK sends function calls and responses as data parts too).
RESULT_KIND_KEY = "slop_kind"
RESULT_KIND = "engine_result"
# The version of what the card promises (the skill and the result shape), not of the package.
CARD_VERSION = "1.0.0"

LOOPBACK_HOSTS = ("localhost", "127.0.0.1")
_WILDCARD_BINDS = {"", "0.0.0.0", "::", "[::]"}
# The card is how a caller learns that it needs a token, so it stays readable without one.
PUBLIC_PATHS = frozenset({AGENT_CARD_WELL_KNOWN_PATH})
BEARER_SCHEME = "bearer"

log = get_logger("a2a")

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


def agent_card(url: str, *, send_result: bool = True, needs_token: bool = False) -> AgentCard:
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
    security: dict[str, Any] = {}
    if needs_token:
        security = {
            "security_schemes": {
                BEARER_SCHEME: SecurityScheme(
                    http_auth_security_scheme=HTTPAuthSecurityScheme(
                        scheme="Bearer", description="Authorization: Bearer <SLOP_A2A_TOKEN>"
                    )
                )
            },
            "security_requirements": [SecurityRequirement(schemes={BEARER_SCHEME: StringList()})],
        }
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
        **security,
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


def is_loopback(host: str) -> bool:
    if host.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host.strip("[]")).is_loopback
    except ValueError:
        return False


def _split(value: str) -> list[str]:
    return [v.strip() for v in value.split(",") if v.strip()]


def allowed_hosts(host: str, extra: list[str]) -> list[str]:
    """Host header values the agent answers to: loopback, the bound host and any extras."""
    hosts = [*LOOPBACK_HOSTS]
    if host not in _WILDCARD_BINDS:
        hosts.append(host)
    hosts += extra
    return list(dict.fromkeys(h.lower() for h in hosts))


def _origin(value: str) -> str:
    return value.strip().rstrip("/").lower()


class OriginAllowList:
    """Refuse any request whose Origin header is present and not listed.

    Browsers attach Origin to cross-site `fetch()` calls, which is how a page on another site
    would drive a local agent. The A2A client, curl and other agents send none. A plain ASGI
    middleware, so the event stream is not buffered through an extra task."""

    def __init__(self, app: ASGIApp, origins: list[str]) -> None:
        self.app = app
        self.origins = frozenset(_origin(o) for o in origins)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http":
            origin = Headers(scope=scope).get("origin")
            if origin is not None and _origin(origin) not in self.origins:
                refusal = PlainTextResponse("cross-origin request refused", status_code=403)
                await refusal(scope, receive, send)
                return
        await self.app(scope, receive, send)


class BearerToken:
    """Require `Authorization: Bearer <token>` on every route except the agent card."""

    def __init__(self, app: ASGIApp, token: str) -> None:
        self.app = app
        self.expected = f"Bearer {token}".encode()

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http" and scope["path"] not in PUBLIC_PATHS:
            given = Headers(scope=scope).get("authorization", "").encode()
            if not hmac.compare_digest(given, self.expected):
                refusal = PlainTextResponse(
                    "missing or wrong bearer token",
                    status_code=401,
                    headers={"WWW-Authenticate": "Bearer"},
                )
                await refusal(scope, receive, send)
                return
        await self.app(scope, receive, send)


def build_app(
    rt: Runtime,
    *,
    host: str = "127.0.0.1",
    port: int = 8430,
    model: Any = None,
    send_result: bool = True,
    final_only: bool = True,
    serialize: bool = True,
    token: str | None = None,
    extra_hosts: list[str] | None = None,
    origins: list[str] | None = None,
) -> Starlette:
    """The Starlette app `slop a2a` serves. `model` lets tests inject a scripted ADK model.

    `final_only` and `serialize` exist so their absence can be measured: without them the
    client sees unvalidated intermediate text, and concurrent requests share one run.
    `token`, `extra_hosts` and `origins` default to SLOP_A2A_TOKEN, SLOP_A2A_ALLOWED_HOSTS and
    SLOP_A2A_ALLOWED_ORIGINS. A bind to anything but loopback needs a token."""
    s = rt.settings
    token = token or s.a2a_token or None
    extra_hosts = _split(s.a2a_allowed_hosts) if extra_hosts is None else extra_hosts
    origins = _split(s.a2a_allowed_origins) if origins is None else origins
    if not is_loopback(host):
        if not token:
            raise ConfigError(
                f"`slop a2a --host {host}` makes the agent reachable from the network, and "
                "anyone who can reach it can use your index and model",
                hint="set SLOP_A2A_TOKEN (or pass --token), or bind to 127.0.0.1",
            )
        log.warning(
            "A2A agent bound to %s:%s is reachable from the network; every request but the "
            "agent card needs the bearer token",
            host,
            port,
        )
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
    hosts = allowed_hosts(host, extra_hosts)
    # The card's URL is what callers use: a wildcard bind is not an address, so name the first
    # extra host (the one a caller is expected to use) or loopback.
    card_host = host if host not in _WILDCARD_BINDS else (extra_hosts or ["127.0.0.1"])[0]
    if ":" in card_host and not card_host.startswith("["):
        card_host = f"[{card_host}]"
    url = f"http://{card_host}:{port}"
    app = to_a2a(
        engine.workflow,
        host=host,
        port=port,
        agent_card=agent_card(url, send_result=send_result, needs_token=bool(token)),
        agent_executor_factory=lambda runner: executor_cls(runner=runner, config=config),
    )
    # add_middleware puts each one outside the last: the host check runs first.
    if token:
        app.add_middleware(BearerToken, token=token)
    app.add_middleware(OriginAllowList, origins=origins)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=hosts)
    app.state.engine = engine
    return app
