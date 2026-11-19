"""The paths and the wire recorder behind the tool-calling benchmark (scripts/tool_bench.py).

A path offers one case's tools to the model through one framework, takes one model turn, runs
no tool, and reports every call it was handed with `tracing.report_tool_call()`. Six paths:
the raw Ollama chat API (the control, no framework), LangChain, LangGraph, PydanticAI, LiteLLM
and Google ADK. Each runs in two styles:

  native  the tools go in the request and the framework reads the calls back;
  json    the tools are described in the system prompt and the reply is constrained to
          `reply_schema()`: a list of calls (names limited to the offered tools) and a message.

Every path sends the same system prompt, temperature 0, the same seed, no `num_ctx` (the
derived tag's Modelfile sets it) and thinking off.

`WireRecorder` is a small HTTP proxy in front of Ollama. Every path is pointed at it, so each
response is recorded twice: what the framework handed over (the adapter's report) and what
the model sent (the wire). The difference between the two is the framework's parsing,
repairing and retrying; the difference between one path's wire and the control's is how the
framework built the request.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import httpx

from ..config import Settings
from ..schemas import EmittedToolCall
from ..tracing import capture_tool_calls, report_tool_call
from .datasets import ToolSpec

STYLES = ("native", "json")

SYSTEM_PROMPT = """\
You are an assistant that can call tools. Call a tool only when one of the offered tools fits \
the request and every required argument is stated in the request. If a required value is \
missing, do not guess it: ask the user for it. If no offered tool fits, answer directly \
without calling a tool. When the request needs several calls, make all of them now."""

JSON_INSTRUCTIONS = """\
Tools you can call:
{tools}

Reply with one JSON object. "calls" lists the tool calls to make now, each with the tool's \
"name" and its "arguments" object; leave it empty when no call should be made. "message" is \
your text for the user: the question to ask when a required value is missing, or the answer \
when no tool fits."""


def json_mode_prompt(tools: Sequence[ToolSpec]) -> str:
    """The system prompt in JSON mode: the shared one plus the tools and the reply format."""
    listing = json.dumps(
        [{"name": t.name, "description": t.description, "parameters": t.parameters} for t in tools],
        indent=1,
    )
    return SYSTEM_PROMPT + "\n\n" + JSON_INSTRUCTIONS.format(tools=listing)


def reply_schema(tools: Sequence[ToolSpec]) -> dict[str, Any]:
    """The JSON Schema a JSON-mode reply is constrained to. The names are an enum of the
    offered tools, so a JSON-mode path cannot call a tool that was not offered; the arguments
    are any object, so schema validity is still the model's. `message` is the way to ask."""
    return {
        "type": "object",
        "properties": {
            "calls": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string", "enum": [t.name for t in tools]},
                        "arguments": {"type": "object"},
                    },
                    "required": ["name", "arguments"],
                },
            },
            "message": {"type": "string"},
        },
        "required": ["calls", "message"],
    }


@dataclass
class Response:
    """What one path returned for one case, besides the calls it reported."""

    reply: str = ""
    error: str = ""
    model_requests: int = 1  # model round trips the framework made (retries show here)
    extra: dict[str, Any] = field(default_factory=dict)


def report_json_reply(reply: Any, source: str) -> Response:
    """Report the calls in a JSON-mode reply (text or an already parsed object) and return its
    message. A reply that does not parse, or has the wrong shape, is the path's error."""
    if isinstance(reply, (str, bytes)):
        try:
            reply = json.loads(reply)
        except json.JSONDecodeError as exc:
            return Response(reply=str(reply), error=f"reply is not JSON: {exc}")
    if not isinstance(reply, Mapping) or not isinstance(reply.get("calls", []), list):
        return Response(reply=json.dumps(reply), error="reply is not a {calls, message} object")
    for item in reply.get("calls", []):
        if isinstance(item, Mapping):
            report_tool_call(str(item.get("name", "")), item.get("arguments"), source=source)
        else:
            report_tool_call("", item, source=source)
    message = reply.get("message", "")
    return Response(reply=message if isinstance(message, str) else json.dumps(message))


def _messages(question: str, tools: Sequence[ToolSpec], style: str) -> list[dict[str, str]]:
    system = SYSTEM_PROMPT if style == "native" else json_mode_prompt(tools)
    return [{"role": "system", "content": system}, {"role": "user", "content": question}]


# --- the paths -------------------------------------------------------------------------------


class ToolPath:
    """One way of offering tools to the model. Subclasses implement `native()` and `json()`."""

    name = ""

    def __init__(self, settings: Settings, seed: int, transport: Any = None):
        self.settings = settings
        self.seed = seed
        # An httpx transport for every model request this path makes (an
        # `httpx.MockTransport` in tests); None for each framework's own client.
        self.transport = transport
        self.tag = settings.ollama_tag(settings.chat.name)

    def run(self, question: str, tools: Sequence[ToolSpec], style: str) -> Response:
        if style not in STYLES:
            raise ValueError(f"unknown style {style!r}")
        try:
            return getattr(self, style)(question, tools)
        except Exception as exc:  # a framework's own failure is a result, not a crash
            return Response(error=f"{type(exc).__name__}: {exc}"[:500])

    def native(self, question: str, tools: Sequence[ToolSpec]) -> Response:
        raise NotImplementedError

    def json(self, question: str, tools: Sequence[ToolSpec]) -> Response:
        raise NotImplementedError


class RawOllama(ToolPath):
    """The control: Ollama's `/api/chat` with httpx and nothing in between."""

    name = "raw"

    def __init__(self, settings: Settings, seed: int, transport: Any = None):
        super().__init__(settings, seed, transport)
        self.client = httpx.Client(
            base_url=settings.ollama_base_url, timeout=settings.llm_timeout_s, transport=transport
        )

    def _chat(self, body: dict[str, Any]) -> dict[str, Any]:
        body = {
            "model": self.tag,
            "stream": False,
            "think": False,
            "keep_alive": self.settings.ollama_keep_alive,
            "options": {"temperature": self.settings.temperature, "seed": self.seed},
            **body,
        }
        res = self.client.post("/api/chat", json=body)
        if res.is_error:  # keep the server's reason (a prompt past the window says so here)
            raise httpx.HTTPStatusError(
                f"{res.status_code} from /api/chat: {res.text[:300]}",
                request=res.request,
                response=res,
            )
        return res.json().get("message") or {}

    def native(self, question, tools):
        msg = self._chat(
            {
                "messages": _messages(question, tools, "native"),
                "tools": [t.openai_tool() for t in tools],
            }
        )
        for call in msg.get("tool_calls") or []:
            fn = call.get("function") or {}
            report_tool_call(fn.get("name", ""), fn.get("arguments"), source=self.name)
        return Response(reply=msg.get("content") or "")

    def json(self, question, tools):
        msg = self._chat(
            {"messages": _messages(question, tools, "json"), "format": reply_schema(tools)}
        )
        return report_json_reply(msg.get("content") or "", self.name)


class LangChainPath(ToolPath):
    """`ChatOllama` from the shared factory: `bind_tools` natively, `format` in JSON mode."""

    name = "langchain"

    def _llm(self, **update):
        from ..llm import langchain_chat_model

        with _through(self.transport):
            llm = langchain_chat_model(self.settings.chat, self.settings)
        return llm.model_copy(update={"seed": self.seed, **update})

    def _invoke_native(self, question, tools):
        llm = self._llm().bind_tools([t.openai_tool() for t in tools])
        return llm.invoke(_messages(question, tools, "native"))

    def _report_message(self, msg) -> None:
        for call in msg.tool_calls:
            report_tool_call(call["name"], call["args"], source=self.name)
        for call in getattr(msg, "invalid_tool_calls", []):
            report_tool_call(call.get("name") or "", call.get("args"), source=self.name)

    def native(self, question, tools):
        msg = self._invoke_native(question, tools)
        self._report_message(msg)
        return Response(reply=_text(msg.content))

    def json(self, question, tools):
        msg = self._llm(format=reply_schema(tools)).invoke(_messages(question, tools, "json"))
        return report_json_reply(_text(msg.content), self.name)


class LangGraphPath(LangChainPath):
    """The same `ChatOllama` in a graph node, followed by a `ToolNode` holding stub tools with
    the cases' JSON Schemas. The calls are reported where the model node hands them to the
    graph; the `ToolNode`'s verdict on each (run, or rejected with an error message) goes in
    `extra`. The stubs only return a fixed string, and the graph ends after the tool node."""

    name = "langgraph"

    def _graph(self, question, tools, style):
        from typing import Annotated, TypedDict

        from langchain_core.messages import AIMessage
        from langchain_core.tools import StructuredTool
        from langgraph.graph import END, START, StateGraph
        from langgraph.graph.message import add_messages
        from langgraph.prebuilt import ToolNode, tools_condition

        # The functional form: this module's postponed annotations would leave a class-based
        # TypedDict's `Annotated` unresolvable from inside a method.
        State = TypedDict("State", {"messages": Annotated[list, add_messages]})  # noqa: UP013

        holder: dict[str, Response] = {}

        def model(state):
            if style == "native":
                msg = self._invoke_native(question, tools)
                self._report_message(msg)
                holder["response"] = Response(reply=_text(msg.content))
                return {"messages": [msg]}
            raw = self._llm(format=reply_schema(tools)).invoke(_messages(question, tools, "json"))
            response = report_json_reply(_text(raw.content), self.name)
            holder["response"] = response
            calls, bad = [], []
            for i, item in enumerate(_json_calls(raw.content)):
                args = item.get("arguments")
                entry = {"name": str(item.get("name", "")), "id": f"call_{i}"}
                if isinstance(args, dict):
                    calls.append({**entry, "args": args})
                else:
                    bad.append({**entry, "args": json.dumps(args), "error": "not an object"})
            return {
                "messages": [
                    AIMessage(content=response.reply, tool_calls=calls, invalid_tool_calls=bad)
                ]
            }

        def stub(**kwargs: Any) -> str:
            return "recorded"

        stubs = [
            StructuredTool(
                name=t.name, description=t.description, args_schema=t.parameters, func=stub
            )
            for t in tools
        ]
        graph = StateGraph(State)
        graph.add_node("model", model)
        graph.add_node("tools", ToolNode(stubs, handle_tool_errors=True))
        graph.add_edge(START, "model")
        graph.add_conditional_edges("model", tools_condition)
        graph.add_edge("tools", END)
        return graph.compile(), holder

    def _run_graph(self, question, tools, style) -> Response:
        app, holder = self._graph(question, tools, style)
        state = app.invoke({"messages": []})
        response = holder.get("response", Response())
        verdicts = [
            {
                "name": m.name,
                "status": getattr(m, "status", "success"),
                "content": str(m.content)[:200],
            }
            for m in state["messages"]
            if getattr(m, "type", "") == "tool"
        ]
        response.extra["tool_node"] = verdicts
        return response

    def native(self, question, tools):
        return self._run_graph(question, tools, "native")

    def json(self, question, tools):
        return self._run_graph(question, tools, "json")


class PydanticAIPath(ToolPath):
    """An `Agent` on the shared PydanticAI model (Ollama's OpenAI-compatible `/v1`). Natively
    the tools are an `ExternalToolset`, so a call ends the run as `DeferredToolRequests`
    without running anything; in JSON mode the reply is `NativeOutput(StructuredDict(...))`.
    PydanticAI's own retries (an unknown tool, a reply that fails the output schema) stay in:
    they are part of what the framework does."""

    name = "pydantic-ai"

    def _model(self):
        from ..llm import pydantic_ai_model

        with _through(self.transport):
            return pydantic_ai_model(self.settings.chat, self.settings)

    def _settings(self) -> dict[str, Any]:
        return {"seed": self.seed, "temperature": self.settings.temperature}

    def native(self, question, tools):
        from pydantic_ai import Agent, DeferredToolRequests
        from pydantic_ai.tools import ToolDefinition
        from pydantic_ai.toolsets.external import ExternalToolset

        defs = [
            ToolDefinition(
                name=t.name, description=t.description, parameters_json_schema=t.parameters
            )
            for t in tools
        ]
        agent = Agent(
            self._model(),
            system_prompt=SYSTEM_PROMPT,
            toolsets=[ExternalToolset(defs)],
            output_type=[str, DeferredToolRequests],
            model_settings=self._settings(),
        )
        result = agent.run_sync(question)
        requests = _model_responses(result.all_messages())
        if isinstance(result.output, DeferredToolRequests):
            for call in result.output.calls:
                report_tool_call(call.tool_name, call.args, source=self.name)
            return Response(model_requests=requests)
        return Response(reply=str(result.output), model_requests=requests)

    def json(self, question, tools):
        from pydantic_ai import Agent, NativeOutput, StructuredDict

        output = NativeOutput(StructuredDict(reply_schema(tools), name="reply"))
        agent = Agent(
            self._model(),
            system_prompt=json_mode_prompt(tools),
            output_type=output,
            model_settings=self._settings(),
        )
        result = agent.run_sync(question)
        response = report_json_reply(result.output, self.name)
        response.model_requests = _model_responses(result.all_messages())
        return response


class LiteLLMPath(ToolPath):
    """`litellm.completion` on the `ollama_chat/` provider: `tools` natively, `response_format`
    with a JSON Schema in JSON mode (which LiteLLM turns into Ollama's `format`)."""

    name = "litellm"

    def _complete(self, messages, **kwargs):
        from ..llm import quiet_litellm

        quiet_litellm()
        import litellm

        return litellm.completion(
            model=f"ollama_chat/{self.tag}",
            api_base=self.settings.ollama_base_url,
            messages=messages,
            temperature=self.settings.temperature,
            seed=self.seed,
            think=False,
            keep_alive=self.settings.ollama_keep_alive,
            timeout=self.settings.llm_timeout_s,
            **self._client(),
            **kwargs,
        )

    def _client(self) -> dict[str, Any]:
        if self.transport is None:
            return {}
        from litellm.llms.custom_httpx.http_handler import HTTPHandler

        return {"client": HTTPHandler(client=httpx.Client(transport=self.transport))}

    def native(self, question, tools):
        res = self._complete(
            _messages(question, tools, "native"), tools=[t.openai_tool() for t in tools]
        )
        msg = res.choices[0].message
        for call in msg.tool_calls or []:
            report_tool_call(call.function.name or "", call.function.arguments, source=self.name)
        return Response(reply=msg.content or "")

    def json(self, question, tools):
        fmt = {
            "type": "json_schema",
            "json_schema": {"name": "reply", "schema": reply_schema(tools)},
        }
        res = self._complete(_messages(question, tools, "json"), response_format=fmt)
        return report_json_reply(res.choices[0].message.content or "", self.name)


class AdkPath(ToolPath):
    """ADK's `LiteLlm` model from the shared factory, called with an `LlmRequest` directly.
    That is the layer where ADK turns `FunctionDeclaration`s into tools and the response back
    into `function_call` parts, repairs included. The agent layer (`Runner`, `LlmAgent` and
    the identity instruction it adds) is left out, so the prompt is the same as on every other
    path and nothing can run a tool."""

    name = "adk"

    def _generate(self, question: str, config) -> Any:
        from google.adk.models.llm_request import LlmRequest
        from google.genai import types

        from ..llm import adk_model, quiet_litellm

        quiet_litellm()
        model = adk_model(self.settings.chat, self.settings)
        if self.transport is not None:
            from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler

            handler = AsyncHTTPHandler()
            handler.client = httpx.AsyncClient(transport=self.transport)
            model._additional_args["client"] = handler  # passed on to litellm.acompletion
        request = LlmRequest(
            model=model.model,
            contents=[types.Content(role="user", parts=[types.Part(text=question)])],
            config=config,
        )

        async def go():
            last = None
            async for resp in model.generate_content_async(request, stream=False):
                last = resp
            return last

        return asyncio.run(go())

    def _config(self, system: str, **kwargs):
        from google.genai import types

        return types.GenerateContentConfig(
            system_instruction=system,
            temperature=self.settings.temperature,
            seed=self.seed,
            **kwargs,
        )

    def native(self, question, tools):
        from google.genai import types

        declarations = [
            types.FunctionDeclaration(
                name=t.name, description=t.description, parameters_json_schema=t.parameters
            )
            for t in tools
        ]
        resp = self._generate(
            question,
            self._config(SYSTEM_PROMPT, tools=[types.Tool(function_declarations=declarations)]),
        )
        if resp is not None and resp.error_code:
            return Response(error=f"{resp.error_code}: {resp.error_message}")
        texts = []
        for part in (resp.content.parts if resp and resp.content else None) or []:
            if part.function_call is not None:
                fc = part.function_call
                report_tool_call(fc.name or "", fc.args, source=self.name)
            elif part.text:
                texts.append(part.text)
        return Response(reply="".join(texts))

    def json(self, question, tools):
        resp = self._generate(
            question, self._config(json_mode_prompt(tools), response_schema=reply_schema(tools))
        )
        if resp is not None and resp.error_code:
            return Response(error=f"{resp.error_code}: {resp.error_message}")
        parts = (resp.content.parts if resp and resp.content else None) or []
        for part in parts:
            if part.function_call is not None:  # ADK turned the JSON text into a call
                report_tool_call(
                    part.function_call.name or "", part.function_call.args, source=self.name
                )
        text = "".join(p.text or "" for p in parts if p.function_call is None)
        if not text and any(p.function_call is not None for p in parts):
            return Response(error="the JSON reply came back as function calls, not text")
        return report_json_reply(text, self.name)


PATHS: dict[str, type[ToolPath]] = {
    p.name: p
    for p in (RawOllama, LangChainPath, LangGraphPath, PydanticAIPath, LiteLLMPath, AdkPath)
}
CONTROL = RawOllama.name


def _through(transport: Any):
    from ..llm import model_transport

    return model_transport(transport) if transport is not None else contextlib.nullcontext()


def _text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(c if isinstance(c, str) else str(c.get("text", "")) for c in content)
    return str(content or "")


def _json_calls(content: Any) -> list[Mapping[str, Any]]:
    try:
        obj = json.loads(_text(content))
    except json.JSONDecodeError:
        return []
    calls = obj.get("calls") if isinstance(obj, Mapping) else None
    return [c for c in calls if isinstance(c, Mapping)] if isinstance(calls, list) else []


def _model_responses(messages: Sequence[Any]) -> int:
    return sum(1 for m in messages if getattr(m, "kind", "") == "response")


# --- the wire --------------------------------------------------------------------------------

CHAT_PATHS = ("/api/chat", "/v1/chat/completions")


@dataclass
class Exchange:
    path: str
    request: dict[str, Any]
    status: int
    body: str


class WireRecorder:
    """An HTTP proxy in front of Ollama that keeps every chat request and response.

    Use it as a context manager; `url` is the base URL to give the paths. Responses are read
    in full before they are returned, so a streamed `/api/chat` reply arrives as one body of
    NDJSON lines. `take()` returns the chat exchanges since the last call."""

    def __init__(self, upstream: str, timeout: float = 120.0):
        self.upstream = upstream.rstrip("/")
        self.timeout = timeout
        self._lock = threading.Lock()
        self._exchanges: list[Exchange] = []
        self._server: ThreadingHTTPServer | None = None

    def __enter__(self) -> WireRecorder:
        recorder = self

        class Handler(BaseHTTPRequestHandler):
            def _forward(self) -> None:
                length = int(self.headers.get("Content-Length") or 0)
                data = self.rfile.read(length) if length else b""
                headers = {
                    k: v
                    for k, v in self.headers.items()
                    if k.lower() not in {"host", "content-length", "connection", "accept-encoding"}
                }
                with httpx.Client(timeout=recorder.timeout) as client:
                    res = client.request(
                        self.command, recorder.upstream + self.path, content=data, headers=headers
                    )
                body = res.content
                if self.path.split("?")[0] in CHAT_PATHS:
                    try:
                        request = json.loads(data or b"{}")
                    except json.JSONDecodeError:
                        request = {}
                    with recorder._lock:
                        recorder._exchanges.append(
                            Exchange(
                                self.path, request, res.status_code, body.decode("utf-8", "replace")
                            )
                        )
                self.send_response(res.status_code)
                for k, v in res.headers.items():
                    if k.lower() not in {
                        "content-length",
                        "transfer-encoding",
                        "connection",
                        "content-encoding",
                    }:
                        self.send_header(k, v)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            do_GET = do_POST = do_HEAD = _forward

            def log_message(self, *args: Any) -> None:
                pass

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self._server.serve_forever, daemon=True).start()
        return self

    def __exit__(self, *exc: Any) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()

    @property
    def url(self) -> str:
        assert self._server is not None, "use WireRecorder as a context manager"
        host, port = self._server.server_address[:2]
        return f"http://{host}:{port}"

    def take(self) -> list[Exchange]:
        with self._lock:
            out, self._exchanges = self._exchanges, []
        return out


@dataclass
class WireTurn:
    """One model turn as it came over the wire: its calls (unparsed), its text, its prompt
    size."""

    calls: list[tuple[str, Any]]
    content: str
    prompt_tokens: int | None


def parse_exchange(ex: Exchange) -> WireTurn:
    """The calls and text in one chat response, native (`/api/chat`, possibly NDJSON) or
    OpenAI-compatible (`/v1/chat/completions`)."""
    calls: list[tuple[str, Any]] = []
    content: list[str] = []
    prompt_tokens = None
    if ex.path.startswith("/v1/"):
        try:
            data = json.loads(ex.body)
        except json.JSONDecodeError:
            return WireTurn([], ex.body, None)
        msg = ((data.get("choices") or [{}])[0]).get("message") or {}
        for call in msg.get("tool_calls") or []:
            fn = call.get("function") or {}
            calls.append((fn.get("name", ""), fn.get("arguments")))
        content.append(msg.get("content") or "")
        prompt_tokens = (data.get("usage") or {}).get("prompt_tokens")
        return WireTurn(calls, "".join(content), prompt_tokens)
    for line in ex.body.splitlines():
        if not line.strip():
            continue
        try:
            data = json.loads(line)
        except json.JSONDecodeError:
            continue
        msg = data.get("message") or {}
        for call in msg.get("tool_calls") or []:
            fn = call.get("function") or {}
            calls.append((fn.get("name", ""), fn.get("arguments")))
        content.append(msg.get("content") or "")
        if data.get("prompt_eval_count") is not None:
            prompt_tokens = data["prompt_eval_count"]
    return WireTurn(calls, "".join(content), prompt_tokens)


def wire_calls(turn: WireTurn, style: str) -> tuple[list[EmittedToolCall], Response]:
    """Report one wire turn's calls (source "wire") the way the paths report theirs: native
    calls as they came, JSON-mode calls from the reply object."""
    with capture_tool_calls() as calls:
        if style == "native":
            for name, args in turn.calls:
                report_tool_call(name, args, source="wire")
            response = Response(reply=turn.content)
        else:
            response = report_json_reply(turn.content, "wire")
    return list(calls), response


def run_case(
    path: ToolPath,
    question: str,
    tools: Sequence[ToolSpec],
    style: str,
    clock: Callable[[], float],
) -> tuple[list[EmittedToolCall], Response, float]:
    """Run one path on one case inside its own capture: (the calls it reported, its response,
    the seconds it took)."""
    start = clock()
    with capture_tool_calls() as calls:
        response = path.run(question, tools, style)
    return list(calls), response, clock() - start
