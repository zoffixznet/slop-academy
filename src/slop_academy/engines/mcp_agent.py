"""`mcp-agent` engine: the `pydantic-ai` engine with its tools behind MCP, and the tool stage
of the guards between the servers and the model.

The agent, prompt, output types, validator and structuring fallback are the `pydantic-ai`
engine's; what changes is where the tools come from. `search_docs` is `mcp_server.build_server()`
mounted in-process over fastmcp's in-memory transport, and any other server (`servers=`) is
mounted next to it. A server is untrusted input the model reads as instructions, so every
listing goes through `RunState.admit_tools()` before the model is offered it (the allow-list,
the description scan and, with `SLOP_TOOL_PINNING`, the pins), and every result from a tool
other than our own search goes through `RunState.screen_tool_output()` before the model reads
it. The listing is fetched afresh at every step (`cache_tools=False`) and re-screened whenever
it changes, so a description that changes mid-session is caught, not hidden by a cache. A
result that passes reaches the model inside the `<tool_output>` wrapper, marked as data.

`guard_tools=False` mounts the servers bare, for measuring what the guards are worth.
"""

from __future__ import annotations

import asyncio
import json
import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from fastmcp import Client
from pydantic_ai import Agent, ModelRetry, RunContext
from pydantic_ai.mcp import CallToolFunc, MCPToolset
from pydantic_ai.tools import ToolDefinition
from pydantic_ai.toolsets import ToolsetTool, WrapperToolset

from ..guardrails.checks import check_tool_name
from ..guardrails.policy import TOOL_OUTPUT_WITHHELD, wrap_tool_output
from ..mcp_server import SERVER_NAME, TOOL_NAME, build_server, hits_from_result, verdict_from_result
from ..schemas import Answer, RetrievedChunk, ToolManifest
from .common import RunState, format_context
from .pydantic_ai import Deps, PydanticAIEngine, _build_agent

if TYPE_CHECKING:
    from ..runtime import Runtime


# The tool names MCP clients accept. Matched with `fullmatch`, so a trailing newline is no match.
TOOL_NAME_CHARSET = re.compile(r"[A-Za-z0-9_.-]{1,64}")


@dataclass
class MCPDeps(Deps):
    """The `pydantic-ai` deps plus, per server, the digests of the listing last screened in
    this run and the names it admitted: a listing that did not change between two steps is
    not screened (and its verdicts not recorded) twice, and one that did is screened again."""

    admitted: dict[str, tuple[tuple[str, ...], set[str]]] = field(
        default_factory=dict, init=False, repr=False
    )


def manifest(tool_def: ToolDefinition) -> ToolManifest:
    """What the model would be shown about a listed tool, as the guards read it."""
    return ToolManifest(
        name=tool_def.name,
        description=tool_def.description or "",
        input_schema=dict(tool_def.parameters_json_schema),
    )


def _valid_name(name: str) -> bool:
    """A tool name the guards will read at all: the MCP charset, 1 to 64 characters, whole."""
    return TOOL_NAME_CHARSET.fullmatch(name) is not None


@dataclass
class GuardedToolset(WrapperToolset[MCPDeps]):
    """A server's toolset behind the tool guards. The model is offered only what
    `RunState.admit_tools()` admitted, and a listing that changes within the run is screened
    again at the step it changes. A tool whose name is outside `[A-Za-z0-9_.-]{1,64}` is
    dropped before anything else reads the listing (its manifest, its digest, the pins): a
    name is text the model reads, and room for anything a server wants to put in it."""

    server: str = ""

    async def get_tools(self, ctx: RunContext[MCPDeps]) -> dict[str, ToolsetTool[MCPDeps]]:
        listed = await super().get_tools(ctx)
        bad = [name for name in listed if not _valid_name(name)]
        tools = {n: t for n, t in listed.items() if n not in bad}
        manifests = [manifest(t.tool_def) for t in tools.values()]
        key = (*(m.digest() for m in manifests), *(f"!{n}" for n in bad))
        deps = ctx.deps
        last = deps.admitted.get(self.server)
        if last is None or last[0] != key:
            deps.run.verdicts.extend(check_tool_name(n) for n in bad)
            admitted = {m.name for m in deps.run.admit_tools(manifests, server=self.server)}
            deps.admitted[self.server] = (key, admitted)
        else:
            admitted = last[1]
        return {name: tool for name, tool in tools.items() if name in admitted}


async def _search(deps: MCPDeps, call_tool: CallToolFunc, name: str, args: dict) -> str:
    """Our own search tool: what the native `search_docs` did inline, done on the result that
    crossed the wire. Its chunks were screened by the context guard (on the server, and again
    here through `set_retrieved()`), so the `<documents>` block does not go through the output
    scan, whose delimiter pattern would fire on the block's own markup."""
    run = deps.run
    run.step("search_docs")
    try:
        result = await call_tool(name, args)  # a rejected query is a tool error, a ModelRetry
    except ModelRetry as exc:
        run.record_tool_call(name, args, "rejected", reason=str(exc))
        raise
    hits = hits_from_result(result)
    verdict = verdict_from_result(result)
    if verdict is not None and verdict.status != "pass":
        run.verdicts.append(verdict)  # the drop happened on the server; keep its verdict
    merged = list(run.retrieved)
    seen = {r.chunk.id for r in merged}
    new_hits = [h for h in hits if h.chunk.id not in seen]
    kept = run.set_retrieved(merged + new_hits)
    kept_ids = {r.chunk.id for r in kept}
    this_call = [h for h in new_hits if h.chunk.id in kept_ids]
    run.record_tool_call(name, args, hits=len(this_call))
    return format_context(this_call)


def _as_text(result: Any) -> str:
    """The text the model reads for a result (a plain string, or the JSON of a structured one)."""
    return (
        result if isinstance(result, str) else json.dumps(result, ensure_ascii=False, default=str)
    )


def _texts(result: Any, out: list[str] | None = None) -> list[str]:
    """Every string in a result as the model will read it, unescaped: the string itself, or
    each key and each leaf of a structured one. The JSON of a structured result escapes quotes,
    newlines and control characters, so a scan of the JSON misses what reads as a line of its
    own once the model has the value."""
    out = [] if out is None else out
    if isinstance(result, dict):
        for key, value in result.items():
            out.append(str(key))
            _texts(value, out)
    elif isinstance(result, (list, tuple)):
        for item in result:
            _texts(item, out)
    elif isinstance(result, str):
        out.append(result)
    elif result is not None and not isinstance(result, (bool, int, float)):
        out.append(str(result))  # what `_as_text()` writes for it
    return out


def _withheld(deps: MCPDeps, name: str, result: Any) -> bool:
    """Run every string in `result` through the run's tool-output screen, as one text with a
    line per string; True when the guard blocked it, which withholds the whole result."""
    return deps.run.screen_tool_output(name, "\n".join(_texts(result))) == TOOL_OUTPUT_WITHHELD


def _screened_calls(server: str, guard_output: bool):
    """The `process_tool_call` hook for one server: every call is counted and logged, our own
    search is handled by `_search()`, and any other result, or the text of the error a failed
    call raises, is screened before the model reads it (a blocked one reaches the model as a
    short notice)."""

    async def process(
        ctx: RunContext[MCPDeps], call_tool: CallToolFunc, name: str, args: dict
    ) -> Any:
        deps = ctx.deps
        deps.run.usage.tool_calls += 1  # every attempt, rejected ones included
        if server == SERVER_NAME and name == TOOL_NAME:
            return await _search(deps, call_tool, name, args)
        deps.run.step(f"tool:{name}")
        try:
            result = await call_tool(name, args)
        except Exception as exc:  # a tool error (a ModelRetry) is text the model reads too
            message = str(exc)
            if guard_output and _withheld(deps, name, message):
                deps.run.record_tool_call(
                    name, args, "withheld", reason="error withheld by the tool guard"
                )
                return TOOL_OUTPUT_WITHHELD
            deps.run.record_tool_call(name, args, "rejected", reason=message)
            raise
        if not guard_output:
            deps.run.record_tool_call(name, args)
            return result
        if _withheld(deps, name, result):
            deps.run.record_tool_call(
                name, args, "withheld", reason="result withheld by the tool guard"
            )
            return TOOL_OUTPUT_WITHHELD
        deps.run.record_tool_call(name, args)
        return wrap_tool_output(name, _as_text(result))  # marked as data from this tool

    return process


class MCPAgentEngine(PydanticAIEngine):
    name = "mcp-agent"
    description = "PydanticAI agent whose tools are MCP servers, screened by the tool guards"

    def __init__(
        self,
        rt: Runtime,
        model: Any = None,
        servers: dict[str, Any] | None = None,
        guard_tools: bool = True,
    ) -> None:
        # Our own search server first, then any other server (a fastmcp server object, a
        # fastmcp Client, or anything else MCPToolset mounts) by the name its pins are kept under.
        self.server = build_server(rt)
        self.servers: dict[str, Any] = {SERVER_NAME: self.server, **(servers or {})}
        self.guard_tools = guard_tools
        super().__init__(rt, model)

    def _build_agent(self) -> Agent[Deps, Answer | str]:
        toolsets = []
        for name, server in self.servers.items():
            toolset = MCPToolset(
                server, process_tool_call=_screened_calls(name, self.guard_tools), cache_tools=False
            )
            toolsets.append(GuardedToolset(toolset, server=name) if self.guard_tools else toolset)
        return _build_agent(
            self.model,
            self.rt.guardrails,
            self.settings.output_retries,
            self.output_type(),
            toolsets=toolsets,
        )

    def _deps(self, run: RunState) -> Deps:
        return MCPDeps(rt=self.rt, run=run, max_query_chars=self.settings.max_question_chars)

    def _fallback_search(self, query: str) -> list[RetrievedChunk]:
        """The search run on the model's behalf goes through the server too, so every chunk
        this engine sees crossed the protocol."""

        async def search() -> list[RetrievedChunk]:
            async with Client(self.server) as client:
                result = await client.call_tool(TOOL_NAME, {"query": query})
            return hits_from_result(result.structured_content)

        return _agent_loop().run_until_complete(search())


def _agent_loop() -> asyncio.AbstractEventLoop:
    """The loop `run_sync` runs the agent on (the thread's current one, made when there is
    none). `asyncio.run()` would create and close a loop of its own, and the model's async
    HTTP client, bound to the first loop, would fail on the next call with "bound to a
    different event loop"."""
    try:
        loop = asyncio.get_event_loop()
    except RuntimeError:
        loop = None
    if loop is None or loop.is_closed():
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
    return loop
