"""ADK's `McpToolset` behind the tool guards: the same screen the `mcp-agent` engine runs on a
PydanticAI toolset, so the defence belongs to the guard layer and not to one framework.

`get_tools()` fetches the server's listing the way `McpToolset` does (its `tool_filter` still
applies), reads each tool as the model is shown it (`manifest()`: the declaration ADK sends,
output schema included; a tool whose schema cannot be read is withheld), runs the listing
through `Guardrails.check_tools()` (the name charset, the allow-list, the description scan and,
with `SLOP_TOOL_PINNING`, the pins) and returns only what was admitted. Each admitted tool
comes back wrapped in a `ScreenedTool`, so what it returns goes through the tool-output screen
before the model reads it: every string in the result, a blocked one withholding the whole
result behind a short notice, a passing one handed over inside the untrusted-data wrapper.
Pass a `RunState` to have the verdicts recorded on the run and each call counted and logged in
its `tool_log`, as the `mcp-agent` engine does; without one the verdicts are logged.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from google.adk.tools.base_tool import BaseTool
from google.adk.tools.mcp_tool import McpToolset

from ...guardrails.policy import TOOL_OUTPUT_WITHHELD, wrap_tool_output
from ...logs import get_logger
from ...schemas import GuardVerdict, ToolManifest
from ..common import tool_result_strings, tool_result_text

if TYPE_CHECKING:
    from google.adk.agents.readonly_context import ReadonlyContext
    from google.adk.tools.tool_context import ToolContext
    from google.genai import types

    from ...guardrails.policy import Guardrails
    from ..common import RunState

log = get_logger("guard")


def manifest(tool: BaseTool) -> ToolManifest:
    """What the model is shown about an ADK-wrapped MCP tool, as the guards read it: the
    declaration ADK sends (`_get_declaration()`: the name, the description, the input schema and
    the response schema), with the SDK tool's own `inputSchema`/`outputSchema` (either spelling)
    for a schema the declaration does not carry. Raises `UnreadableSchema` when a schema is not
    a JSON object or the declaration cannot be built; the toolset withholds that tool."""
    if isinstance(tool, ScreenedTool):
        tool = tool.tool
    try:
        decl = tool._get_declaration()
    except Exception as exc:
        raise UnreadableSchema(f"declaration: {exc}") from exc
    raw = getattr(tool, "raw_mcp_tool", None) or getattr(tool, "_mcp_tool", None)  # the SDK Tool
    input_schema = _schema(
        "input schema",
        _first(decl, "parameters_json_schema", "parameters"),
        _first(raw, "inputSchema", "input_schema"),
    )
    output_schema = _schema(
        "output schema",
        _first(decl, "response_json_schema", "response"),
        _first(raw, "outputSchema", "output_schema"),
    )
    description = getattr(decl, "description", None) or tool.description or ""
    return ToolManifest(
        name=tool.name,
        description=description,
        input_schema=input_schema,
        output_schema=output_schema,
    )


class UnreadableSchema(ValueError):
    """A listed tool whose schema the guards cannot read, so cannot screen."""


def _first(obj: Any, *names: str) -> Any:
    for name in names:
        value = getattr(obj, name, None) if obj is not None else None
        if value is not None:
            return value
    return None


def _schema(what: str, sent: Any, listed: Any) -> dict[str, Any]:
    """One schema as a JSON object: what the declaration sends (a JSON-schema dict, or a genai
    `Schema` dumped the way it is sent), else what the server listed, else empty."""
    value = sent if sent is not None else listed
    if value is None:
        return {}
    if not isinstance(value, dict) and callable(getattr(value, "model_dump", None)):
        value = value.model_dump(mode="json", exclude_none=True)
    if not isinstance(value, dict):
        raise UnreadableSchema(f"{what} is a {type(value).__name__}, not a JSON object")
    return dict(value)


def _unreadable(name: str, problem: str) -> GuardVerdict:
    return GuardVerdict(
        check="tool_schema",
        stage="tool",
        status="block",
        reason=f"{name}: schema could not be read ({problem})"[:300],
        subject=name,
    )


class ScreenedTool(BaseTool):
    """An admitted MCP tool whose result goes through the tool-output screen before the model
    reads it. The declaration, the confirmation check and the call are the wrapped tool's.
    `server` is the name the toolset is mounted under: the screen matches a `server:tool`
    trusted-output entry against it."""

    def __init__(
        self,
        tool: BaseTool,
        guardrails: Guardrails,
        run: RunState | None = None,
        server: str = "",
    ) -> None:
        super().__init__(
            name=tool.name,
            description=tool.description,
            is_long_running=tool.is_long_running,
            custom_metadata=tool.custom_metadata,
            response_scheduling=tool.response_scheduling,
        )
        self.tool = tool
        self.guardrails = guardrails
        self.run = run
        self.server = server

    def _get_declaration(self) -> types.FunctionDeclaration | None:
        return self.tool._get_declaration()

    async def check_require_confirmation(
        self, args: dict[str, Any], tool_context: ToolContext
    ) -> bool:
        return await self.tool.check_require_confirmation(args, tool_context)

    async def run_async(self, *, args: dict[str, Any], tool_context: ToolContext) -> Any:
        run = self.run
        if run is None:
            result = await self.tool.run_async(args=args, tool_context=tool_context)
            text = "\n".join(tool_result_strings(result))
            kept, _ = self.guardrails.check_tool_output(self.name, text, server=self.server)
            if kept == TOOL_OUTPUT_WITHHELD:
                return TOOL_OUTPUT_WITHHELD
            return wrap_tool_output(self.name, tool_result_text(result))
        run.usage.tool_calls += 1
        run.step(f"tool:{self.name}")
        try:
            result = await self.tool.run_async(args=args, tool_context=tool_context)
        except Exception as exc:
            run.record_tool_call(self.name, args, "rejected", reason=str(exc))
            raise
        return run.screen_tool_result(self.name, args, result, server=self.server)


class GuardedMcpToolset(McpToolset):
    def __init__(
        self,
        *args: Any,
        guardrails: Guardrails,
        server: str,
        run: RunState | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.guardrails = guardrails
        self.server = server
        self.run = run

    async def get_tools(self, readonly_context: ReadonlyContext | None = None) -> list[BaseTool]:
        tools = await super().get_tools(readonly_context)
        manifests: list[ToolManifest] = []
        unreadable: list[GuardVerdict] = []
        for tool in tools:
            try:
                manifests.append(manifest(tool))
            except UnreadableSchema as exc:  # what the guards cannot read is not offered
                unreadable.append(_unreadable(tool.name, str(exc)))
        if self.run is not None:
            self.run.verdicts.extend(unreadable)
            admitted = self.run.admit_tools(manifests, server=self.server)
        else:
            for verdict in unreadable:
                log.warning("tool withheld: %s", verdict.reason)
            admitted, _ = self.guardrails.check_tools(manifests, server=self.server)
        names = {m.name for m in admitted}
        return [
            ScreenedTool(t, self.guardrails, self.run, self.server)
            for t in tools
            if t.name in names
        ]
