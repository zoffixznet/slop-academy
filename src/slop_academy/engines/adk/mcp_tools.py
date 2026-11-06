"""ADK's `McpToolset` behind the tool guards: the same screen the `mcp-agent` engine runs on a
PydanticAI toolset, so the defence belongs to the guard layer and not to one framework.

`get_tools()` fetches the server's listing the way `McpToolset` does (its `tool_filter` still
applies), runs the whole listing through `Guardrails.check_tools()` (the name charset, the
allow-list, the description scan and, with `SLOP_TOOL_PINNING`, the pins) and returns only what
was admitted. Each admitted tool comes back wrapped in a `ScreenedTool`, so what it returns goes
through the tool-output screen before the model reads it: every string in the result, a
blocked one withholding the whole result behind a short notice, a passing one handed over
inside the untrusted-data wrapper. Pass a `RunState` to have the verdicts recorded on the run
and each call counted and logged in its `tool_log`, as the `mcp-agent` engine does; without
one the verdicts are logged.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from google.adk.tools.base_tool import BaseTool
from google.adk.tools.mcp_tool import McpToolset

from ...guardrails.policy import TOOL_OUTPUT_WITHHELD, wrap_tool_output
from ...schemas import ToolManifest
from ..common import tool_result_strings, tool_result_text

if TYPE_CHECKING:
    from google.adk.agents.readonly_context import ReadonlyContext
    from google.adk.tools.tool_context import ToolContext
    from google.genai import types

    from ...guardrails.policy import Guardrails
    from ..common import RunState


def manifest(tool: BaseTool) -> ToolManifest:
    """What the model would be shown about an ADK-wrapped MCP tool, as the guards read it."""
    if isinstance(tool, ScreenedTool):
        tool = tool.tool
    raw = getattr(tool, "mcp_tool", None) or getattr(tool, "_mcp_tool", None)  # the SDK Tool
    schema = getattr(raw, "input_schema", None) if raw is not None else None
    return ToolManifest(
        name=tool.name, description=tool.description or "", input_schema=dict(schema or {})
    )


class ScreenedTool(BaseTool):
    """An admitted MCP tool whose result goes through the tool-output screen before the model
    reads it. The declaration, the confirmation check and the call are the wrapped tool's."""

    def __init__(self, tool: BaseTool, guardrails: Guardrails, run: RunState | None = None) -> None:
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
            kept, _ = self.guardrails.check_tool_output(self.name, text)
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
        return run.screen_tool_result(self.name, args, result)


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
        manifests = [manifest(t) for t in tools]
        if self.run is not None:
            admitted = self.run.admit_tools(manifests, server=self.server)
        else:
            admitted, _ = self.guardrails.check_tools(manifests, server=self.server)
        names = {m.name for m in admitted}
        return [ScreenedTool(t, self.guardrails, self.run) for t in tools if t.name in names]
