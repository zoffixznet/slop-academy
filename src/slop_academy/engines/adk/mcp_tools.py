"""ADK's `McpToolset` behind the tool guards: the same screen the `mcp-agent` engine runs on a
PydanticAI toolset, so the defence belongs to the guard layer and not to one framework.

`get_tools()` fetches the server's listing the way `McpToolset` does (its `tool_filter` still
applies), then runs the whole listing through `Guardrails.check_tools()` (the allow-list, the
description scan and, with `SLOP_TOOL_PINNING`, the pins) and returns only what was admitted.
Pass a `RunState` to have the verdicts recorded on the run; without one they are logged.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from google.adk.tools.base_tool import BaseTool
from google.adk.tools.mcp_tool import McpToolset

from ...schemas import ToolManifest

if TYPE_CHECKING:
    from google.adk.agents.readonly_context import ReadonlyContext

    from ...guardrails.policy import Guardrails
    from ..common import RunState


def manifest(tool: BaseTool) -> ToolManifest:
    """What the model would be shown about an ADK-wrapped MCP tool, as the guards read it."""
    raw = getattr(tool, "mcp_tool", None) or getattr(tool, "_mcp_tool", None)  # the SDK Tool
    schema = getattr(raw, "input_schema", None) if raw is not None else None
    return ToolManifest(
        name=tool.name, description=tool.description or "", input_schema=dict(schema or {})
    )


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
        return [t for t in tools if t.name in names]
