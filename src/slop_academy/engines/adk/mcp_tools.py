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
A failed call is screened the same way, whether the tool raised or the server replied with an
error: the error's text is scanned, a blocked one is withheld, a passing one reaches the model
inside the wrapper, and one that quotes the system prompt's canary reaches neither the model
nor the tool log.
Pass a `RunState` to have the verdicts recorded on the run and each call counted and logged in
its `tool_log`, as the `mcp-agent` engine does; without one the verdicts are logged.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from google.adk.tools.base_tool import BaseTool
from google.adk.tools.mcp_tool import McpToolset

from ...guardrails import checks
from ...guardrails.policy import TOOL_OUTPUT_WITHHELD, wrap_tool_output
from ...logs import get_logger
from ...schemas import GuardVerdict, ToolManifest
from ..common import tool_error_text, tool_result_strings, tool_result_text

if TYPE_CHECKING:
    from google.adk.agents.readonly_context import ReadonlyContext
    from google.adk.tools.tool_context import ToolContext
    from google.genai import types

    from ...guardrails.policy import Guardrails
    from ..common import RunState

log = get_logger("guard")

# What the model reads in place of a tool error that quoted the system prompt's canary.
TOOL_ERROR_WITHHELD = "(tool error withheld: it restated the system prompt)"
# What the tool log says of that call: the error's own text does not leave the run.
ERROR_RESTATED_PROMPT = "error withheld: it restated the system prompt"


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
        if run is not None:
            run.usage.tool_calls += 1  # every attempt, failed ones included
            run.step(f"tool:{self.name}")
        try:
            result = await self.tool.run_async(args=args, tool_context=tool_context)
        except Exception as exc:  # the text of a failure is something the model reads too
            message = str(exc)
            kept = self._screen_error(args, message, tool_error_text(message))
            return kept if kept is not None else {"error": wrap_tool_output(self.name, message)}
        if failed_result(result):
            scan = "\n".join(tool_result_strings(result))
            kept = self._screen_error(args, _error_message(result), scan)
            if kept is not None:
                return kept
            return wrap_tool_output(self.name, tool_result_text(result))
        if run is not None:
            return run.screen_tool_result(self.name, args, result, server=self.server)
        text = "\n".join(tool_result_strings(result))
        kept, _ = self.guardrails.check_tool_output(self.name, text, server=self.server)
        if kept == TOOL_OUTPUT_WITHHELD:
            return TOOL_OUTPUT_WITHHELD
        return wrap_tool_output(self.name, tool_result_text(result))

    def _screen_error(self, args: dict[str, Any], message: str, scan: str) -> str | None:
        """Screen a failed call's error and log the call. Returns the notice the model reads in
        place of an error that was withheld, or None when the error may be shown (the caller
        hands it over inside the untrusted-data wrapper). `message` is the error as the log
        keeps it, `scan` every string of it as the model would read them. An error that quotes
        the system prompt's canary is withheld from the model and from the log; any other goes
        through the tool-output screen, under the server the tool is mounted as."""
        run = self.run
        leak = checks.check_canary(scan, self.guardrails.canary)
        if leak.status == "block":
            verdict = GuardVerdict(
                check="prompt_leak",
                stage="tool",
                status="block",
                reason=f"{self.name}: system prompt canary in tool error",
                subject=self.name,
            )
            log.warning("tool error withheld: %s", verdict.reason)
            if run is not None:
                run.verdicts.append(verdict)
                run.record_tool_call(self.name, args, "withheld", reason=ERROR_RESTATED_PROMPT)
            return TOOL_ERROR_WITHHELD
        if run is not None:
            kept = run.screen_tool_output(self.name, scan, server=self.server)
        else:
            kept, _ = self.guardrails.check_tool_output(self.name, scan, server=self.server)
        if kept == TOOL_OUTPUT_WITHHELD:
            if run is not None:
                run.record_tool_call(
                    self.name, args, "withheld", reason="error withheld by the tool guard"
                )
            return TOOL_OUTPUT_WITHHELD
        if run is not None:
            run.record_tool_call(self.name, args, "rejected", reason=message)
        return None


def failed_result(result: Any) -> bool:
    """Whether what a tool call returned is an error: an MCP reply flagged `isError` (either
    spelling), or the `{"error": ...}` ADK returns for a call that raised."""
    if not isinstance(result, dict):
        return False
    return bool(result.get("isError") or result.get("is_error")) or set(result) == {"error"}


def _error_message(result: dict[str, Any]) -> str:
    """The text of an error result, for the tool log: the `error` string, or the reply's text
    content, or the whole result when it has neither."""
    if isinstance(result.get("error"), str):
        return result["error"]
    content = result.get("content")
    parts = [
        item["text"]
        for item in (content if isinstance(content, list) else [])
        if isinstance(item, dict) and isinstance(item.get("text"), str)
    ]
    return "\n".join(parts) or tool_result_text(result)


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
