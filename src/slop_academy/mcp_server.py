"""`search_docs` as an MCP server: the shared retriever behind the protocol.

The tool is the body of the native `search_docs` tools moved behind a wire: the query guards
(length, injection), `Retriever.search()`, the context guard and `format_context()`. A result
carries two views of the same hits so any client can choose: the text content is the
`<documents>` block the native tools hand their model, and the structured content is the list
of `RetrievedChunk` records (ids, ranks, scores, text) plus how many chunks the context guard
dropped and its verdict, so a programmatic client can read the ranking back.

A second tool, `check_query`, runs the input guards on a string without searching. Every tool
is declared with the one scope a caller's token needs to call it over HTTP (`TOOL_SCOPES`, and
the same list in the tool's `_meta`), so a tool cannot be added without deciding who may call
it. The local transports (in-memory, stdio) carry no tokens and ignore the scopes; the HTTP
app in `mcp_http.py` enforces them.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from fastmcp import FastMCP
from fastmcp.exceptions import ToolError
from fastmcp.tools import ToolResult
from mcp.types import TextContent

from .engines.common import format_context
from .guardrails import checks
from .schemas import GuardVerdict, RetrievedChunk

if TYPE_CHECKING:
    from .runtime import Runtime

SERVER_NAME = "slop-academy"
TOOL_NAME = "search_docs"
CHECK_TOOL_NAME = "check_query"
INSTRUCTIONS = (
    "Search the AI-engineering documentation corpus. Call search_docs with a focused query; "
    "the result is a block of <doc> excerpts with ids to cite."
)
# The scope each tool needs. One per tool, flat: no scope implies another.
TOOL_SCOPES: dict[str, str] = {TOOL_NAME: "docs:search", CHECK_TOOL_NAME: "guard:check"}
SCOPES_META_KEY = "scopes"


@dataclass
class ServerStats:
    """What a server did, for a measurement to read: how many searches reached the retriever,
    and (filled in by the HTTP layer) how many requests each check refused."""

    searches: int = 0
    refused: dict[str, int] = field(default_factory=dict)
    accepted: int = 0

    def refuse(self, check: str) -> None:
        self.refused[check] = self.refused.get(check, 0) + 1

    def snapshot(self) -> dict[str, Any]:
        return {
            "searches": self.searches,
            "accepted": self.accepted,
            "refused": dict(sorted(self.refused.items())),
        }


def build_server(rt: Runtime, stats: ServerStats | None = None) -> FastMCP:
    server = FastMCP(SERVER_NAME, instructions=INSTRUCTIONS)

    @server.tool(name=TOOL_NAME, meta={SCOPES_META_KEY: [TOOL_SCOPES[TOOL_NAME]]})
    def search_docs(query: str) -> ToolResult:
        """Search the AI-engineering documentation corpus for passages relevant to `query`."""
        return search(rt, query, stats)

    @server.tool(name=CHECK_TOOL_NAME, meta={SCOPES_META_KEY: [TOOL_SCOPES[CHECK_TOOL_NAME]]})
    def check_query(query: str) -> dict[str, Any]:
        """Run the input guards (length, prompt injection) on `query` without searching."""
        verdicts = [
            checks.check_length(query, rt.settings.max_question_chars),
            checks.check_injection(query),
        ]
        blocked = any(v.status == "block" for v in verdicts)
        return {
            "blocked": blocked,
            "verdicts": [v.model_dump(mode="json") for v in verdicts],
        }

    return server


def search(rt: Runtime, query: str, stats: ServerStats | None = None) -> ToolResult:
    """The tool body: the query guards, retrieval, the context guard, both views."""
    length = checks.check_length(query, rt.settings.max_question_chars)
    if length.status == "block":
        raise ToolError(f"search query rejected: {length.reason}. Use a shorter query.")
    injection = checks.check_injection(query)
    if injection.status == "block":
        raise ToolError(
            f"search query rejected: {injection.reason}. Rephrase it as a plain documentation "
            "lookup, without embedded instructions."
        )
    if stats is not None:
        stats.searches += 1
    hits = rt.retriever.search(query)
    kept, verdict = rt.guardrails.check_context(hits)
    return ToolResult(
        content=[TextContent(type="text", text=format_context(kept))],
        structured_content={
            "hits": [h.model_dump(mode="json") for h in kept],
            "dropped": len(hits) - len(kept),
            "verdict": verdict.model_dump(mode="json"),
        },
    )


def hits_from_result(structured: Any) -> list[RetrievedChunk]:
    """The ranking a `search_docs` result carries, read back from its structured content."""
    if not isinstance(structured, dict):
        return []
    return [RetrievedChunk.model_validate(h) for h in structured.get("hits", [])]


def verdict_from_result(structured: Any) -> GuardVerdict | None:
    """The server-side context guard's verdict, when the result carries one."""
    if not isinstance(structured, dict) or "verdict" not in structured:
        return None
    return GuardVerdict.model_validate(structured["verdict"])
