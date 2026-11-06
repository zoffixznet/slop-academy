"""`search_docs` as an MCP server: the shared retriever behind the protocol.

The tool is the body of the native `search_docs` tools moved behind a wire: the query guards
(length, injection), `Retriever.search()`, the context guard and `format_context()`. A result
carries two views of the same hits so any client can choose: the text content is the
`<documents>` block the native tools hand their model, and the structured content is the list
of `RetrievedChunk` records (ids, ranks, scores, text) plus how many chunks the context guard
dropped and its verdict, so a programmatic client can read the ranking back.

`build_server()` returns a fastmcp server any MCP client can mount: the `mcp-agent` engine
mounts it in-process over fastmcp's in-memory transport (the embedded vector store is
single-occupancy, so a subprocess could not open the index this process holds).
"""

from __future__ import annotations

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
INSTRUCTIONS = (
    "Search the AI-engineering documentation corpus. Call search_docs with a focused query; "
    "the result is a block of <doc> excerpts with ids to cite."
)


def build_server(rt: Runtime) -> FastMCP:
    server = FastMCP(SERVER_NAME, instructions=INSTRUCTIONS)

    @server.tool(name=TOOL_NAME)
    def search_docs(query: str) -> ToolResult:
        """Search the AI-engineering documentation corpus for passages relevant to `query`."""
        return search(rt, query)

    return server


def search(rt: Runtime, query: str) -> ToolResult:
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
