# Lab 10: expose search_docs as an MCP server and consume it from another framework

## Goal

Expose the shared retriever as a Model Context Protocol (MCP) tool server, then point some
other framework's agent at it over MCP instead of that framework's native tool-binding
mechanism.

## Background

Every engine in this codebase implements its own version of a `search_docs` tool, each bound
to its framework's own tool mechanism: `src/slop_academy/engines/pydantic_ai.py`'s
`@agent.tool async def search_docs(...)`, `src/slop_academy/engines/adk/agent.py`'s plain
`search_docs` function passed to `Agent(tools=[...])`, and
`src/slop_academy/engines/lc_agent.py`'s `_search_docs_tool()` closure. All three do the same
thing underneath: call `src/slop_academy/store/retriever.py`'s `Retriever.search()`, merge the
results into the run's accumulated retrieved set, and return formatted context
(`engines/common.py`'s `format_context()`). MCP standardizes exactly this shape (a tool a
model can call over a protocol) so that one server implementation can be consumed by any
MCP-aware client, regardless of which agent framework that client is built on.

## Where to work

- `src/slop_academy/store/retriever.py`: `Retriever.search()` is the function to expose; the
  MCP server should call into the same `Runtime.retriever` the CLI and engines already use,
  not reimplement retrieval.
- The three existing `search_docs` implementations named above, as a reference for what a
  reasonable tool input (a query string) and output (formatted, delimited chunk context)
  should look like.
- `src/slop_academy/engines/common.py`: `format_context()`, if you want the MCP tool's output
  shaped the same way every engine already presents retrieved context.
- `src/slop_academy/corpus/sources.yaml`: the `adk` source already fetches
  `docs/mcp/**/*.md` from the ADK docs, so once the corpus is ingested, `slop search "MCP"`
  can pull up ADK's own MCP integration docs as background reading.

## Hints

- Keep the guardrail behavior: `RunState.set_retrieved()` applies the indirect-injection
  context guard (`check_context_injection`) to every retrieved chunk before an engine ever
  sees it; an MCP server handing raw, unscanned chunks to an external client skips that
  protection entirely, which defeats the point if the client is another agent that will feed
  the results straight into a prompt.
- A minimal MCP server needs very little: one tool definition (name, description, an input
  schema for the query string) and a handler that calls `Retriever.search()` and formats the
  result; resist the urge to reimplement chunking or embedding behind the MCP boundary.
- Test the server directly with a minimal MCP client script before wiring up a second
  framework, so a mismatch is easy to isolate to either "the server" or "the other
  framework's MCP client."

## Eval command

There's no existing eval that scores an MCP server directly. Measure success by using `slop
search "<query>"` to get a baseline ranked result set for a fixed query, then confirming an
MCP client (built in another framework) retrieves the same chunk ids and ranking through the
tool call.

## Stretch goal

Expose a second MCP tool (for example the input guardrail check) alongside `search_docs`, and
measure whether an agent built entirely on MCP tools scores comparably on the golden eval set
to the native engines in this codebase.

---

Solution notes: [solutions/10-mcp-search-docs.md](solutions/10-mcp-search-docs.md). Open them only after attempting the lab.
