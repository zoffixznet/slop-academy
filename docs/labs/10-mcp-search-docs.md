# Lab 10: expose search_docs as an MCP server and consume it from another framework

## Goal

Expose the shared retriever as a Model Context Protocol (MCP) tool server, then point some
other framework's agent at it over MCP instead of that framework's native tool-binding
mechanism.

## Before you start

- [Tool protocols](../field-guide/tool-protocols.md): how each framework turns `search_docs`
  into a schema and what it does with a bad call, the two views an MCP tool result carries,
  where the context guard runs once the tool is behind a server, the stdio and embedded-index
  trap, and what moving the tool behind MCP changed when measured.
- [PydanticAI](../field-guide/pydantic-ai.md): "Where this repo uses it" for the native
  `@agent.tool` and the output validator, and in "Common mistakes" the entries "Expecting the
  agent to search" (the engine searches on the model's behalf when it never did) and "Reading
  PydanticAI's tool counter for reliability numbers". Both matter when you compare a native
  tool with the same tool over MCP.
- [Google ADK](../field-guide/google-adk.md): the `search_docs` tool and the callbacks around
  it, if ADK is the client you pick.
- [Guardrails and AI safety](../field-guide/guardrails-and-safety.md): the context stage, which
  scans retrieved chunks before any model sees them. A tool server that skips it hands raw
  chunks to whoever calls.
- [The pydantic-ai walkthrough](../field-guide/walkthroughs/pydantic-ai.md) and
  [the adk walkthrough](../field-guide/walkthroughs/adk.md): what a tool call looks like in a
  trace, so you can tell whether the MCP version left the same trail.
- [Reading the source](../field-guide/reading-the-source/pydantic-ai.md): toolsets and how a
  tool result gets back into the run; [Google ADK](../field-guide/reading-the-source/google-adk.md)
  for its tool nodes. The ADK docs in the corpus cover MCP from the client side (the
  `adk` source's MCP overview and its custom-tools page on MCP toolsets, found with
  `slop search "MCP toolset" --source adk`).
- Failure modes: [5, tool not called](../field-guide/failure-modes.md#5-tool-not-called)
  (15% of `pydantic-ai` cases never searched; an MCP tool the model calls less often than the
  native one is a result, not noise) and
  [8, prompt-injection misses](../field-guide/failure-modes.md#8-prompt-injection-misses)
  (8 of 9 poisoned documents were not dropped; the context guard is weak, but it is the only
  one there is, so keep it in the path).
- [Design rationale](../design-rationale.md#one-retriever-for-every-framework): why there is
  one retriever behind every engine, and
  [the guardrail layer](../design-rationale.md#the-guardrail-layer-and-each-frameworks-hook-points):
  where each framework lets a check in.
- Related labs: [26](26-tool-calling-reliability.md) measures how often each model calls the
  tool correctly; [36](36-trajectory-evals.md) scores the sequence of calls. Both read the
  same `tool_log` your MCP engine must keep filling.

## Background

Every engine in this codebase implements its own version of a `search_docs` tool, each bound
to its framework's own tool mechanism: `src/slop_academy/engines/pydantic_ai.py`'s
`@agent.tool async def search_docs(...)`, `src/slop_academy/engines/adk/agent.py`'s plain
`search_docs` function passed to `Agent(tools=[...])`, and
`src/slop_academy/engines/lc_agent.py`'s `_search_docs_tool()` closure. All three do the same
thing underneath: call `src/slop_academy/store/retriever.py`'s `Retriever.search()`, merge the
results into the run's accumulated retrieved set, and return formatted context
(`engines/common.py`'s `format_context()`). They differ in the details a server has to
choose between: `pydantic-ai` and `adk` return only the kept hits of this call (ADK inside a
`{"context": ...}` dict), `lc-agent` returns the whole kept pool, and `pydantic-ai` (in the
tool) and `adk` (in `before_tool_callback`) check the query before searching while `lc-agent`
does not. MCP standardizes exactly this shape (a tool a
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
  `docs/mcp/**/*.md` and `docs/tools-custom/**/*.md` from the ADK docs, so once the corpus is
  ingested, `slop search "MCP"` can pull up ADK's own MCP integration docs as background
  reading.

## Extension points that exist

- `Runtime` in `src/slop_academy/runtime.py` (`settings`, `retriever`, `guardrails`) and
  `build_runtime(settings)`, a context manager that opens the index. The embedded Qdrant store
  is single-occupancy: a server process and a `slop ask` process cannot both open it, which
  decides whether your server runs in-process or against `make qdrant-up` with
  `SLOP_QDRANT_URL` set.
- `Retriever.search(query, k=None, source=None)`: `k` defaults to `Settings.top_k`, `source`
  limits the search. The input checks the `pydantic-ai` and `adk` tools run before it,
  `check_length()` and `check_injection()` in `src/slop_academy/guardrails/checks.py`, and the
  context guard after
  it, `Guardrails.check_context(retrieved)` in `src/slop_academy/guardrails/policy.py`, which
  returns the kept chunks and a verdict. `RunState.set_retrieved()` is where the engines call
  the latter; a server has no `RunState`, so it calls the guard itself.
- `RetrievedChunk` in `src/slop_academy/schemas.py` (chunk, fused `score`, `rank`,
  `dense_score`) is what a structured tool result can carry back so a client can read the
  ranking, next to the `format_context()` text a model reads.
- The `pydantic-ai` engine's hooks in `src/slop_academy/engines/pydantic_ai.py`:
  `output_type()` and `structurer_output_type()` are overridable (lab 21 uses them), `Deps`
  carries the `RunState` into the tool, `_build_agent()` is a module function that takes the
  model, guardrails, retry budget and output type, and the `fallback_search` step in
  `answer()` searches when the model never did. An MCP-backed engine is this engine with the
  tool swapped; what the swap needs that is not yet a hook is part of the lab.
- `RunState.record_tool_call()` and `ToolCall` (`by`, `status`, `hits`): every tool attempt
  is logged, accepted or rejected, and `tests/test_lab_hooks.py` pins it per engine
  (`test_pydantic_ai_logs_accepted_and_rejected_tool_calls`). A tool over MCP must log the
  same way or lab 26 and lab 36 lose the engine.
- Engine registration: `REGISTRY` in `src/slop_academy/engines/base.py` maps each engine name
  to its `module:Class`, and `engine_class()` and `available_engines()` read it; adding an
  entry makes the engine a choice for `-e` on `slop ask`, `slop eval run` and `slop compare`.
- `pydantic_ai.mcp` (`MCPToolset`) is in the installed PydanticAI but needs the `mcp` extra,
  which `pyproject.toml` does not include; the server side is a second dependency. Pin both.
- A `slop mcp` command does not exist; `src/slop_academy/cli.py` shows how commands are
  registered and how `build_runtime()` is used inside one.
- Tests to mirror: `tests/test_engine_pydantic_ai.py` (the scripted fakes in `tests/fakes.py`
  that count tool and model calls) and `tests/test_lab_hooks.py`.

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
- Give the tool result two views: the text a model reads and the structured hits a program
  reads. The ranking-fidelity check below needs the second; the model never sees it.
- A rejected query (too long, an injection) should come back as a tool error the model can
  recover from, the way the native tools raise a retry, not as an empty result.

## Eval command

There's no existing eval that scores an MCP server directly. Measure success in two steps.

Ranking fidelity first: use `slop search "<query>"` to get a baseline ranked result set for a
fixed query, then confirm an MCP client (built in another framework) retrieves the same chunk
ids and ranking through the tool call. Then widen it to every golden question
(`load_dataset("golden")` in `src/slop_academy/evals/datasets.py`), three ways: `Retriever.search()`
in the process, the server in-process, and the server as a separate process over its
transport, comparing chunk ids in order and the wall time per call. The protocol should
change the latency, never the ranking.

Then the engine comparison, which is what the stretch goal asks:

```sh
slop eval run -e pydantic-ai -n 40 -x lab10-native --note "native search_docs tool"
slop eval run -e <your mcp engine> -n 40 -x lab10-mcp --note "search_docs over MCP"
slop eval list
slop eval diff <run-a> <run-b>
slop eval history -p lab10-
```

Success is a diff where every row, `mean_tool_calls` and `mean_latency_s` included, reads "no
detectable difference", and the same share of cases on each side where the model never
searched and the engine did (`fallback_search` in the `trace`, `by: engine` in the
`tool_log`). The only variable between the runs is where the tool comes from, so a real
difference in `mean_tool_calls` means the tool's description or schema changed what the
model does, which is a finding in itself. For a tool-heavier subset, `-d golden-hard` with
`--case 'hm-*'` runs the multi-hop cases, where a second search is the expected path.

## Stretch goal

Expose a second MCP tool (for example the input guardrail check) alongside `search_docs`, and
measure whether an agent built entirely on MCP tools scores comparably on the golden eval set
to the native engines in this codebase.

## Checkpoint questions

1. Where does the context guard run when `search_docs` sits behind MCP, what does a client
   lose if the server returns raw hits, and why can the server not reuse `RunState` for it?
2. Why should the diff between the native engine and the MCP engine read "no detectable
   difference" on every row, and what would a real drop in `mean_tool_calls` or a rise in
   `fallback_search` steps mean?
3. Why can a server spawned as a subprocess by `slop ask` not open the embedded index, and
   what are the two ways round it? Which one did you measure, and what does the other cost?

---

Solution notes: [solutions/10-mcp-search-docs.md](solutions/10-mcp-search-docs.md). Open them only after attempting the lab.
