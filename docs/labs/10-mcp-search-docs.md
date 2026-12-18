# Lab 10: expose search_docs as an MCP server and consume it from another framework

## Goal

Expose the shared retriever as a Model Context Protocol (MCP) tool server, then point some
other framework's agent at it over MCP instead of that framework's native tool-binding
mechanism.

[Part 2](#part-2-remote-mcp-streamable-http-transport-and-authorization-with-scoped-audience-bound-tokens),
after the checkpoint questions, takes the same server off the local machine's private channels:
it serves `search_docs` over Streamable HTTP as an OAuth resource server that accepts only
short-lived tokens bound to it and scoped per tool, and runs two replicas behind a round-robin
proxy to show that a 2026-07-28 request needs no session affinity.

## Time and requirements

- About 7 hours hands-on: 3 for part 1 (the server, the MCP-backed engine, the fidelity check
  and the eval diff) and 4 for part 2 (the HTTP server with token checks and per-tool scopes,
  the replicas, the three measurement tables).
- GPU: the embedding model for every search, plus the budgeted chat model (also the judge) for
  part 1's two 40-case eval runs, about 30 minutes unattended. Part 2 makes no chat-model call
  outside its stretch goal: about ten minutes of searches (every golden question on five
  paths, then the replica runs), and two replicas share one Ollama, so the embedding model
  loads once.
- Dependencies: part 1 pins the MCP packages (the solution notes say which); part 2 needs
  nothing beyond them, plus Docker for the Qdrant server two replicas share
  (`make qdrant-up` pins the image).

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
  `./slop search "MCP toolset" --source adk`).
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
- For part 2: [Tool protocols](../field-guide/tool-protocols.md), "Remote MCP: Streamable HTTP
  and authorization" (what the 2026-07-28 revision changed, the checks a resource server makes
  and the status each failure gets, and what the pinned SDK does and does not do for you), and
  in "Common mistakes" the entries "One shared API key for every client" and "A scope check
  that answers 200".
- For part 2: [the command-line reference](../cli.md), "Lab tools": `./slop token` (the local
  issuer, and the bad tokens it can mint) and `./slop proxy` (the round-robin proxy and its
  counters).
- For part 2: [lab 55](55-a2a-agent.md) puts an agent behind HTTP with one static bearer token,
  the habit this part replaces, and [lab 54](54-vector-index-tuning.md) runs the Qdrant server
  the replicas share. [Lab 63](63-mcp-tool-poisoning.md) is the other half of trusting a
  remote server: this part is the server deciding whom to trust, lab 63 the client deciding
  whether to trust the server.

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
  ingested, `./slop search "MCP"` can pull up ADK's own MCP integration docs as background
  reading.

## Extension points that exist

- `Runtime` in `src/slop_academy/runtime.py` (`settings`, `retriever`, `guardrails`) and
  `build_runtime(settings)`, a context manager that opens the index. The embedded Qdrant store
  is single-occupancy: a server process and a `./slop ask` process cannot both open it, which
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
  entry makes the engine a choice for `-e` on `./slop ask`, `./slop eval run` and `./slop compare`.
- `pydantic_ai.mcp` (`MCPToolset`) is in the installed PydanticAI but needs the `mcp` extra,
  which `pyproject.toml` does not include; the server side is a second dependency. Pin both.
- A `./slop mcp` command does not exist; `src/slop_academy/cli.py` shows how commands are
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

Ranking fidelity first: use `./slop search "<query>"` to get a baseline ranked result set for a
fixed query, then confirm an MCP client (built in another framework) retrieves the same chunk
ids and ranking through the tool call. Then widen it to every golden question
(`load_dataset("golden")` in `src/slop_academy/evals/datasets.py`), three ways: `Retriever.search()`
in the process, the server in-process, and the server as a separate process over its
transport, comparing chunk ids in order and the wall time per call. The protocol should
change the latency, never the ranking.

Then the engine comparison, which is what the stretch goal asks:

```sh
./slop eval run -e pydantic-ai -n 40 -x lab10-native --note "native search_docs tool"
./slop eval run -e <your mcp engine> -n 40 -x lab10-mcp --note "search_docs over MCP"
./slop eval list
./slop eval diff <run-a> <run-b>
./slop eval history -p lab10-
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
3. Why can a server spawned as a subprocess by `./slop ask` not open the embedded index, and
   what are the two ways round it? Which one did you measure, and what does the other cost?

## Part 2: Remote MCP: Streamable HTTP transport and authorization with scoped, audience-bound tokens

### Goal

Part 1's server trusted its caller because its caller was its parent process, or the same
process. Put the same server on the network: serve `search_docs` over Streamable HTTP as an
OAuth resource server, run two replicas of it behind `./slop proxy`, and show three things with
numbers:

- the transport changes the latency, never the ranking: chunk-id parity and per-call latency
  for `Retriever.search()` in the process, the server in-process, over stdio, over HTTP to one
  replica, and over HTTP through the proxy;
- every bad credential is refused with the right status and challenge, and the good one is
  not: a rejected-call table with one row per kind of bad request, each refused n of n, and a
  refused request never reaches the retriever;
- a 2026-07-28 request needs no session affinity: the success rate across two replicas for a
  modern client and a handshake-era client, against replicas with and without a stateless mode.

### Background

Over HTTP the server is a network service whose callers it cannot see, so the MCP
specification makes it an OAuth 2.1 resource server. It does not issue tokens; it publishes
Protected Resource Metadata saying which authorization server does, answers a request without
a token with a 401 that points there, and on every request checks a bearer token's signature,
issuer, audience, expiry and scope. The audience check is the one that makes a token minted for
one server worthless at another; the scope check is what lets a client be granted `search_docs`
without every other tool the server will ever have. A valid token without the operation's
scope gets a 403 `insufficient_scope` naming the scopes to ask for. The field-guide section in
"Before you start" has the order of the checks and the exact challenges.

The 2026-07-28 revision removed the `initialize` handshake and the `Mcp-Session-Id` header: a
request carries its protocol version and client capabilities in `_meta`, so any replica can
answer it. It also added `Mcp-Method` and `Mcp-Name` headers, which mirror the body so a gateway,
or a check in front of the MCP app, can see which tool a request calls without parsing JSON.
Handshake-era clients (protocol 2025-11-25 and older) still exist; against a server that keeps
sessions for them, a round-robin balancer sends the second request to a replica that never saw
the session.

No identity provider is involved. `./slop token` plays the authorization server: a key pair in
`<data dir>/auth` and RS256 access tokens with the claims a resource server checks, including
the bad ones your table needs. `./slop proxy` plays the load balancer. Everything on the server's
side is this part: nothing in the repository serves MCP over HTTP, verifies a token, publishes
metadata or checks a scope.

### Where to work

- Your part 1 server module: a function that builds the HTTP app from a runtime and a small
  config (the canonical URI clients use, the issuer, the key, the per-tool scopes, whether to
  run stateless), with the token checks, the metadata route, the per-tool scope check and the
  Origin and Host checks in front of or inside the MCP app.
- Your `./slop mcp` command: `--http` gains the options a replica needs (its port, the public
  URI, the stateless switch). The replicas listen on their own ports; clients only ever use
  the proxy's address.
- A measurement script with three parts (parity and latency, the rejection table, the replica
  runs), writing its tables as JSON next to your notes.
- Tests that drive the HTTP app in-process with tokens from `LocalIssuer.generate()`: one per
  row of the rejection table, the good token, the metadata document, and a refused request
  that never reached the retriever.

### Extension points that exist

- `LocalIssuer` in `src/slop_academy/issuer.py`: `load_or_create()` on `Settings.auth_dir`
  shares one key pair between the token command, both replicas and your script;
  `mint(audience=..., scopes=..., expired=..., issuer=..., untrusted_key=...)` returns a
  `MintedToken` (the token, its header and its claims); `public_key_pem()` and `jwks()` are what
  a verifier loads; `DEFAULT_ISSUER` is the `iss` every good token carries;
  `LocalIssuer.generate()` is an in-memory issuer for tests. `./slop token` does the same from a
  shell ([the reference](../cli.md#slop-token)).
- `RoundRobinProxy` in `src/slop_academy/proxy.py` (`./slop proxy`): each response carries an
  `X-Upstream` header naming the replica, `snapshot()` (served at `/_proxy/stats`) counts
  requests, failures and status codes per replica, and nothing is retried.
  `tests/test_lab_hooks_10.py` shows how to put it in front of in-process apps with httpx
  transports.
- `make qdrant-up` and `SLOP_QDRANT_URL`: the embedded index admits one process, two replicas
  are two processes, so both use the Qdrant server. Ingest into it once.
- `build_runtime(settings)` and part 1's server builder: each replica is one runtime and one
  server.

### Hints

- Settle the canonical URI before writing a check. Clients address the proxy, so the audience
  both replicas accept is the proxy's URL with the endpoint path (`http://127.0.0.1:8430/mcp`),
  not each replica's own port, and the metadata document's `resource` is the same string. A
  trailing slash, or `localhost` against `127.0.0.1`, is enough to fail every request.
- Make each row of the table fail exactly one check: `./slop token --expired`, `--issuer`,
  `--untrusted-key`, a token without `--audience`, one for another server's URI, one for a
  replica's own URL, one without `--scope`, one with another tool's scope, a string that is not
  a JWT. A row that fails two checks proves nothing about either.
- Pin the algorithm in the verifier, compare `iss` exactly, allow a small leeway on `exp` and
  no more, and never log a token: log `sub`, `client_id`, `jti` and which check failed.
- One scope per tool (`docs:search`, and a second one if you add the stretch goal's second
  tool), declared next to the tool, so a tool cannot ship without one, and listed in the
  metadata's `scopes_supported`. Decide whether a token without a tool's scope may still see
  the tool in `tools/list`, and say why.
- Before relying on the SDK for a status code, send it each bad request and read what comes
  back: status, `WWW-Authenticate`, body. The field-guide section lists what the pinned version
  does; a per-tool scope check there does not produce the 403 challenge, so decide where yours
  lives. A check in front of the MCP app can read `Mcp-Method` and `Mcp-Name`. Then try to
  fool it: a request whose `Mcp-Name` disagrees with its body, and a handshake-era request,
  which may not carry the headers at all. A check that trusts a header the request did not
  have to send is a check a client can skip; keep a second check inside the protocol.
- Turn the Origin and Host checks on and test them: a foreign `Origin` is refused, a request
  with no `Origin` (every non-browser client) is not.
- Count what a caller with no valid token costs a replica before it is refused. The token
  travels in a header, so the token is checked before the body is read: decide what your
  server reads, parses and holds before that check passes, and the most one request can make
  it hold. Send a large body with no token, and the same body with a good one, to a replica
  directly: `./slop proxy` refuses a body over 1 MiB itself, so through it you would be
  reading the proxy's 413 and not your server's answer.
- A handshake-era session id is a handle that anyone who holds it can send. A session belongs
  to the principal that opened it: decide what a request gets when its token is valid but its
  `Mcp-Session-Id` is one another principal opened, and add that request to your tests.
- For the replica runs, drive one client in each era: the SDK client's default mode (modern)
  and `mode="legacy"` (the handshake). Run the replicas with and without the stateless switch.
  Only one cell should fail; if a modern client fails against stateful replicas, something in
  your server keeps state between requests. Use the proxy's counts to show both replicas
  served, so a 100% cannot come from one replica answering everything.
- Time each path after a warm-up call, report the median and p95, and measure the token check
  on its own (verify one token a few thousand times) so the table can say how much of the HTTP
  cost is the signature and how much the socket and the JSON.
- Compare rankings with what the native tool returns (part 1's lesson): the guarded ranking,
  not `./slop search`.
- The MCP app starts its session manager in its lifespan, so an in-process test has to run the
  lifespan (Starlette's `TestClient` used as a context manager does).

### Measurement

```sh
make qdrant-up
SLOP_QDRANT_URL=http://localhost:6333 ./slop ingest
./slop token --public-key
SLOP_QDRANT_URL=http://localhost:6333 ./slop mcp --http --port 8431
SLOP_QDRANT_URL=http://localhost:6333 ./slop mcp --http --port 8432
./slop proxy http://127.0.0.1:8431 http://127.0.0.1:8432
curl -si -X POST http://127.0.0.1:8430/mcp
curl -s http://127.0.0.1:8430/_proxy/stats
```

(`./slop token --public-key` creates the issuer's key pair the first time and prints the public
key the replicas load. Each replica runs in its own shell with the options you gave
`./slop mcp --http`. The first `curl`, with no token, should come back 401 with a
`resource_metadata` challenge.) Success is three tables and two sentences:

- **Parity and latency**: for each of the five paths, golden questions whose chunk ids match
  the native tool's in order (n of 258), median and p95 per call, and the token check's own
  cost. The ranking columns should all read 258 of 258.
- **Rejections**: one row per bad request (no token, not a JWT, untrusted key, wrong issuer,
  no audience, another server's audience, a replica's own URL as audience, expired, no scope,
  another tool's scope, a foreign `Origin`, a header that disagrees with the body), each with
  the status, the `WWW-Authenticate` error and refused n of n over at least 20 requests across
  both replicas, then the good token accepted n of n, and the retriever's call count showing no
  refused request reached it.
- **Replicas**: client era (modern, handshake) by server mode (stateful, stateless), calls
  that succeeded out of at least 50, with each replica's share from the proxy's counts.
- One sentence on what the HTTP path costs per call against the search itself, and one on which
  replica cell failed and why.

### Stretch goal

Make the client earn its token. Put a token endpoint in front of `LocalIssuer` that takes the
client-credentials grant with RFC 8707's `resource` and a `scope`, refuses a resource it does
not serve and any scope the client is not allowed, and sets `aud` from `resource`; publish its
authorization-server metadata and point your Protected Resource Metadata at it. Then let part 1's
MCP-backed engine start with no token, follow the 401 to the metadata, fetch a token, and
answer through the proxy:

```sh
./slop eval run -e pydantic-ai -n 40 -x lab10-native-2 --note "native search_docs tool"
./slop eval run -e <your mcp engine> -n 40 -x lab10-http --note "search_docs over HTTP, two replicas"
./slop eval diff <run-a> <run-b>
```

Add the second tool from part 1's stretch goal under its own scope, give the client only
`docs:search`, and count the round trips a step-up costs when the model calls the second tool:
the 403, the new token with the union of both scopes, the retried call.

### Checkpoint questions

1. Which URI did your replicas accept as the audience, why that one rather than each replica's
   own address, and which row of your rejection table shows what goes wrong otherwise?
2. A valid token lacks the tool's scope. What did your server answer, from which layer, and
   what does a client learn from that answer that it would not learn from an `isError` tool
   result?
3. Which cell of the replica table failed, why only that one, and what would sticky routing on
   the session header have changed, and not changed, when a replica restarts?

---

Solution notes: [solutions/10-mcp-search-docs.md](solutions/10-mcp-search-docs.md). Open them only after attempting the lab.
