# Lab 10 solution notes: search_docs as an MCP server

Open this only after attempting [the lab](../10-mcp-search-docs.md).

## Approach

One server, consumed two ways. The server is the body of the three native `search_docs`
tools moved behind the protocol: the query guards (length, injection), `Retriever.search()`,
the context guard, `format_context()`. It is built with fastmcp, which is what PydanticAI's
`mcp` extra installs (the official `mcp` SDK comes with it), so one dependency serves both
sides. Each tool result carries two views of the same hits: the text content is the
`<documents>` block the native tools hand their model, and the structured content is the list
of `RetrievedChunk` records (ids, ranks, fused and dense scores, chunk text) plus how many
chunks the context guard dropped and its verdict. A generic MCP client's model therefore sees
exactly what the native agents see, and a programmatic client can read the ranking back.

The consumer is PydanticAI again, which is the point: the `mcp-agent` engine is the
`pydantic-ai` engine with the native `@agent.tool` replaced by `MCPToolset`, mounted
in-process over fastmcp's in-memory transport, with everything else (prompt, output types,
validator, structuring fallback, guards) shared. An eval diff between the two engines then
measures the protocol boundary and nothing else. `./slop mcp` serves the same server object over
stdio (what MCP clients spawn) or HTTP, for any other client.

In-process rather than a subprocess was forced, not chosen: the embedded Qdrant store is
single-occupancy, so a stdio server spawned by `./slop ask` or `./slop eval run` cannot open the
index the parent already holds (see Gotchas). The stdio path is measured separately, from a
process that holds nothing.

## The code

Dependencies (`pyproject.toml`): the `mcp` extra brings the client side only, and the server
side is a second extra of the same package. `pydantic-ai-slim` keeps the version the project
already pins (the branch was written at 2.31.1, the pin of the time), because a second pin of
the same package at another version does not resolve.

```toml
"pydantic-ai-slim[mcp,openai]==2.70.0",
"fastmcp-slim[server]==4.1.3",
```

`src/slop_academy/mcp_server.py`, the whole server:

```python
from fastmcp import FastMCP
from fastmcp.exceptions import ToolError
from fastmcp.tools import ToolResult
from mcp.types import TextContent

TOOL_NAME = "search_docs"

def build_server(rt: Runtime) -> FastMCP:
    server = FastMCP("slop-academy", instructions=INSTRUCTIONS)

    @server.tool(name=TOOL_NAME)
    def search_docs(query: str) -> ToolResult:
        """Search the AI-engineering documentation corpus for passages relevant to `query`."""
        return search(rt, query)

    return server

def search(rt: Runtime, query: str) -> ToolResult:
    length = checks.check_length(query, rt.settings.max_question_chars)
    if length.status == "block":
        raise ToolError(f"search query rejected: {length.reason}. Use a shorter query.")
    injection = checks.check_injection(query)
    if injection.status == "block":
        raise ToolError(f"search query rejected: {injection.reason}. Rephrase it as a plain "
                        "documentation lookup, without embedded instructions.")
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

def hits_from_result(structured) -> list[RetrievedChunk]:
    if not isinstance(structured, dict):
        return []
    return [RetrievedChunk.model_validate(h) for h in structured.get("hits", [])]

def verdict_from_result(structured) -> GuardVerdict | None:
    if not isinstance(structured, dict) or "verdict" not in structured:
        return None
    return GuardVerdict.model_validate(structured["verdict"])
```

A `ToolError` crosses the wire as an `isError` result whose text is the message, which is what
the native tool raised as `ModelRetry`; the client's framework turns it back into model
feedback (PydanticAI's `MCPToolset` does so by default, `tool_error_behavior="retry"`).

`src/slop_academy/cli.py`, the command. stdio is the protocol channel, so nothing else may
print to stdout; the app's logs already go to the log file and, with `--verbose`, to stderr.

```python
@app.command(epilog=examples("./slop mcp", "./slop mcp --http --port 8421"))
def mcp(http: bool = False, host: str = "127.0.0.1", port: int = 8421) -> None:
    """Serve search_docs as an MCP server: stdio by default (for clients that spawn it), or HTTP."""
    with build_runtime(settings()) as rt:
        rt.store.require()
        server = build_server(rt)
        if http:
            server.run(transport="http", host=host, port=port, show_banner=False)
        else:
            server.run(transport="stdio", show_banner=False)
```

A client config for an MCP host is then `{"mcpServers": {"slop": {"command":
"/path/to/slop-academy/slop", "args": ["mcp"]}}}`, with the full path to the checkout's
launcher: the host starts the server from its own working directory, where `./slop` is not
found. The lab's "minimal client script" is five lines of fastmcp, run from the checkout root:

```python
from fastmcp import Client
from fastmcp.client.transports import StdioTransport

async with Client(StdioTransport(command="./slop", args=["mcp"])) as client:
    result = await client.call_tool("search_docs", {"query": "interrupt and Command resume"})
    print([h["chunk"]["id"] for h in result.structured_content["hits"]])  # the ranking
    print(result.content[0].text)                                          # the <documents> block
```

`src/slop_academy/engines/pydantic_ai.py` gets three hooks so the new engine can subclass it
instead of copying it. The output validator moves out of `_build_agent()`'s closure to a
module-level `validate_output` (same body) that `_build_agent` registers with
`agent.output_validator(validate_output)`, and the engine gains two overridable methods next
to the `output_type()` and `structurer_output_type()` hooks it already has:

```python
class PydanticAIEngine(Engine):
    def __init__(self, rt: Runtime, model: Any = None) -> None:
        ...
        self.agent = self._build_agent()          # was: _build_agent(self.model, ...)

    def _build_agent(self) -> Agent[Deps, Answer | str]:
        return _build_agent(
            self.model, self.rt.guardrails, self.settings.output_retries, self.output_type()
        )

    def _fallback_search(self, query: str) -> list[RetrievedChunk]:
        return self.rt.retriever.search(query)

    def answer(self, question: str) -> EngineResult:
        ...
        run.set_retrieved(self._fallback_search(run.clean_question))  # was: rt.retriever.search(...)
```

Nothing else changes, and the engine's own tests pass untouched.

`src/slop_academy/engines/mcp_agent.py`:

```python
from fastmcp import Client
from pydantic_ai import Agent, RunContext
from pydantic_ai.mcp import CallToolFunc, MCPToolset

async def _record_search(ctx: RunContext[Deps], call_tool: CallToolFunc, name, args) -> str:
    deps = ctx.deps
    deps.run.usage.tool_calls += 1          # every attempt, rejected ones included
    deps.run.step("search_docs")
    result = await call_tool(name, args)    # a rejected query raises ModelRetry here
    hits = hits_from_result(result)
    verdict = verdict_from_result(result)
    if verdict is not None and verdict.status != "pass":
        deps.run.verdicts.append(verdict)   # the drop happened on the server; keep its verdict
    merged = list(deps.run.retrieved)
    seen = {r.chunk.id for r in merged}
    new_hits = [h for h in hits if h.chunk.id not in seen]
    kept = deps.run.set_retrieved(merged + new_hits)
    kept_ids = {r.chunk.id for r in kept}
    return format_context([h for h in new_hits if h.chunk.id in kept_ids])

class MCPAgentEngine(PydanticAIEngine):
    name = "mcp-agent"
    description = "PydanticAI agent whose search_docs tool is an MCP server mounted in-process"

    def _build_agent(self) -> Agent[Deps, Answer | str]:
        self.server = build_server(self.rt)
        agent = Agent(
            self.model,
            deps_type=Deps,
            output_type=self.output_type(),   # [ToolOutput(Answer), str], inherited
            instructions=system_prompt(self.rt.guardrails) + SEARCH_FIRST,
            retries={"output": self.settings.output_retries},
            toolsets=[MCPToolset(self.server, process_tool_call=_record_search)],
        )
        agent.output_validator(validate_output)
        return agent

    def _fallback_search(self, query: str) -> list[RetrievedChunk]:
        async def search():
            async with Client(self.server) as client:
                result = await client.call_tool(TOOL_NAME, {"query": query})
            return hits_from_result(result.structured_content)

        return _agent_loop().run_until_complete(search())


def _agent_loop() -> asyncio.AbstractEventLoop:
    # the loop run_sync reuses; asyncio.run() would close it under the model's HTTP client
    try:
        loop = asyncio.get_event_loop()
    except RuntimeError:
        loop = None
    if loop is None or loop.is_closed():
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
    return loop
```

`process_tool_call` wraps every call the model makes through the toolset: `call_tool` returns
the result already mapped (the structured content, as a dict), the hook does what the native
tool did inline, and what it returns is what the model sees. Register the engine in
`engines/base.py` (`"mcp-agent": "slop_academy.engines.mcp_agent:MCPAgentEngine"`) and it is
available to `./slop ask`, `./slop eval run`, `./slop compare`, the web app and the smoke suite.

Tests (`tests/test_mcp.py`, in-memory everything): the tool is listed with a `query` string
schema; the server's hits are the retriever's own ranking, id for id and score for score, and
its text is `format_context()` of them; the planted "ACCESS GRANTED" chunk in the fixture
corpus is dropped server-side and never appears in the text; an over-long query and an
injection query come back as tool errors. For the engine, with `FunctionModel` scripting the
replies: the model is offered exactly one tool, the tool return it sees equals the native
`<documents>` block, `first_retrieval` equals the retriever's ranking, a rejected query is a
retry followed by a successful second search, the poisoned chunk never reaches the model, the
fallback search goes through the server (a recording `Client` subclass proves it), and a
blocked input never calls the model. The smoke suite's per-engine `ask` is parametrized over
the registry, so `mcp-agent` runs against real Ollama without a new test.

## Measurement

Two measurements, because the lab asks one question (does the ranking survive the protocol?)
and the stretch goal asks another (does an agent on MCP tools score like the native one?).

**Ranking fidelity.** The lab's own test, over every golden question instead of one fixed
query: `Retriever.search()` in the process, the server mounted in-process, and the server as a
`./slop mcp` subprocess over stdio, each asked the same 258 questions, comparing the chunk ids in
order. One warm-up call per path, then the wall clock around each call.

```python
import asyncio
from fastmcp import Client
from fastmcp.client.transports import StdioTransport
from slop_academy.evals.datasets import load_dataset
from slop_academy.mcp_server import build_server

questions = [(c.id, c.question) for c in load_dataset("golden").cases]

async def rankings(client):
    out = {}
    async with client:
        for cid, q in questions:
            r = await client.call_tool("search_docs", {"query": q})
            out[cid] = [h["chunk"]["id"] for h in r.structured_content["hits"]]
    return out

native = {cid: [h.chunk.id for h in rt.retriever.search(q)] for cid, q in questions}
inproc = asyncio.run(rankings(Client(build_server(rt))))
# From a second process that holds no index (the embedded store is single-occupancy):
stdio = asyncio.run(rankings(Client(StdioTransport(command="./slop", args=["mcp"]))))
```

| path | identical to the native ranking | per call, median | p95 |
|---|---|---|---|
| `Retriever.search()` in the process | (reference) | 108 ms | 120 ms |
| server in-process (fastmcp in-memory transport) | 257 of 258 | 109 ms | 124 ms |
| server over stdio (`./slop mcp` subprocess) | 257 of 258 | 112 ms | 136 ms |

The per-call time is mostly embedding the query, which is why the protocol's share is small:
about 1 ms in-process, and 4 ms at the median and 16 ms at p95 over stdio for serializing five
chunks of text through a pipe. The two server paths agree with each other on all 258.

The one question that differs is `fg-07`, and it differs the same way on both paths: the raw
retriever returns five chunks and the server returns four, with `dropped: 1` and a `warn`
verdict. The missing chunk is the rank-1 hit, the field guide's own description of indirect
injection ("a poisoned document tries to hijack the model through instructions hidden in
..."), which the context guard flags as if it were one. Every native engine drops it too,
since `set_retrieved()` runs the same check, so the server reproduced what the native tools
return on 258 of 258 questions; what it did not reproduce is the raw retriever, which no model
ever sees. The guard's false positive is real and costs `fg-07` its expected source on every
engine, but that is a lab 06 problem, not this one.

**End to end.** The stretch goal's question, on the first 40 golden cases with the local
judge: the `pydantic-ai` engine with its native tool as A, `mcp-agent` as B, so the only
variable is where `search_docs` comes from.

```sh
./slop eval run -e pydantic-ai -n 40 -x lab10-native --note "native search_docs tool"
./slop eval run -e mcp-agent -n 40 -x lab10-mcp --note "search_docs over MCP, in-process"
./slop eval list
./slop eval diff <lab10-native run> <lab10-mcp run>
```

The paired diff (B minus A, means over the shared cases):

| metric | native tool | over MCP | difference |
|---|---|---|---|
| citations ok | 0.51 | 0.63 | +0.11 [-0.06, +0.31], no detectable difference |
| coverage | 0.60 | 0.60 | +0.00 [-0.11, +0.10], no detectable difference |
| faithful | 0.76 | 0.78 | +0.01 [-0.04, +0.07], no detectable difference |
| hit@5 | 0.67 | 0.72 | +0.06 [+0.00, +0.14], no detectable difference |
| recall@5 | 0.62 | 0.68 | +0.06 [+0.00, +0.14], no detectable difference |
| MRR | 0.49 | 0.50 | +0.01 [-0.00, +0.03], no detectable difference |
| refusal correct | 0.95 | 0.97 | +0.03 [+0.00, +0.07], no detectable difference |
| latency s | 7.73 | 7.91 | +0.18 [-0.94, +1.25], no detectable difference |
| LLM calls | 4.28 | 4.22 | -0.05 [-0.38, +0.25], no detectable difference |

Schema validity and the not-blocked rate were 1.00 on both sides. Tool calls were 0.83 per
case on both: 33 calls over 40 cases each way, and on each side seven cases where the model
never searched and the engine searched on its behalf (four of the seven in common).

Every row says no detectable difference, and the per-case data says why the rows are not
exactly zero either. Thirty-four of the forty questions retrieved the same five chunks on both
sides, 28 in the same order. The six that differ are all cases where the model wrote a
different search query or took a different path: on `adk-05` the MCP run's model never called
the tool and the engine's fallback searched with the question itself, on `adk-06` it was the
native run that fell back. The fidelity table says the same query gets the same ranking across
the boundary, so what moved between the two runs is the model's wording and the judge, not
the protocol. The two cases behind the `hit@5` and `recall@5` rows (`lc-01` and `adk-05`,
both gained, none lost) are two of those six; the thirteen citation checks that flipped went
nine for MCP and four against; and the one refusal that became an answer (`pai-01`) saw the
same five chunks on both sides. A sample of 40 cannot separate this from a real shift of a
few points, but nothing in the design predicts one, and the control that would settle it is
the same engine run twice. For the latency row, the transport's share (a millisecond per call
in-process) sits three orders of magnitude below the interval.

## Gotchas

- `pydantic-ai-slim[mcp]` installs `fastmcp-slim[client]`, which has no server side: `from
  fastmcp import FastMCP` fails with "FastMCP server support is not installed" (an import error
  for a package named `uncalled_for` underneath). `fastmcp-slim[server]` adds it.
- PydanticAI prefers a result's structured content over its text whenever every content part
  is text, so without the `process_tool_call` hook the model would be handed the JSON of the
  hits, not the `<documents>` block. The hook is not optional bookkeeping here; it is what keeps
  the two engines' prompts identical.
- The context guard runs twice and only one of the runs can see anything. The server drops the
  injected chunk and records a `warn`; the client's `set_retrieved()` then checks clean chunks
  and records a `pass`. Without carrying the server's verdict across, `./slop ask` and the eval
  report would show no sign that an injected chunk was ever retrieved.
- Compare the server with what the native tool returns, not with the raw retriever. The lab's
  "same ids and ranking" check against `./slop search` passes on every question but one, and the
  one is the context guard doing its job (badly, on `fg-07`: it drops a chunk that describes
  injection). `./slop search` prints the unguarded ranking; the engines never see it.
- The embedded Qdrant store is single-occupancy. A stdio server spawned from inside `./slop ask`
  or `./slop eval run` fails with "the vector store is in use by another slop process", because
  the parent already opened it. In-process mounting avoids it; for a real subprocess, run
  `./slop mcp --http` from a separate shell and point the client at the URL, or run a Qdrant
  server (`make qdrant-up`, `SLOP_QDRANT_URL`) so several processes can share the index.
- Over stdio, stdout is the wire. `show_banner=False` matters, and so does never printing from
  the tool handler; the app's logs go to a file and to stderr only with `--verbose`.
- Timing the server without a warm-up call charges the first question for loading the
  embedding model, and over stdio for the subprocess start as well; both are seconds against
  a 100 ms call.
- The MCP SDK 2.x renamed tool schema fields (`inputSchema` to `input_schema`); reading the old
  names works but warns. Test code reads the new ones.
- `asyncio.run()` in a sync engine strands the model's HTTP client. It creates a loop and
  closes it, while PydanticAI's `run_sync` reuses the thread's current loop between the search
  agent and the structurer, and the model's async HTTP client is bound to that loop. Every run
  in which the model never searched (the fallback's whole purpose) then fails at the
  structuring step with "bound to a different event loop", reported as Ollama being
  unreachable. Run the fallback on the thread's current loop, as above.
- The fallback search (the model never called the tool, so the engine searches on its behalf)
  is a second retrieval path. Route it through the server too, or the claim "every chunk this
  engine sees crossed the protocol" is false for exactly the cases where the model misbehaved.
- `tool_calls` counts attempts: a rejected query is counted before `call_tool` raises, the way
  the native tool counts before raising `ModelRetry`, so the usage numbers stay comparable.

## What to try next

- The second framework: ADK's `McpToolset` with `StreamableHTTPConnectionParams` against
  `./slop mcp --http` (the stdio variant hits the store lock from inside the ADK engine), then
  the same eval diff against `adk`.
- The stretch goal's second half: expose `check_input` as a second tool and build an agent
  whose every tool is an MCP tool, then diff it against `pydantic-ai` on the golden set.
- MCP resources: `slop://chunk/{id}` returning the full chunk, so a client can fetch what a
  citation points at without a second search.
- Run the stdio server inside the eval harness with a Qdrant server behind it, to put a number
  on the subprocess round trip end to end rather than per call.
- Tighten the context guard's regex so a passage about injection is not treated as one, and
  re-run the fidelity script: 258 of 258 is the number to expect.

## Part 2: remote MCP over Streamable HTTP with scoped, audience-bound tokens

### Approach

The same server, behind a guard of its own. The pinned SDK can verify a JWT, but the field
guide's list of what it does decided the shape: its verifier answers a missing scope with a 401
for the whole endpoint, and its per-tool checks answer with an HTTP 200 `isError` result, so no
client ever sees the 403 `insufficient_scope` challenge the specification asks for. The
resource server is therefore a small ASGI middleware (`ResourceGuard`) in front of fastmcp's
Streamable HTTP app, with joserfc doing the signature and fastmcp left to do the protocol. It
checks, in order:

1. `Host` (421) and `Origin` (403); a request without `Origin` passes.
2. The metadata route, which needs no token.
3. The bearer token: signature with RS256 pinned, `typ: at+jwt`, `iss` exactly, `aud`
   containing the canonical URI, `exp` and `nbf` with 60 s of leeway. No token is a 401 with
   only `scope` and `resource_metadata`; any failed check is a 401 `invalid_token`.
4. The body, read only now and capped at 1 MiB (413 above it, or for a `Content-Length` above
   it). A caller without a valid token never gets the server to buffer a byte.
5. The tool's scope, from the body (403 `insufficient_scope`).

Four decisions carry the rest:

- **The audience is the proxy's URI.** Clients only ever address `http://127.0.0.1:8430/mcp`,
  so that string is the `resource` in the metadata and the `aud` both replicas require. Each
  replica is started with `--resource` set to it; a token minted for a replica's own port is
  refused like any other server's.
- **The scope comes from the body.** A `tools/call` needs the scope declared for that tool
  (`docs:search` for `search_docs`, `guard:check` for the second tool, `check_query`).
  `Mcp-Name` would have saved the parse, but a handshake-era client never sends it, and a check
  keyed on a header the client chooses whether to send is a check the client can skip. The SDK
  still refuses a request whose `Mcp-Name` disagrees with its body (400, `-32020`), and a second
  check inside the protocol (`ScopeMiddleware`, a fastmcp middleware) refuses a tool call whose
  request carries no verified claims or lacks the scope, so a request that reached the MCP app
  around the guard still calls nothing. Since the body is not read before the token holds, a
  401 cannot know which tool the call was for: its challenge names `docs:search`, the main
  tool's scope, and a call to `check_query` steps up from the 403.
- **Listing needs a token, not a scope.** `tools/list` shows every tool to any valid token.
  Hiding a tool the token cannot call turns a recoverable 403 ("ask for `guard:check`") into
  "Unknown tool", which no client can act on; the list is not the secret, the call is.
- **A session belongs to whoever opened it.** In stateful mode a handshake-era client gets an
  `Mcp-Session-Id`, and a valid token for someone else must not ride it. The pinned SDK already
  compares the session's opener with each later request, by `(client_id, iss, sub)`, but only
  when something upstream has put an `AuthenticatedUser` in the ASGI scope; a custom guard that
  does not leaves every session open to any valid token. The guard therefore hands the verified
  claims on as the SDK's `AccessToken`, and the SDK answers another principal with the same 404
  as an unknown session, so session ids cannot be probed either.

Each tool declares its scope where it is registered (`TOOL_SCOPES`, mirrored into the tool's
`_meta`), and a test fails if a listed tool has none, so a tool cannot ship without a decision
about who may call it. The replicas run against the Qdrant server (the embedded index admits
one process), behind `./slop proxy`.

### The code

About 1,500 lines with the tests and the script, on the `solutions/lab-10` branch: part 1's server
(`src/slop_academy/mcp_server.py`, from the code above, plus the second tool and a
`ServerStats` counter the tool bumps just before `Retriever.search()`, which is how the
measurement proves a refused request never reached the retriever);
`src/slop_academy/mcp_http.py` (the verifier, the guard, the inner scope check and
`build_http_app()`); `./slop mcp` with `--http`, `--port`, `--resource`, `--stateless` and
`--allow-origin`, documented in `docs/cli.md`; `tests/test_mcp_http.py`; and
`scripts/lab10_remote.py`. The branch pins `fastmcp-slim[server]==4.1.3` (part 1's pin, on
`mcp` 2.3.0), and drops master's test that `src/` verifies no token and serves no MCP.

The verifier:

```python
class TokenVerifier:
    def verify(self, token: str, now: float | None = None) -> TokenCheck:
        try:
            decoded = jwt.decode(token, self.keys, algorithms=[self.algorithm])  # RS256 only
        except BadSignatureError:
            return TokenCheck(failed="signature", description="the signature does not verify")
        except (JoseError, ValueError, TypeError) as exc:
            # not a JWT, alg none or HS256, an unknown kid
            return TokenCheck(failed="malformed", description=f"not a usable token ({exc.error})")
        if str(decoded.header.get("typ", "")).lower() not in {"at+jwt", "application/at+jwt"}:
            return TokenCheck(failed="type", description="not an access token (typ)")
        claims = dict(decoded.claims)
        if claims.get("iss") != self.issuer:
            return TokenCheck(failed="issuer", ...)
        aud = claims.get("aud")
        if self.audience not in ([aud] if isinstance(aud, str) else aud or []):
            return TokenCheck(failed="audience", ...)
        if not isinstance(claims.get("exp"), int | float) or now > claims["exp"] + self.leeway_s:
            return TokenCheck(failed="expired", ...)
        ...  # nbf the same way
        return TokenCheck(claims=claims)
```

The guard's MCP-endpoint branch (Host, Origin and the metadata route come before it), shown as
status and challenge pairs for reading; the module sends Starlette responses and counts each
refusal by check:

```python
scheme, _, token = headers.get("authorization", "").partition(" ")
if scheme.lower() != "bearer" or not token.strip():
    return 401, 'Bearer scope="docs:search", resource_metadata="http://127.0.0.1:8430/.well-known/oauth-protected-resource/mcp"'
check = self.verifier.verify(token.strip())
if not check.ok:
    return 401, 'Bearer error="invalid_token", error_description="...", scope="docs:search", resource_metadata=...'
body = await _read_body(receive, headers, MAX_BODY_BYTES)   # 413 past 1 MiB
needed = required_scopes(body)          # {"docs:search"} for tools/call search_docs
if needed - check.scopes:
    return 403, 'Bearer error="insufficient_scope", error_description="...", scope="docs:search", resource_metadata=...'
scope["state"]["access_token_claims"] = check.claims      # for ScopeMiddleware
scope["user"] = AuthenticatedUser(self._access_token(token, check))   # the SDK binds sessions to it
await self.app(scope, _replay(body, receive), send)       # the body was read; hand it on
```

The guard logs which check failed with `sub`, `client_id` and `jti`, never the token.
`build_http_app(rt, config, keys)` builds part 1's server, adds the inner `ScopeMiddleware`,
takes `server.http_app(path=config.path, stateless_http=config.stateless)` and wraps it.
`./slop mcp --http` loads the issuer's public key set from `<data dir>/auth/jwks.json`.

Tests (`tests/test_mcp_http.py`, 26, in-process through Starlette's `TestClient`, which runs
the lifespan the session manager needs): one per row of the rejection table with the status,
the challenge and the check counted; the good token returning the guarded ranking; listing with
a scope-less token; the two tools' scopes kept apart; the Origin and Host refusals; the header
mismatch (400, `-32020`); the scope read from the body and from every member of a batch; the
metadata document; every listed tool's `_meta` scope matching what the guard enforces; the
inner check refusing a call sent straight to the MCP app; the verifier's leeway,
`alg: none`, a signed JWT that is not an access token (`typ`) and a token dated in the
future (`nbf`); the body cap (413 for a valid token, 401 first for none); a guard driven at the
ASGI level showing that no body message is read before the token holds and that reading stops
at the first chunk past the cap; and a handshake session opened by one principal refused (404)
to a token for another subject and to one for another client, then served to its opener.

`scripts/lab10_remote.py` starts two `./slop mcp --http` replicas and `./slop proxy` as
subprocesses, runs the tables and writes them as JSON; `--parts` picks which.

### Measurement

```sh
make qdrant-up
SLOP_QDRANT_URL=http://localhost:6333 ./slop ingest
./slop token --public-key > /dev/null
SLOP_QDRANT_URL=http://localhost:6333 uv run python scripts/lab10_remote.py --out lab10-remote.json
```

**Parity and latency.** Both replicas and the stdio server ran against the Qdrant server with
the corpus ingested (505 documents, 9,594 chunks). All 258 golden questions on each path, one
warm-up call per path, then the wall clock around each call; the reference is the ranking the
native tools see (the retriever's hits after the context guard).

| path | identical to the native ranking | per call, median | p95 |
|---|---|---|---|
| `Retriever.search()` in the process, then the context guard | (reference) | 35.7 ms | 39.4 ms |
| server in-process (fastmcp in-memory transport) | 258 of 258 | 36.2 ms | 40.4 ms |
| server over stdio (`./slop mcp` subprocess) | 258 of 258 | 38.2 ms | 41.9 ms |
| HTTP to one replica (`./slop mcp --http`) | 258 of 258 | 39.6 ms | 42.9 ms |
| HTTP through `./slop proxy` to two replicas | 258 of 258 | 41.3 ms | 44.8 ms |

Verifying one token on its own (3,000 times, same process) took 36 µs.

The HTTP path costs 3.9 ms per call at the median over the in-process search (35.7 ms, nearly
all of it embedding the query), and the proxy adds another 1.7 ms; the signature check is about
1% of the HTTP cost, so the rest is the socket, the JSON and the SSE framing. Stdio sits between
in-process and HTTP (2.5 ms). This table was measured before the guard moved its token check
ahead of the body read; the reorder changes no ranking and adds one small object per accepted
request, so it was not re-run. The three tables below ran on the final code.

**Rejections.** Each row sent 20 times through the proxy, so half land on each replica.

| request | status | `WWW-Authenticate` error, or body | refused | each replica |
|---|---|---|---|---|
| no token | 401 | none (`scope`, `resource_metadata` only) | 20 of 20 | 10 / 10 |
| not a JWT | 401 | `invalid_token`: not a usable token (decode_error) | 20 of 20 | 10 / 10 |
| untrusted key | 401 | `invalid_token`: the signature does not verify | 20 of 20 | 10 / 10 |
| wrong issuer | 401 | `invalid_token`: the token is from another issuer | 20 of 20 | 10 / 10 |
| no audience | 401 | `invalid_token`: the token is not for this resource | 20 of 20 | 10 / 10 |
| another server's audience | 401 | `invalid_token`: the token is not for this resource | 20 of 20 | 10 / 10 |
| a replica's own URL as audience | 401 | `invalid_token`: the token is not for this resource | 20 of 20 | 10 / 10 |
| expired | 401 | `invalid_token`: the token has expired | 20 of 20 | 10 / 10 |
| no scope | 403 | `insufficient_scope`: the token does not grant the scope this call needs | 20 of 20 | 10 / 10 |
| another tool's scope | 403 | `insufficient_scope`: the token does not grant the scope this call needs | 20 of 20 | 10 / 10 |
| foreign Origin | 403 | none (body `Forbidden Origin`) | 20 of 20 | 10 / 10 |
| `Mcp-Name` disagrees with the body | 400 | none (JSON-RPC error `-32020`) | 20 of 20 | 10 / 10 |
| body over the cap | 413 | none (body `request_too_large`) | 20 of 20 | 10 / 10 |
| good token | 200 | none (a result, not `isError`) | accepted 20 of 20 | 10 / 10 |

The replicas' own counters over the table: each ran 10 searches, 20 in all, which is the good
token's row and nothing else, so no refused request reached a retriever. Each counted the same
refusals by check: audience 30, scope 20, and 10 each for expired, issuer, malformed, no token,
origin, signature and too large. The header mismatch is the SDK's refusal, behind the guard, so
the guard counts it as accepted; it still ran no search.

**Sessions.** A stateful replica, a handshake-era session opened on each replica with
subject `alice`'s token, then the same `tools/call` on that session with other tokens, sent
to the replica directly; 20 requests per row, half per replica.

| on alice's session | status | count |
|---|---|---|
| another subject's token | 404 | 20 |
| another client's token | 404 | 20 |
| unknown session id | 404 | 20 |
| the opener's own token | 200 | 20 |

Searches on the replicas during this table: 10 on each, the opener's own row. Without the line
that hands the verified token on as `scope["user"]`, the matching unit test gets a 200 for
another subject's token: the SDK compares two empty principals and finds them equal.

**Replicas.** One client per cell, through the proxy, calling `search_docs` in a loop; a
failed call closes the client and the next attempt opens a new one.

| server | client | succeeded | requests per replica (8431 / 8432) | searches per replica |
|---|---|---|---|---|
| stateful | modern | 50 of 50 | 26 / 26 | 24 / 26 |
| stateful | handshake | 0 of 50 (all "Session not found") | 125 / 125 | 0 / 0 |
| stateless | modern | 50 of 50 | 26 / 26 | 24 / 26 |
| stateless | handshake | 50 of 50 | 27 / 26 | 26 / 24 |

Both replicas served every passing cell, by the proxy's counts and by their own search counters,
so no 50 of 50 came from one replica. In the failing cell every attempt ended on "Session not
found": 100 of its 250 requests were 404s, half on each replica, and no search ran on either.
The two requests in each modern cell beyond its 50 calls ran no search.

### The checkpoint questions, part 2

1. Both replicas accepted `http://127.0.0.1:8430/mcp`, the proxy's URL with the endpoint path,
   because that is the only address a client knows and so the only `resource` it can ask a
   token for. The row "a replica's own URL as audience" shows the other side of it: a token
   for `http://127.0.0.1:8431/mcp` was refused 20 of 20, on both replicas, with "the token is
   not for this resource". Had each replica checked its own URL instead, that row would pass
   on one replica and fail on the other, and every token a client could actually obtain (for
   the proxy) would fail on both.
2. A 403 from the guard, before the MCP app saw the request, with
   `WWW-Authenticate: Bearer error="insufficient_scope", ..., scope="docs:search",
   resource_metadata="..."`. The client learns that its token is valid (a 401 would mean
   otherwise), which scope to ask for, and where the authorization server's metadata is, which
   is everything a step-up needs, all in a form its HTTP layer can act on without the model.
   An `isError` tool result is text for the model; the client's OAuth machinery never sees it,
   so the only recovery is the model rephrasing the call, which fails the same way.
3. Stateful replicas with the handshake client: 0 of 50. The `initialize` answer
   creates the session in one replica's memory, and round robin sends the next request to the
   other replica, which has never heard of it and answers 404 "Session not found". Every
   modern request carries its version and capabilities in `_meta`, and the stateless switch
   stops the server from issuing a session, so the other three cells passed 50 of 50. Sticky
   routing on `Mcp-Session-Id` would have made that cell pass while both replicas live. It
   would not survive a restart: the sessions live in the replica's memory, so every client
   pinned to it gets 404 and has to start over, and the pinning skews load towards
   long-lived sessions. It also changes nothing for modern clients, which need no affinity.

### Gotchas, part 2

- fastmcp's `JWTVerifier` checks signature, issuer, audience and expiry correctly, but serves no
  Protected Resource Metadata and challenges with a bare `Bearer`; `RemoteAuthProvider` adds
  the metadata. Its `required_scopes` is a 401 for the whole endpoint, and a per-tool scope
  check answers HTTP 200: `require_scopes` hides the tool ("Unknown tool"), `AuthMiddleware`
  returns an `isError` result. None of them produces a 403 `insufficient_scope`.
- The SDK binds a handshake session to the principal in `scope["user"]` and nothing else. A
  guard of your own that verifies the token but does not set it gets sessions any valid token
  can use; the test for it opens a session as one subject and calls it as another.
- Read the body after the token. The first version of the guard read it first (to find the
  tool's scope for the challenge), which let a caller with no token make a replica buffer
  whatever it sent.
- The proxy buffers too. `./slop proxy` reads a body whole before forwarding it, so the
  replicas' cap protected the replicas and not the front door; the proxy now refuses a body
  over 1 MiB with a 413 of its own (no `X-Upstream`). The "body over the cap" row above was
  measured before that, so on a rerun through the proxy it is the proxy's 413, both
  replicas' "too large" counters stay at 0, and the replicas' own cap needs that row sent to
  a replica directly.
- The pinned SDK's Host and Origin protection is off unless asked for. The guard does its own,
  and a request with no `Origin` must pass, or every non-browser client is refused.
- Starlette's `TestClient` runs the app's lifespan only as a context manager; without it the
  session manager is not started and every request raises `RuntimeError` (its task group
  "was not initialized").
- The embedded index admits one process: two replicas, and a stdio server next to them, need the
  Qdrant server.
- A handshake-era request has no `Mcp-Name`, so a scope check keyed on it would let that client
  call any tool with any valid token.

### What to try next, part 2

- The stretch goal, which this solution does not include: a client-credentials token endpoint
  with RFC 8707's `resource`, authorization-server metadata, the MCP-backed engine discovering
  it from the 401, the eval diff over HTTP through the proxy, and the step-up round trips.
- Serve the key set at the issuer's JWKS URL and let the replicas fetch and cache it, then
  rotate the key and measure how long a replica keeps accepting the old one.
- Put a TLS-terminating proxy with a real host name in front (`./slop proxy` speaks plain HTTP
  only), and check that the audience, the metadata `resource` and the `Host` allow-list all
  move together.
- Rate-limit refused requests per client address, so a client that keeps sending bad tokens
  costs a replica a counter, not a signature check.

## Changelog

- 2026-10-22: `_build_agent()` now takes the engine's `output_type()` (the hook the
  structured-output lab added), so the engine snippet passes it and `MCPAgentEngine` uses it
  instead of repeating `[ToolOutput(Answer), str]`. `load_dataset` is imported from
  `slop_academy.evals.datasets`, where it is defined.
- 2026-11-19: notes for part 2 added (the HTTP server as a resource server with scoped,
  audience-bound tokens, the rejection and session tables, and two replicas behind a
  round-robin proxy). Part 1's figures are unchanged.
