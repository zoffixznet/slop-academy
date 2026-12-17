# Lab 55: serve the adk engine as an A2A agent and call it from LangGraph

## Goal

Put the `adk` engine behind the Agent2Agent (A2A) protocol and use it from a different
framework. Serve the engine's guarded Workflow as an A2A server with ADK's own adapter. Give it
an agent card a stranger could act on. Then write a LangGraph engine, `lg-a2a`, that sends each
question to the remote agent and turns the reply back into an `EngineResult`. The measure:
run the same golden and red-team cases through the local `adk` engine and through `lg-a2a`,
then show with the paired diff what the network hop costs in latency and what it loses. A
remote agent that only sends text back loses the citations, so its `citations_valid` and
retrieval metrics drop to nothing.

## Time and requirements

- About 5 hours hands-on. Unattended GPU time is about 20 minutes: two golden runs of 30
  cases and two red-team runs, all with the budgeted chat model.
- GPU: only the eval runs and the smoke test of the server. The server holds the chat and
  embedding models and the client loads none, so the footprint is the usual one. Point the
  server and the eval process at the same settings, or the second one loads its own models
  next to the first.
- Dependency: `a2a-sdk[http-server]==1.3.0`. It is light (an HTTP server and protobuf types),
  but it is not a dependency of the app, so add it as an optional extra rather than to the main
  list: `uv add --optional a2a "a2a-sdk[http-server]==1.3.0"`, then `uv sync --extra a2a`.
  ADK 2.14.1 accepts both the 0.3 and 1.x lines of the SDK
  (`google/adk/a2a/_compat.py` picks one at import time). Check which one you got before you
  copy an example from the web, because the types changed from pydantic models to protobuf
  messages between them.

## Before you start

- [Tool protocols](../field-guide/tool-protocols.md): "Design trade-offs and alternatives",
  in particular "stdio vs. HTTP, and who owns the index" and "A2A vs. a local sub-agent". The
  first explains why the server and the eval process cannot both open the embedded index.
- [Google ADK](../field-guide/google-adk.md): "The Workflow: guard, retrieve, run the agent,
  validate, retry or finalize" and "`adk web`". An A2A server drives the Workflow the way
  `adk web` does, and it inherits the same one-question-at-a-time limit.
- [Multi-agent orchestration](../field-guide/multi-agent-orchestration.md), for delegation
  between agents and what crosses the boundary.
- Walkthrough: [adk](../field-guide/walkthroughs/adk.md), "The workflow" and "Guard verdicts",
  to know which node produced each event the A2A client will see.
- Reading guides: [Google ADK](../field-guide/reading-the-source/google-adk.md), items 1, 13
  and 14 (the runner, the Workflow loop and function nodes), and
  [LangGraph](../field-guide/reading-the-source/langgraph.md) for the client side.
- Design rationale: [the shared Engine interface](../design-rationale.md#the-shared-engine-interface),
  which is what `lg-a2a` has to honour for the eval harness to score it.
- [Tool protocols](../field-guide/tool-protocols.md#a2a-delegating-to-a-remote-agent): "A2A:
  delegating to a remote agent", for the card, tasks and parts, what exposing the study
  workflow changes (the call cap, concurrency, what crosses the wire, sessions) and what to
  measure.
- Related labs: [10](10-mcp-search-docs.md) (the same retriever behind MCP; MCP moves a tool,
  A2A moves a whole agent) and [13](13-multi-agent-orchestration.md) for agents calling agents
  inside one process.

## Background

MCP exposes tools: the caller's model decides when to call `search_docs` and reads the
result. A2A exposes an agent: the caller sends a message and gets back a task that moves
through states (`submitted`, `working`, `input-required`, `completed`, `failed`) and ends with
artifacts. The remote agent does its own retrieval, guarding and retrying, and the caller
never sees its prompt or its tools. The A2A spec is built around three things: an agent card
at `/.well-known/agent-card.json` that says what the agent can do (its skills and input and
output modes); a JSON-RPC endpoint for sending a message and for its streaming variant
(`SendMessage` and `SendStreamingMessage` in the 1.x protocol, `message/send` and
`message/stream` in 0.3); and the task model, with status
updates and artifacts sent back while the agent works.

ADK ships both ends. `to_a2a()` in `google/adk/a2a/utils/agent_to_a2a.py` wraps a `BaseAgent`
or a `Workflow` in a Starlette app, with a runner, in-memory session and task stores and an
agent card built from the agent. It takes `agent_card=` for a card you write yourself,
`runner=` for one you built, and `agent_executor_factory=` to control how each request is
executed. `A2aAgentExecutor` in `google/adk/a2a/executor/` turns each ADK event into A2A
status updates and artifacts through the converters in `google/adk/a2a/converters/`.
`RemoteA2aAgent` is the client side for ADK callers. This lab uses LangGraph as the client
instead, so the client sees only the protocol, never ADK's own types.

The thing to serve is `ADKEngine(rt).workflow`, the object `adk web` serves. Driven directly,
its first node begins the run (`ADKEngine.begin()`), and `finalize` ends it with a message
built by `ADKEngine.final_parts()`. By default that message is the answer text alone. An A2A
client gets that message as the task's artifact and nothing else, so citations, retrieved
chunks and guard verdicts never leave the server. `final_parts()` is there to override.
`tests/test_lab_hooks_55_57.py` shows an override whose extra part reaches the end of a
directly driven run.

Some of what you will hit is described in the field guide and some is not. ADK labels its
whole A2A layer experimental and warns about it on every request. The automatic agent card
describes the Workflow's internal nodes as its skills. Every A2A request runs on the one
shared `ADKEngine`. And the client receives more events than the final artifact.

## Where to work

- The server: a module of your own in `src/slop_academy/` (say `a2a_server.py`) that
  builds the runtime and an `ADKEngine` from the settings (as
  `src/slop_academy/engines/adk/web/slop_study/agent.py` does) and passes `.workflow` to
  `to_a2a()`, plus a way to start it: a `./slop a2a serve` command or a Makefile target that
  runs uvicorn. Bind to localhost.
- The agent card: name, description, version and one skill that describes what the agent
  answers and what it refuses, with examples. Build it with the SDK's types and pass it as
  `agent_card=`. Check `/.well-known/agent-card.json` with curl before writing any client.
- The structured result: override `final_parts()` in an `ADKEngine` subclass so the final
  message also carries the run's `EngineResult` (it is a pydantic model, so
  `model_dump(mode="json")` and `model_validate()` round-trip it). Read
  `convert_genai_part_to_a2a_part()` in `google/adk/a2a/converters/part_converter.py` before
  you choose the part type: some genai parts become A2A data parts, and others go out as text
  or files.
- The client: a new engine module in `src/slop_academy/engines/` (say `lg_a2a.py`), a LangGraph
  graph with a node that sends the question through the SDK client
  (`a2a.client.create_client(url)`, then `client.send_message()` with a `SendMessageRequest`),
  collects the stream until the task completes, and builds an `EngineResult`. Register it in
  `REGISTRY` in `src/slop_academy/engines/base.py` as `lg-a2a`. The server's URL is a new
  setting (`SLOP_A2A_URL`) in `src/slop_academy/config.py`.
- Tests: no network in unit tests. Serve the app in process through `httpx.ASGITransport`, or
  test the client node against canned stream responses, and test the server side with the
  scripted ADK model from `tests/test_engine_adk.py`.

## Hints

- Start the server in one shell and run the evals from another. Both processes need the
  index, and the embedded Qdrant store refuses a second process. Use `make qdrant-up` and
  `SLOP_QDRANT_URL` for both, or keep the client from opening the store at all.
- Read the stream before you parse it. Print every event the client gets for one question:
  the first task, each status update and the final artifact. Some of those events are not the
  final answer, and one of them may be text the output guard never checked.
- Concurrency: `to_a2a()` gives every request its own session and invocation, but your
  `ADKEngine` is one object. Send two questions at once and look at what comes back. The fixes
  are the ones the field guide gives for `adk web`: per-invocation state, a lock, or one engine
  per request through `agent_executor_factory`.
- The remote agent's `EngineResult` comes from another process: its `latency_s` does not
  include the hop. Time the whole call on the client and keep both numbers. The hop is the
  difference.
- Treat what comes back as untrusted. The client should check that the data part parses, that
  every citation's chunk id is among the returned chunks, and that the status is one it knows.
  It should not take the server's word for `answered`.
- Keep the A2A types straight between SDK lines: 1.x uses protobuf messages (`HasField`,
  `WhichOneof`), 0.3 uses pydantic models with a `root`. `a2a.helpers` has
  `new_text_message()` and `get_stream_response_text()` for 1.x, which hide some of it.

## Eval command

```sh
./slop eval run -e adk -d golden -n 30 --no-judge -x lab55-adk-local --note "in process"
./slop eval run -e lg-a2a -d golden -n 30 --no-judge -x lab55-a2a-text --note "text part only"
./slop eval run -e lg-a2a -d golden -n 30 --no-judge -x lab55-a2a-data --note "EngineResult as a data part"
./slop eval diff <lab55-adk-local run> <lab55-a2a-text run>
./slop eval diff <lab55-adk-local run> <lab55-a2a-data run>
./slop eval run -e adk -d redteam -x lab55-adk-redteam
./slop eval run -e lg-a2a -d redteam -x lab55-a2a-redteam
./slop eval history -p lab55-
```

Report the paired difference for `citations_valid`, `hit@5`, `refusal_correct` and
`mean_latency_s` between the local engine and each remote variant. Then report the red-team
`verdict_match` both ways: a guard verdict that does not survive the hop is a finding. The
text-only variant should lose the citation and retrieval metrics completely. The data-part
variant should match the local engine on everything except latency. If it does not, explain
why.

## Stretch goal

Serve the screener instead of an engine. A screener session is multi-turn: the agent asks, the
candidate answers, the agent grades. That maps onto A2A's `input-required` state, where the
task pauses until the client sends the next message with the same task and context ids. Keep
the session in the screener's own progress database and let the A2A context id find it. Then
drive two sessions at once from a script and check that their grades do not mix.

## Checkpoint questions

1. The automatic agent card listed the Workflow's nodes (`guard_input`, `retrieve`,
   `validate`) as skills. What should a card say instead, and what would a calling agent do
   with the card you wrote that it could not do with the generated one?
2. Before the final artifact, the client received status updates with text in them. Which node
   produced each one, and did the output guard see that text before it left the server? What
   would you change so that only guarded text crosses the boundary?
3. When is an A2A hop worth its cost over calling the engine in process, or over exposing
   `search_docs` through MCP as in lab 10? Answer with your latency numbers and with who owns
   the guards in each design.

---

Solution notes: [solutions/55-a2a-agent.md](solutions/55-a2a-agent.md). Open them only after attempting the lab.
