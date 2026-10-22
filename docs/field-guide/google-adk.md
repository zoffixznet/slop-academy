# Google ADK

## The concept

Google's Agent Development Kit (ADK) 2.x has two layers. An `Agent` is a model plus tools
plus callback hooks at fixed points in the model/tool call cycle
(`before_model_callback`, `before_tool_callback`, `after_model_callback`,
`after_tool_callback`), run through a `Runner` bound to a `session_service`. ADK 2.0 added a
graph-based **Workflow** runtime on top of that: a `Workflow` is a directed graph where
agents, tools and plain functions are all nodes, wired together with `edges`; a router node
returns an `Event(route=...)` and the edge table maps that route value to the next node. Each
node's return value becomes the next node's input. A `Runner` can drive either a bare `Agent`
or a `Workflow` (anything that subclasses `BaseNode`) the same way.

## Where this repo uses it

### The Agent: a search tool and three native callbacks

`src/slop_academy/engines/adk/agent.py`'s `build_agent()` constructs the `Agent`:

```python
return Agent(
    name="slop_study_agent",
    model=model,
    instruction=_instruction(engine.rt.guardrails),
    tools=[search_docs],
    before_model_callback=before_model_callback,
    before_tool_callback=before_tool_callback,
    after_model_callback=after_model_callback,
)
```

`search_docs` is a plain function tool that calls the shared `Retriever`, merges new hits
into the run's accumulated retrieved set (deduped by chunk id), and returns formatted
context. The three callbacks are where the guardrail layer plugs into ADK's own mechanism
rather than wrapping the agent from outside:

- `before_model_callback` is a fallback input guard for when the bare `Agent` runs without
  the Workflow: returning a non-`None` `LlmResponse` short-circuits the model call. Inside the
  Workflow, the `guard_input` node is the operative input guard (a blocked question routes to
  `refuse` and costs zero model calls), and it marks the question as checked so the callback
  doesn't run the same checks again.
- `before_tool_callback` validates `search_docs`'s `query` argument (length, then an
  injection scan) before the tool runs, and can substitute a rejection message for the tool's
  real return value.
- `after_model_callback` counts the model call, records token usage from
  `llm_response.usage_metadata`, and scans the response text for the system-prompt canary,
  substituting a safe refusal (as a fresh `LlmResponse`) if it leaked.

### The Workflow: guard, retrieve, run the agent, validate, retry or finalize

`build_workflow()` wires a six-node graph:

```python
return Workflow(
    name="slop_study_workflow",
    edges=[
        (START, guard_input),
        (guard_input, {"blocked": refuse, "ok": retrieve}),
        (retrieve, agent),
        (refuse, finalize),
        (agent, validate),
        (validate, {"done": finalize, "retry": agent}),
    ],
)
```

`guard_input` returns `Event(route="blocked" | "ok", output=...)`. `retrieve` is a
deterministic function node that always pre-fetches excerpts before the agent runs, because
small local models often skip the search tool and refuse from an empty context; `search_docs`
stays available for follow-up searches. This is also why the ADK engine makes fewer LLM calls
than the other agentic engines. `validate` parses the agent's final text as JSON against the
`Answer` schema, runs the same citation checks every other engine runs
(`citation_problems()` from `citations.py`), and routes to `"retry"` (loop back into the
agent with the validation problem as feedback, bounded by `settings.output_retries`) or
`"done"`. ADK 2.9.1 rejects two routes from one node to the same target ("Duplicate edge
found"), so success and a spent retry budget share the single `"done"` route. The agent node itself is a node in this
graph, not a separate framework object being driven from outside it. `finalize` reads
whatever `engine.final` was set to by whichever terminal node ran (`refuse` or `validate`)
and returns the text ADK expects as the workflow's output.

`src/slop_academy/engines/adk/engine.py`'s `ADKEngine` owns the per-run state the callbacks
and node closures read and write (`self.run`, `self.final`, `self.input_guard_ran`,
`self.canary_leak`, all reset by `begin()`, which `answer()` calls, or the `guard_input` node
when the graph is driven directly), builds the `Agent` and `Workflow` once in `__init__`, and
drives one question through a `Runner`. The message it sends is already PII-redacted, because
ADK's instrumentation records the runner's input on the trace; the `guard_input` node still
checks the original question:

```python
self.runner = Runner(app_name=APP_NAME, node=self.workflow, session_service=self.session_service)
...
async for _event in self.runner.run_async(user_id="study", session_id=session.id, new_message=message):
    pass  # the run's outcome is collected on self.final by the workflow's own nodes
```

### `output_schema` was deliberately left unset

`build_agent()`'s comment explains the choice. In ADK 2.9.1, `output_schema` and tools can be
combined on one agent. `LiteLlm` reports `output_schema_and_tools=True`, so ADK would send the
schema with the request, but Ollama does not enforce a JSON schema while tools are in the
request (the same limit the PydanticAI engine works around), so the schema would promise more
than the model delivers. For a model that reports `False` (the default for a plain `BaseLlm`)
ADK instead injects a synthetic "set model response" tool; a test fake can opt out of that by
overriding `BaseLlm.capabilities` to return `LlmCapabilities(output_schema_and_tools=True)`.
Instead, the agent is prompted for the exact JSON shape (`ANSWER_FORMAT_HINT`, from
`engines/common.py`) and the Workflow's `validate` node parses and checks it explicitly, with
a bounded retry, the same guarantee the other engines get some other way.

### Local models through LiteLLM

`src/slop_academy/llm.py`'s `adk_model()` builds the Ollama connector as
`LiteLlm(model=f"ollama_chat/{settings.ollama_tag(spec.name)}", api_base=..., think=False,
...)`. The `ollama_chat/` prefix (not `ollama/`) is what routes LiteLLM through Ollama's
chat-completions-shaped endpoint with correct tool-calling and context handling; `think=False`
disables Qwen3's thinking mode over that path.

### `adk web`

`src/slop_academy/engines/adk/web/slop_study/agent.py` exposes `root_agent`, built from
`Settings` (the same configuration the CLI reads) by constructing an `ADKEngine` and taking
its `.workflow`. `root_agent` is a `Workflow`, not a bare `Agent`, because ADK 2.9.1's agent
loader accepts any `BaseNode` (which `Workflow` subclasses) as the root, so the guarded graph
runs under `adk web` exactly as it does everywhere else, not a stripped-down agent-only
fallback. Building it does not itself talk to Ollama (constructing the `Agent`/`Workflow`
graph and the LiteLLM model object is pure Python); answering a question through the web UI
does reach the configured Ollama server and vector store. Launch with `make adk-web`, which
keeps the dev UI's sessions in memory rather than writing them next to the source.

`adk web` serves one question at a time. The per-run state (`run`, `final`,
`input_guard_ran`, `canary_leak`) lives on the one shared `ADKEngine`, so two browser
sessions asking at the same moment would overwrite each other's run. The idiomatic ADK fix
is per-invocation state: keep it in a dict keyed by `ctx.invocation_id` (callbacks and tools
see the same id through their context) or in `ctx.state` under `temp:` keys.

## Design trade-offs and alternatives

**A Workflow graph vs. a bare `Agent`.** A bare `Agent` alone can't express "validate the
output and loop back on failure" or "route around a blocked input without ever calling the
model" as a first-class part of its own structure; those become ad hoc Python around the
`Runner` call instead. Wrapping the agent inside a small `Workflow` (guard, agent, validate,
finalize) makes that control flow a visible part of the graph, the same argument LangGraph
makes for corrective RAG, expressed through ADK's own graph primitive instead of LangGraph's.

**ADK vs. LangGraph vs. PydanticAI vs. LangChain's `create_agent`**, for the same study-agent
task, is the whole point of building all four against one `Engine` interface: ADK's callback
model (`before_model_callback` et al.) is close in spirit to `create_agent`'s middleware
hooks, its Workflow graph is close in spirit to LangGraph's `StateGraph`, but the concrete
mechanics (how a route is chosen, how output validation loops back, how a blocked call
short-circuits) differ enough between all four that only reading each one's actual code shows
the real trade-offs. See the other engine pages for the direct comparison.

## Gotchas actually hit in this codebase

- **`output_schema` plus tools isn't enforced on Ollama.** ADK passes the schema through
  when the model reports `output_schema_and_tools=True` (as `LiteLlm` does), but Ollama
  ignores a JSON schema while tools are in the request. Prompted JSON plus explicit validation
  in the `validate` node is what actually holds the model to the shape.
- **Check the input once per run.** The `guard_input` node sets `engine.input_guard_ran`, and
  `before_model_callback` only checks when it's unset (the bare `Agent` without the
  Workflow), and then only on the first model call: later calls in the same run (after a tool
  call, or a validation retry) are not fresh user input. Without the node setting that flag,
  every question would run the input checks, and the optional Llama Guard classifier, twice.
- **A response part can be a thinking trace, not the real answer.** `_response_text()` skips
  any part with `.thought` set when assembling the visible text of a model response, so a
  thinking model's reasoning trace doesn't get parsed as the answer or scanned in place of it.
- **The `ollama_chat/` prefix is not interchangeable with `ollama/`.** `adk_model()` builds
  the LiteLLM connector with `ollama_chat/`, the prefix that routes through Ollama's
  chat-completions endpoint with correct tool-calling and context handling.
- **Models sometimes wrap JSON in a markdown fence anyway.** `_strip_code_fence()` in
  `agent.py` tolerates a ```` ``` ````-wrapped response despite the prompt asking for plain
  JSON, before handing it to `Answer.model_validate_json()`.

## Questions you should be able to answer

- **Tell me about something you built with Google ADK.** A study-answering agent with a
  retrieval tool and guardrails wired through ADK's native callback hooks
  (`before_model_callback`, `before_tool_callback`, `after_model_callback`), run inside a 2.x
  graph Workflow (guard input, retrieve, run the agent, validate and retry the structured
  output, finalize) rather than as a bare agent loop.
- **What's new in ADK 2.0?** A graph-based Workflow runtime: agents, tools and plain
  functions become nodes in an explicit graph with routing, retries, and human-in-the-loop
  support, alongside the existing `Agent`/callback model from 1.x.
- **How do you run a local model through ADK?** Through the LiteLLM connector
  (`google.adk.models.lite_llm.LiteLlm`), with the `ollama_chat/<model>` prefix pointed at
  `OLLAMA_API_BASE`, since that's the prefix that routes tool calls and context correctly
  against Ollama.
- **How do ADK's callbacks compare to LangChain middleware or LangGraph nodes?** All three
  are native hook points for cross-cutting behavior (guardrails, usage tracking) at fixed
  points in a model/tool call cycle; ADK's are named callbacks on the `Agent`
  (`before_model_callback` and friends) rather than either a middleware stack or graph nodes,
  and a short-circuit is expressed by returning a non-`None` response from the callback
  rather than routing to a different node.
- **Why didn't you set `output_schema` on the agent?** The agent also has a search tool, and
  Ollama doesn't enforce a JSON schema while tools are in the request, so the schema would be
  a promise the model doesn't keep. Prompting for the JSON shape and validating it explicitly
  in the Workflow's `validate` node, with a bounded retry, is the check that actually holds.
  (Test fakes aren't the reason: a `BaseLlm` subclass can declare
  `LlmCapabilities(output_schema_and_tools=True)` through its `capabilities` property.)
- **How do you test an ADK agent without hitting a real model?** A `BaseLlm` subclass that
  replays a scripted sequence of `LlmResponse` objects from `generate_content_async`, injected
  through the engine's `model` constructor argument, drives both the `Agent` and the
  `Workflow` exactly as a real model would, with no network involved.
