# Walkthrough: the `adk` engine

The same question as the [chain walkthrough](chain.md), through
`src/slop_academy/engines/adk/engine.py:ADKEngine`: a Google ADK `Agent` with a `search_docs`
tool, run inside an ADK 2.x graph `Workflow`, with the guardrails wired into ADK's native
callbacks. The model is reached through LiteLLM (`ollama_chat/<tag>`), so the trace has one
more layer than the others.

```sh
uv run python scripts/capture_trace.py adk \
  "How do you pause a LangGraph graph to wait for human input, and how do you resume it?"
```

## The workflow

```text
START -> guard_input -(ok)-> retrieve -> slop_study_agent -> validate -(done)-> finalize
              |(blocked)-> refuse -> finalize                     ^          |
                                                                  +-(retry)--+
```

Built by `src/slop_academy/engines/adk/agent.py:build_workflow`; the function nodes are
`build_workflow.guard_input`, `build_workflow.retrieve`, `build_workflow.validate`,
`build_workflow.refuse` and `build_workflow.finalize`. The agent node is the `Agent` from
`src/slop_academy/engines/adk/agent.py:build_agent`, with three callbacks:
`build_agent.before_model_callback` (an input-guard fallback for when the agent runs without
the workflow, as under `adk web`), `build_agent.before_tool_callback` (length and injection
checks on a model-written search query) and `build_agent.after_model_callback` (counts the
call and its tokens, and scans the reply for the system-prompt canary).

## The trace

```text
engine.answer                              0ms  2464ms  status=answered llm_calls=1 tool_calls=0 retries=0
  invocation [slop_academy]                4ms  2460ms  (the Runner)
    guard.input                            9ms     0ms  all pass
    retrieval                             10ms    99ms  k=5 hits=5
    guard.context                        109ms     1ms  indirect_injection: pass
    agent_run [slop_study_agent]         115ms  2345ms
      call_llm                           160ms  2299ms  prompt=1623 completion=229 tokens
        acompletion                      161ms  2297ms  (LiteLLM's provider call)
    guard.output                        2462ms     0ms  all pass
```

The Google ADK instrumentor records the runner (`invocation`), the agent (`agent_run`) and the
model call (`call_llm`, which holds the token counts); LiteLLM's instrumentor adds
`acompletion` under it, the request as it actually left for Ollama. Workflow function nodes get no spans of their own, so `guard_input`,
`retrieve` and `validate` are visible only through the app spans they open (`guard.input`,
`retrieval`, `guard.output`) and through the result's step list (`input_guard`, `retrieve`,
`validate`, `output_guard`, `finalize`).

1. **`invocation`** is `Runner.run_async` in SSE streaming mode, started from
   `ADKEngine._events` with a fresh in-memory session per question. `ADKEngine.stream` reads
   its events through `src/slop_academy/engines/streaming.py:drive`, which runs the async
   iterator in one task on a per-thread event loop, since the engine interface is
   synchronous; `ADKEngine.answer` drains that stream.
2. **`guard.input`** comes from the `guard_input` node, which also calls `ADKEngine.begin` to
   reset the per-run state and sets `input_guard_ran` so the agent's `before_model_callback`
   does not check the same question a second time. It routed `ok`.
3. **`retrieval` and `guard.context`** come from the `retrieve` node. It always searches
   before the agent runs: small local models often skip a search tool and refuse from an empty
   context, so the agent starts with excerpts and keeps `search_docs` for follow-ups. The node's
   output, the `<documents>` block plus the question, becomes the agent's user message.
4. **`agent_run` and `call_llm`:** one model call. The model had the excerpts it needed and
   did not call `search_docs` (`tool_calls=0`), so `before_tool_callback` never ran.
   `after_model_callback` counted the call and ran the canary check on the reply, which is why
   this run has twelve verdicts, not eleven: `prompt_leak` appears once from the callback and
   once from the output guard.
5. **`validate`** (no span) parsed the reply with `Answer.model_validate_json` after stripping
   any code fence, then ran `citation_problems`: no problems, so it called `RunState.finish`
   (the `guard.output` span) and routed `done`. On a problem it would route `retry` back to the
   agent with the excerpts, the question and `retry_feedback` as a fresh message, since each
   agent visit starts a new turn without the earlier history.
6. **`finalize`** copies the final step list onto the result and emits the answer text as the
   workflow's output, which is what `adk web` shows.

## The prompt the model saw

```text
[system]  SYSTEM_PROMPT
          + "Documentation excerpts retrieved for the question come with it. If they are not
             enough, call the search_docs tool with a focused query before answering."
          + 'Respond with JSON matching this shape: {"answer": str, "citations":
             [{"chunk_id": str, "quote": str}], "refused": bool}'
[user]    <documents> five <doc> blocks </documents>

          Question: How do you pause a LangGraph graph to wait for human input, ...
tools:    search_docs(query: str)
```

Unlike the chain and langgraph engines, nothing constrains the decoding here: the JSON shape is
only asked for in the prompt (`src/slop_academy/engines/common.py:ANSWER_FORMAT_HINT`). The
comment at the end of `build_agent` explains why `output_schema` is not set: Ollama does not
enforce a schema while tools are in the request, so the engine validates explicitly instead.
The `acompletion` span's `llm.invocation_parameters` shows exactly that: a `tools` list and no
response format.

## Guard verdicts

All twelve `pass`: five input checks, the context check, the callback's canary check, and the
output guard's `schema`, `prompt_leak`, `citations`, `grounding` and `pii`.

## Where the time went

| Part | Time | Share |
|---|---|---|
| Runner and session setup, input guard | about 10 ms | 0% |
| Retrieval and context guard | 100 ms | 4% |
| ADK agent overhead before the model call | about 45 ms | 2% |
| The one model call (LiteLLM to Ollama) | 2297 ms | 93% |
| Validate, output guard, finalize | about 5 ms | 0% |
| Total | 2464 ms | |

The fastest run of the five on this question: one model call with the excerpts already in the
prompt, and a shorter answer than the chain engine wrote. The gap between `agent_run` starting
and `call_llm` starting is ADK building the request (instructions, tool declarations); LiteLLM
adds only a couple of milliseconds on top of the HTTP call.

## Changing the behaviour

- **Retrieve first or let the model search:** the `retrieve` node in `build_workflow`. Remove
  the edge `(retrieve, agent)` in favour of `(guard_input, {..., "ok": agent})` and the agent
  must call `search_docs` itself; `before_tool_callback` then shows up in the verdicts.
- **What the model is told:** `src/slop_academy/engines/adk/agent.py:TOOL_INSTRUCTION` and
  `src/slop_academy/engines/common.py:ANSWER_FORMAT_HINT`, combined in
  `src/slop_academy/engines/adk/agent.py:_instruction`.
- **Retry budget:** `SLOP_OUTPUT_RETRIES`, checked against `run.usage.retries` in `validate`.
- **Guard placement:** the three callbacks in `build_agent`. A `before_model_callback` that
  returns an `LlmResponse` skips the model call entirely; an `after_model_callback` that
  returns one replaces the model's reply, which is how a canary leak becomes a refusal.
- **Tolerating fenced JSON:** `src/slop_academy/engines/adk/agent.py:_strip_code_fence`.
