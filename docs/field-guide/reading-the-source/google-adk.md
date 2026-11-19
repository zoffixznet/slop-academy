# Reading the source: Google ADK

Read against `google-adk==2.14.1` (with `google-genai==2.34.0` for the `types` it builds on).
Paths are relative to site-packages
(`uv run python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])'`). The
package is wide (A2A, live audio, evaluation, deployment CLIs, many integrations); the parts
below are the ones that decide how an agent run behaves.

## The model to hold while reading

Everything that happens in ADK is an `Event` appended to a `Session`. A `Runner` takes a new
user message, opens an `InvocationContext`, runs the root agent (or, in 2.x, any node, since
`BaseAgent` now extends the workflow `BaseNode`) and persists every non-partial event the
agent yields through the session service. State changes are not assignments: they ride on
`event.actions.state_delta` and are applied when the event is appended. An `LlmAgent`'s
behavior is a *flow*: a loop of "one LLM call" steps, each built by a pipeline of request
processors, wrapped in plugin callbacks and then agent callbacks, ending when an event is a
final response. The 2.x `Workflow` is a separate orchestrator: an event-driven graph
scheduler that starts nodes as their triggers arrive and routes on the `route` a node's event
carries.

## Reading order

1. `google/adk/runners.py`, `Runner.run_async`, `_exec_with_plugin`,
   `_append_new_message_to_session`.
   The outer loop. Note the four plugin stages in `_exec_with_plugin` (before-run with early
   exit, `on_event` before persisting, append unless `partial`, after-run only on success)
   and that unhandled errors notify plugins and re-raise. `run()` is a sync wrapper that runs
   the async generator in a thread. `_find_agent_to_run` explains which agent answers when a
   session already has history (transfers persist across turns).
2. `google/adk/events/event.py` and `google/adk/events/event_actions.py`.
   `Event` (author, `invocation_id`, `branch`, `partial`, content) and
   `is_final_response()`, the condition every loop in ADK stops on: no function calls, no
   function responses, not partial (plus the escape hatches `skip_summarization` and
   long-running tools). `EventActions` carries `state_delta`, `artifact_delta`,
   `transfer_to_agent`, `escalate` and the 2.x `route`.
3. `google/adk/sessions/base_session_service.py`, `append_event`, then
   `google/adk/sessions/state.py` and `google/adk/sessions/in_memory_session_service.py`.
   How `state_delta` is applied, how `temp:` keys are dropped before persisting, and the
   `app:` / `user:` prefixes that scope state beyond one session. The in-memory service shows
   the storage split between session, user and app state.
4. `google/adk/agents/base_agent.py`, `BaseAgent.run_async`, `_handle_before_agent_callback`,
   `_handle_after_agent_callback`.
   The agent lifecycle wrapper: a before-agent callback that returns content skips the agent
   entirely, then `_run_async_impl`, then the after-agent callback.
5. `google/adk/agents/llm_agent.py`, `LlmAgent`.
   Read the fields as a feature list (`instruction`, `tools`, `output_schema`, `output_key`,
   `include_contents`, the six model and tool callbacks), then `_run_async_impl`, `_llm_flow`
   (a `SingleFlow` when transfers are impossible, an `AutoFlow` otherwise), the
   `canonical_*` methods that normalise "one callback or a list" and "string or provider",
   and `__maybe_save_output_to_state` (how `output_key` turns the final text into a
   `state_delta`).
6. `google/adk/flows/llm_flows/base_llm_flow.py`, `BaseLlmFlow.run_async`,
   `_run_one_step_async`, `_preprocess_async`, `_call_llm_async`, `_postprocess_async`,
   and the module-level `_handle_before_model_callback`.
   The agent loop: `run_async` repeats `_run_one_step_async` until the last event is a final
   response. One step builds an empty `LlmRequest`, lets every request processor fill it,
   checks whether a paused run should resume or replay function calls (`decide_step_resume`),
   calls the model, then post-processes and executes function calls. In
   `_handle_before_model_callback`, plugins run first and the first truthy return wins
   (`_stop_on_truthy`): returning an `LlmResponse` skips the model call. That is the hook the
   guardrails use.
7. `google/adk/flows/llm_flows/single_flow.py`.
   `_create_request_processors` is the request pipeline in order: basic config, auth,
   tool confirmation, instructions, identity, compaction, the Interactions chain id,
   contents (the conversation history), context cache, planning, code execution, output
   schema. Open
   `google/adk/flows/llm_flows/instructions.py` and
   `google/adk/flows/llm_flows/contents.py` from here: the second decides which past events
   the model sees, including how other agents' turns are rewritten as context.
8. `google/adk/flows/llm_flows/prompt/_schema.py`, `_OutputSchemaRequestProcessor`.
   When the model does not report `output_schema_and_tools` (the plain `BaseLlm` default,
   and what `LiteLlm` reports for an Ollama model), an agent with both `output_schema` and
   tools gets a `set_model_response` tool and an instruction to call it. When it does, the
   processor returns early and the schema goes on the request next to the tools. Pair this
   with `LiteLlm.capabilities` (item 11).
9. `google/adk/flows/llm_flows/functions.py`, then
   `google/adk/flows/llm_flows/tools/_caller.py`, `_execute_single_prepared_call`, and
   `google/adk/flows/llm_flows/tools/_batch_executor.py`.
   `functions.py` is now a facade that re-exports these from the `tools/` package.
   Tool execution: function calls from one response run concurrently as asyncio tasks
   (`_gather_or_cancel`). A sync function tool, though, is called directly on the event loop
   (`FunctionTool._invoke_callable` hands it to `_invoke_callable` in
   `google/adk/utils/_sync_runner.py`) unless `RunConfig.tool_thread_pool_config` is set, so
   with the default `RunConfig` several slow sync tools in one response run one after
   another. With the setting, sync function tools run on a per-loop thread pool in live and
   non-live runs alike (`google/adk/flows/llm_flows/tools/_thread_pool.py`). For each call: plugin
   `before_tool_callback`, agent `before_tool_callback` (a returned dict replaces the tool
   call), `tool.run_async`, `on_tool_error_callback` on an exception (otherwise it
   propagates), then plugin and agent `after_tool_callback`. An unknown tool name is offered
   to the error callbacks and otherwise answered with a synthetic error response
   (`build_tool_not_found_response`), so the model gets a chance to correct itself.
10. `google/adk/tools/function_tool.py` and `google/adk/tools/_automatic_function_calling_util.py`.
    How a plain Python function becomes a `FunctionDeclaration` (the schema the model sees),
    how `tool_context` is injected by parameter name, and how a non-dict return value is
    wrapped as `{"result": ...}` (`_normalize_tool_result` in `_caller.py`).
11. `google/adk/models/base_llm.py`, then `google/adk/models/lite_llm.py`, `LiteLlm`.
    `BaseLlm.generate_content_async` is the whole provider contract (an `LlmRequest` in, a
    stream of `LlmResponse` out) plus `capabilities`. In `LiteLlm`, read
    `generate_content_async`, `_get_completion_inputs` (contents to OpenAI-style messages via
    `_content_to_message_param`, tools via `_function_declaration_to_tool_param`, the
    response format) and `_model_response_to_generate_content_response`. Extra constructor
    kwargs such as `think=False` are passed straight through to `litellm.acompletion`, which
    is how this repo turns off Qwen's thinking. `_parse_tool_call_arguments` and
    `_quote_unquoted_json_object_keys` near the top show what small local models get wrong in
    tool-call JSON.
12. `google/adk/agents/context.py`, `Context`.
    In 2.x one class serves callbacks, tools and workflow nodes (`CallbackContext` in
    `google/adk/agents/callback_context.py` is an alias of it). Read `state` (a delta-tracking view), `actions`, `output`, `run_node` (dynamic
    nodes) and `request_confirmation` (human-in-the-loop for tools).
13. `google/adk/workflow/_workflow.py`, `Workflow._run_impl` and `_run_loop`, then
    `google/adk/workflow/_graph.py`, `Graph.get_next_pending_nodes`.
    The graph runtime. Unlike LangGraph's supersteps, `_run_loop` starts every ready node as
    an asyncio task and handles completions as they arrive (`asyncio.wait(...,
    return_when=FIRST_COMPLETED)`), sorting simultaneous completions so a resumed run
    replays in the original order. `get_next_pending_nodes` matches the completed node's
    `route` against edge routes, with `DEFAULT_ROUTE` as the fallback and untagged edges
    always firing. `_emit_node_checkpoint` records node statuses on the event stream of a
    resumable session so a later run can see how far the workflow got; non-resumable
    sessions rebuild the same picture by replaying events.
14. `google/adk/workflow/_function_node.py`, `google/adk/workflow/_base_node.py` and
    `google/adk/workflow/_retry_config.py`.
    How a plain function becomes a node (parameters bound from `ctx.state` by default, or
    from `node_input`; `ctx` injected by name; an `Event`, `Content` or `RequestInput` return
    value passes through untouched), the per-node `retry_config` and `timeout`, and
    `google/adk/events/request_input.py` (`RequestInput`), the workflow's way to pause for a
    human.
15. `google/adk/plugins/base_plugin.py`.
    The full list of global hooks, which mirror the agent callbacks but apply to every
    agent in the runner, and run before them.

## How to read it

Run the ADK engine through the fixture tests with a breakpoint in
`BaseLlmFlow._run_one_step_async` and print `llm_request.contents` after preprocessing and
`[e.author for e in session.events]` after each step. Then run `make adk-web` and compare
the event list the web UI shows with what you printed: they are the same events.

## Where this repo meets it

- `src/slop_academy/engines/adk/agent.py`: an `Agent` with a `search_docs` function tool and
  `before_model_callback`, `before_tool_callback` and `after_model_callback` as guardrails,
  plus a `Workflow` whose function nodes return `Event(route=..., output=...)` to drive the
  routing (`ok`/`blocked`, `retry`/`done`). The comment on `output_schema` there is item 8 and
  item 11 seen from the application side.
- `src/slop_academy/engines/adk/engine.py`: the `Runner`, built around an `App` whose root is
  the `Workflow`, an `InMemorySessionService` with one session per question deleted once the
  run ends, and `RunConfig(max_llm_calls=12)`.
- `src/slop_academy/llm.py`: `LiteLlm(model="ollama_chat/...", think=False)`.
- The [Google ADK page](../google-adk.md) covers the application side.

## Questions to answer after reading

1. A `before_model_callback` and a plugin's `before_model_callback` both return an
   `LlmResponse`. Which one wins, which code decides, and is the model called at all?
2. A tool sets `tool_context.state["temp:draft"] = ...`. Is the value visible to the next
   LLM step in the same invocation, and is it in the session after the run? Name the
   function that decides.
3. The model returns three function calls in one response and the second tool raises. What
   happens to the other two, and what does the model see on the next step with and without
   an `on_tool_error_callback`?
4. In a `Workflow`, two nodes are triggered by the same edge source and finish at the same
   moment. In what order are their completions handled, and why does that order matter on
   resume?
5. Why does setting `output_schema` on an agent with tools behave differently on `LiteLlm`
   than on a Gemini model without that capability? Follow it from `capabilities` to the
   request the model receives.
