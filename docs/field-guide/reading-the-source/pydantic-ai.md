# Reading the source: PydanticAI

Read against `pydantic-ai-slim==2.70.0` and `pydantic-graph==2.70.0` (the version numbers
move together). Paths are relative to site-packages
(`uv run python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])'`). The
package is large (a hundred thousand lines, mostly provider adapters and optional features);
the agent loop itself is three node classes in one file.

## The model to hold while reading

An `Agent` is configuration: a model, an output spec, tools and toolsets, instructions,
validators, retry budgets and capabilities. `agent.run()` builds a small `pydantic_graph`
graph with four nodes (`UserPromptNode -> ModelRequestNode -> CallToolsNode -> ...`) and
iterates it. State lives in `GraphAgentState` (the message history, usage, retry counters,
the step number), and everything a node needs that is not state (the model, the toolset, the
output schema, your `deps`) lives in `GraphAgentDeps`. A `ModelRetry` raised by a tool or an
output validator is not an error: it becomes a retry in the next request (the tool call's own
`ToolReturnPart` with `outcome='retried'`, or a `RetryFeedbackPart` when the retry answers no
call), so the model sees what went wrong and tries again, until the per-tool or output retry
budget runs out and `UnexpectedModelBehavior` is raised. Both parts replace `RetryPromptPart`,
which is deprecated and was both at once.

## Reading order

1. `pydantic_ai/agent/__init__.py`, `Agent.__init__` and `Agent.iter`.
   Skim the constructor for what is stored and how (`output_type` is normalised into an
   output schema, `retries` into a tools budget and an output budget, `_ResolvedAgentRetries`).
   Then `iter()`: it resolves the model, assembles the toolset for this run, builds
   `GraphAgentDeps` and `GraphAgentState`, calls `_agent_graph.build_agent_graph` and enters
   `graph.iter(...)`. The decorators `tool`, `output_validator` and `instructions` near the
   end of the class just register callables. `pydantic_ai/agent/abstract.py` holds `run`,
   `run_sync` and `run_stream`, which are thin drivers over `iter()`; read `run` to see that
   it is a loop of `node = await agent_run.next(node)`, streaming each node's events to the
   optional `event_stream_handler` on the way.
2. `pydantic_ai/_agent_graph.py`, `GraphAgentState`, `GraphAgentDeps`, then the three nodes.
   `UserPromptNode.run` builds the first `ModelRequest` (instructions, system prompts, the
   user prompt, or deferred tool results when resuming). `ModelRequestNode` calls the usage
   limit check (`usage_limits.check_before_request`) before the request and `check_tokens`
   after it, increments `run_step`, and sends the request through `model_request` or
   `model_request_stream`. `CallToolsNode._run_stream` decides what the response means:
   tool calls go to `_handle_tool_calls`, plain text goes to `_handle_text_response` (which
   runs the output validators through `_output.run_output_with_hooks`), and an empty or
   thinking-only response falls through to a retry prompt. Every branch returns either the next node or `End(FinalResult)`.
   `build_agent_graph` at the bottom shows how small the graph really is. The message-history
   repair helpers at the end of the file (`_repair_dangling_tool_calls`,
   `_clean_message_history`) explain what happens when you pass in a history that ends in an
   unanswered tool call.
3. `pydantic_ai/_tool_execution.py`, `process_tool_calls`.
   The docstring is the specification for `end_strategy` (`"early"`, `"graceful"` which is
   the default since v2, `"exhaustive"`): which tools still run once an output tool has
   succeeded, which run in parallel, and the "retry wins" rule that suppresses a final
   result when a function tool asked for a retry in the same response. The three processor
   classes below it implement the three strategies.
4. `pydantic_ai/tool_manager.py`, `ToolManager`.
   `validate_tool_call` (argument parsing against the tool's schema; a `ValidationError`
   becomes a retry), `execute_tool_call`, `_check_max_retries` (per tool name, counted in
   `RunContext.retries`), `_wrap_error_as_retry`, and `handle_output_tool_call` for output
   tools. Unknown tool names also become retries, not crashes.
5. `pydantic_ai/_output.py` and `pydantic_ai/output.py`.
   `output.py` is the public vocabulary: `ToolOutput` (the schema is offered as a tool the
   model calls), `NativeOutput` (the provider's structured-output mode, a `response_format`
   JSON schema on OpenAI-compatible APIs), `PromptedOutput` (the schema goes in the prompt
   and the text is parsed), `TextOutput`. `_output.py` turns those into an `OutputSchema`
   subclass (`ToolOutputSchema`, `NativeOutputSchema`, `PromptedOutputSchema`,
   `TextOutputSchema`, `AutoOutputSchema` for a bare type) and processors. Look at
   `OutputValidator` and where a `ModelRetry` from your validator is caught (search for
   `except ModelRetry`); then follow how a list such as `[ToolOutput(Answer), str]` becomes
   a schema that accepts either a tool call or plain text.
6. `pydantic_ai/exceptions.py`.
   `ModelRetry` (control flow for the model), `UnexpectedModelBehavior` (the retry budget is
   spent, or the response is unusable), `UsageLimitExceeded`, `ModelHTTPError`, and the
   deferred-tool signals `CallDeferred` and `ApprovalRequired`, which are how
   human-in-the-loop tool approval works in this framework.
7. `pydantic_ai/models/__init__.py`, `Model`, `ModelRequestParameters`, `infer_model`.
   The provider contract: `request()` and `request_stream()` receive the message history,
   settings and `ModelRequestParameters` (function tools, output tools, output mode, allow
   text output). `prepare_request` and `customize_request_parameters` are where a model
   adapts tool schemas to what the provider accepts. `infer_model` parses strings like
   `"openai:gpt-..."` into a provider and a model class.
8. `pydantic_ai/models/ollama.py`, then `pydantic_ai/models/openai/_chat_model.py`,
   `OpenAIChatModel` (the OpenAI adapter is now a package; `pydantic_ai/models/openai/__init__.py`
   re-exports its classes).
   `OllamaModel` is under a hundred lines: a subclass of `OpenAIChatModel` that talks to
   Ollama's OpenAI-compatible endpoint; its docstring explains when `NativeOutput` is enforced
   by grammar-constrained decoding and when it is not. In `OpenAIChatModel`, read
   `_completions_create` (tools, `tool_choice` from `_get_tool_choice`, and `response_format`
   built from the output object for native output), `_map_messages` (how a `ToolReturnPart`,
   a retried one included, becomes an OpenAI `tool` message), and `_process_response`. A
   `RetryFeedbackPart` never reaches `_map_messages` as itself: `Model.prepare_messages`
   (`pydantic_ai/models/__init__.py`) first turns it into a user prompt fenced in
   `<pyai:retry_feedback>` that says it is automated feedback, not the user.
   `pydantic_ai/providers/ollama.py` is the client and profile side.
9. `pydantic_ai/messages.py`.
   Skim for the part types: `SystemPromptPart`, `UserPromptPart`, `ToolReturnPart` (its
   `outcome`, and `model_response_str()`, the text the model sees for a tool result or a
   retried call), `RetryFeedbackPart` (and its `model_response()`, the fenced text the model
   sees on a retry that answers no call), `is_retry`, which finds both,
   `TextPart`, `ToolCallPart`, `ThinkingPart`. Message history is plain data, serialisable
   with `ModelMessagesTypeAdapter`.
10. `pydantic_ai/usage.py`, `RunUsage` and `UsageLimits`.
    `check_before_request` (request count) versus `check_tokens` (token counts, only known
    after a response) versus `check_before_tool_call`. A limit on output tokens therefore
    stops the run after the expensive request, not before it.
11. `pydantic_ai/_function_schema.py`, `function_schema`.
    How a tool function's signature and docstring (parsed with griffe) become the JSON
    schema the model sees, and how `RunContext` as the first parameter is detected and
    excluded (`_takes_ctx`).
12. `pydantic_ai/capabilities/abstract.py`, `AbstractCapability`.
    The hook surface in this version: `before_/after_/wrap_` for the run, each node, each
    model request, tool validation, tool execution, output validation and output processing.
    This is PydanticAI's answer to LangChain middleware and ADK callbacks; compare the hook
    names with those two.
13. `pydantic_graph/graph_builder.py`, `Graph.iter` and `GraphRun.next`, plus
    `pydantic_graph/basenode.py`.
    How a node's `run()` return type defines the edges, and how `GraphRun.next()` lets a
    caller drive one node at a time (what `Agent.iter` exposes to you).
14. For testing: `pydantic_ai/models/function.py`, `FunctionModel`, and
    `pydantic_ai/models/test.py`, `TestModel`. A `FunctionModel` receives the messages and an
    `AgentInfo` with the tools and output tools, so a test can script exactly which tool the
    "model" calls.

## How to read it

Drive one run node by node:

```python
async with agent.iter("question", deps=deps) as run:
    async for node in run:
        print(type(node).__name__, run.ctx.state.run_step, run.ctx.state.usage)
```

Use `FunctionModel` to return first a tool call, then text that fails the output validator,
then valid output, and watch the retry part appear in `run.ctx.state.message_history`
(`is_retry(part)` picks it out).

## Where this repo meets it

- `src/slop_academy/engines/pydantic_ai.py`: `deps_type`, an `@agent.tool` that raises
  `ModelRetry` on a rejected query, an `@agent.output_validator` that raises `ModelRetry` until
  the citations check out, `output_type=[ToolOutput(Answer), str]`, `retries={"tools": ...,
  "output": ...}`, `UsageLimits`, a `RunUsage` and `capture_run_messages()` passed in so a
  failed run still reports what it used, and a second tool-free agent with
  `NativeOutput(Answer)` that structures prose answers.
- `src/slop_academy/evals/judge.py`: the LLM judge as an agent with a typed verdict.
- `tests/test_engine_pydantic_ai.py`: `FunctionModel`-driven tests of those paths.
- The [PydanticAI page](../pydantic-ai.md) covers the application side.

## Questions to answer after reading

1. An output validator raises `ModelRetry` three times with `retries={"output": 2}`. Which
   counter is incremented, where is it compared, and what exception does the caller get?
2. The model answers with a tool call to `search_docs` and an output tool call in the same
   response. With the default `end_strategy`, does `search_docs` run, and is the output
   accepted? What changes under `"early"`?
3. With `output_type=[ToolOutput(Answer), str]`, what does the request tell the model about
   output, and which node decides that a plain-text reply is a valid final result?
4. Where would you hook in to redact PII from every model request without touching the
   agent's code, and why is a capability a better place than an output validator?
5. `UsageLimits(output_tokens_limit=...)` is exceeded. How many requests were sent before the
   run stopped, and why can this check not happen before the request?
