# Reading the source: LangChain

Read against `langchain==1.4.1`, `langchain-core==1.6.3`, `langchain-ollama==1.1.0` and
`langchain-text-splitters==1.1.2`. Paths are relative to site-packages
(`uv run python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])'`).

LangChain is now three layers with different reading value. `langchain_core` holds the
abstractions everything else implements (runnables, messages, chat models, tools, callbacks).
`langchain` 1.x is small: `create_agent`, its middleware, and structured-output strategies, and
`create_agent` compiles to a LangGraph graph, so read the [LangGraph guide](langgraph.md)
first. Provider packages such as `langchain_ollama` translate between core's types and one
API.

## The model to hold while reading

Everything is a `Runnable` with `invoke`/`batch`/`stream` and their async twins, and a
`RunnableConfig` dict (callbacks, tags, metadata, `configurable`, `max_concurrency`) that
travels down the call tree. `a | b` builds a `RunnableSequence`; a dict builds a
`RunnableParallel`; `.bind()`, `.with_retry()`, `.with_fallbacks()` and `.with_config()` wrap
a runnable in another runnable. Observability is callbacks all the way down: each runnable
opens a run on the callback manager it got from the config and hands a child manager to the
next step. A chat model is a runnable whose `invoke` ends in a provider's `_generate` or
`_stream`.

## Reading order

1. `langchain_core/runnables/base.py`, class `Runnable`, then `RunnableSequence.invoke`.
   In `Runnable`, read `__or__` (and `coerce_to_runnable`, which is why a plain function or a
   dict works in a pipe), `invoke`, `batch` (a thread pool bounded by `max_concurrency`, with
   `return_exceptions`), `bind`, `with_retry` and `with_fallbacks`. Then
   `RunnableSequence.invoke`: about thirty lines that show the whole LCEL execution model.
   Note `run_manager.get_child(f"seq:step:{i + 1}")` (how nesting shows up in traces) and
   that extra `**kwargs` reach only the first step.
2. `langchain_core/runnables/config.py`.
   `RunnableConfig`, `ensure_config` (fills defaults and merges the context-variable config),
   `patch_config`, `var_child_runnable_config` (a `ContextVar`: this is how a function called
   deep inside a chain still sees the parent's callbacks without receiving `config`), and
   `ContextThreadPoolExecutor`, which copies the context into worker threads. Most "my
   tracing lost the parent span inside a thread" bugs are explained here.
3. `langchain_core/runnables/passthrough.py`, `RunnablePassthrough` and `RunnableAssign`.
   `RunnablePassthrough.assign(x=...)` is a `RunnableParallel` over the input merged back into
   the input dict. The chain engine's `prepare` step is two of these in a row.
4. `langchain_core/runnables/fallbacks.py` and `langchain_core/runnables/retry.py`.
   `RunnableWithFallbacks.invoke`: which exceptions trigger a fallback (`exceptions_to_handle`)
   and what `exception_key` does (the caught exception is passed to the next fallback inside
   the input dict). `RunnableRetry` is a thin layer over `tenacity`; check which exception
   types it retries by default and whether it retries a whole sequence or one step.
5. `langchain_core/language_models/chat_models.py`, `BaseChatModel`.
   Follow one call: `invoke` -> `generate_prompt` -> `generate` -> `_generate_with_cache` ->
   the provider's `_generate`, or `_stream` when `_should_stream` says so (the provider
   implements `_stream`, `disable_streaming` does not forbid it, and either `stream=True` was
   passed, `streaming=True` was set, or a streaming callback handler such as LangGraph's
   `StreamMessagesHandler` is attached).
   `_generate_with_cache` is where the cache lookup and the `rate_limiter.acquire()` happen,
   in that order on purpose. Then `bind_tools` and `with_structured_output` on the base class
   (they raise `NotImplementedError`; providers override them).
6. `langchain_core/messages/ai.py` and `langchain_core/messages/tool.py`.
   `AIMessage.tool_calls` versus `invalid_tool_calls` (arguments that did not parse as JSON
   land in the second list instead of raising), `usage_metadata`, and `AIMessageChunk.__add__`,
   which merges streamed chunks including partial tool-call arguments. `ToolMessage` carries
   `tool_call_id` and a `status` of `"success"` or `"error"`.
7. `langchain_ollama/chat_models.py`, `ChatOllama`.
   `_chat_params` maps LangChain arguments to the Ollama request (`reasoning` becomes
   `think`, `format` carries a JSON schema), `_convert_messages_to_ollama_messages`, and
   `_iterate_over_stream`. Then `bind_tools`: look at what it does with `tool_choice` (the
   argument is accepted and not used). Then `with_structured_output`: the default `method` is
   `"json_schema"` (Ollama's constrained decoding, not a tool call), and with
   `include_raw=True` the parser becomes `RunnableMap(raw=llm) | parser.with_fallbacks(...,
   exception_key="parsing_error")`, so a parse failure comes back as data instead of an
   exception. The chain engine relies on exactly that.
8. `langchain_core/tools/base.py`, `BaseTool.run` and `_handle_tool_error`.
   How a tool call dict becomes arguments (`_parse_input`, `_to_args_and_kwargs`), how
   `handle_validation_error` and `handle_tool_error` turn exceptions into content for the
   model. Both default to `False` (re-raise), and `handle_tool_error` only ever applies to
   `ToolException`; any other exception propagates. `langchain_core/tools/convert.py`
   (`@tool`) and `langchain_core/utils/function_calling.py` (`convert_to_openai_tool`) show
   how a Python signature and docstring become the JSON schema the model sees.
9. `langchain/agents/factory.py`, `create_agent`.
   The biggest payoff file. Read in this order: the middleware validation at the top of
   `create_agent`; `_chain_model_call_handlers` (the first middleware in the list becomes the
   outermost wrapper around the model call); `model_node`, `_get_bound_model` and
   `_handle_model_output` (tool binding, structured-output strategy, and the retry that
   answers a bad structured output with an error `ToolMessage`); the graph assembly where
   each `before_model`/`after_model` hook becomes its own node named
   `"<middleware>.before_model"`; and the edge functions at the bottom.
   `_make_model_to_tools_edge` is the agent loop's exit condition: no tool calls ends the
   run, pending tool calls fan out as one `Send("tools", ...)` per call, and an AIMessage
   whose only tool calls were already answered loops back to the model (that is the
   structured-output retry path).
10. `langchain/agents/middleware/types.py`.
    `AgentMiddleware` and its hooks (`before_agent`, `before_model`, `wrap_model_call`,
    `after_model`, `wrap_tool_call`, `after_agent`), `ModelRequest` (and its `override()`),
    `ModelResponse`, `AgentState` with `jump_to`, and `hook_config(can_jump_to=[...])`, which
    is what lets a hook end the run early. The decorator forms (`@before_model`, ...) at the
    bottom build a one-hook middleware class.
11. `langchain/agents/structured_output.py`.
    `ToolStrategy` (the schema becomes a tool the model must call; `handle_errors` decides
    whether a validation failure is sent back for a retry), `ProviderStrategy` (native
    structured output), and `AutoStrategy`. Compare with `_supports_provider_strategy` in the
    factory to see when a bare schema becomes which.
12. `langchain/agents/middleware/pii.py` and `langchain/agents/middleware/_redaction.py`.
    A complete, production-shaped middleware: regex detectors (`detect_email`,
    `detect_credit_card` with a Luhn check), strategies (`redact`, `mask`, `hash`, `block`),
    and which messages each hook rewrites. Then skim `model_retry.py`, `model_fallback.py`
    and `tool_call_limit.py` in the same directory as patterns for your own middleware.
13. `langchain_text_splitters/character.py`, `RecursiveCharacterTextSplitter._split_text`,
    and `langchain_text_splitters/base.py`, `TextSplitter._merge_splits`.
    Recursive splitting on a separator list, then greedy merging with overlap. Note that
    `chunk_size` is measured by `length_function`, which defaults to `len` (characters, not
    tokens). `get_separators_for_language` holds the per-language separator lists that
    `from_language` uses. `langchain_text_splitters/markdown.py`
    (`MarkdownHeaderTextSplitter`) explains where heading metadata on each chunk comes from.

## How to read it

Attach a callback handler that prints `on_chain_start`, `on_chat_model_start` and
`on_tool_start` with `run_id` and `parent_run_id`, then run the chain engine and the
`lc-agent` engine against the fixture index. The printed tree should match what you predicted
from `RunnableSequence.invoke` and `create_agent`'s graph; anything you did not predict is a
reading gap.

## Where this repo meets it

- `src/slop_academy/engines/chain.py`: `RunnablePassthrough.assign` chains and
  `with_structured_output(Answer, method="json_schema", include_raw=True)`.
- `src/slop_academy/engines/lc_agent.py`: `create_agent` with two `PIIMiddleware`s, a custom
  middleware using `before_agent`, `after_model`, `wrap_model_call` and its async twin
  `awrap_model_call`, with `hook_config(can_jump_to=["end"])`, and
  `response_format=ToolStrategy(Answer)`. Its comment about `tool_choice` is what reading item
  7 confirms.
- `src/slop_academy/corpus/chunk.py`: `MarkdownHeaderTextSplitter` followed by
  `RecursiveCharacterTextSplitter.from_language`.
- The [LangChain page](../langchain.md) covers the application side.

## Questions to answer after reading

1. In `prompt | model | parser`, where exactly does the parent/child relationship between
   the three runs get created, and what would break if you called `model.invoke()` inside a
   `RunnableLambda` without passing `config` through? (Check `var_child_runnable_config`.)
2. With `with_structured_output(..., include_raw=True)` on `ChatOllama`, the model returns
   JSON that fails validation. What does the caller receive, and which class turned the
   exception into a value?
3. Three middlewares A, B, C (in that order) each implement `wrap_model_call` and
   `before_model`. Give the execution order of all six for one model call.
4. The model returns two calls to `search_docs` in one message. How many `tools` node
   executions happen, are they concurrent, and what decides whether the agent goes back to
   the model afterwards?
5. A `ToolStrategy` output fails validation. Trace the path from `_handle_model_output` back
   to the next model call, naming the message that tells the model what went wrong.
