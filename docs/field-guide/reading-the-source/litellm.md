# Reading the source: LiteLLM

Read against `litellm==1.110.0`. Paths are relative to site-packages
(`uv run python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])'`).

LiteLLM is the translation layer under the ADK engine here: ADK's `LiteLlm` model calls
`litellm.acompletion(model="ollama_chat/<tag>", ...)`. It is very large (`main.py` and
`utils.py` are each around ten thousand lines, `router.py` nearer fourteen), so read it by
following one call rather than file by file. Do not try to read `main.py` top to bottom.

## The model to hold while reading

Every call has the OpenAI chat-completions shape on the way in and comes back as an
OpenAI-shaped `ModelResponse` (or a `CustomStreamWrapper` of chunks). In between: the
`@client` decorator sets up logging, caching and retries; `get_llm_provider` splits
`"ollama_chat/qwen..."` into a provider and a model; `get_optional_params` maps OpenAI
parameters onto what the provider accepts (dropping or rejecting the rest); a per-provider
*config* class transforms the request and the response; and a shared HTTP handler sends it.
Errors from any provider are mapped back onto OpenAI's exception classes. The async API is,
for most providers, the sync code path run in a thread pool that returns a coroutine.

## Reading order

1. `litellm/main.py`, `acompletion`.
   Read past the argument list to the `try:` block: `completion(...)` is called through
   `loop.run_in_executor` with the context variables copied, and if it returns a coroutine
   (providers with native async support, which includes Ollama chat) that coroutine is
   awaited. Note what that means for thread usage and for context variables such as
   OpenTelemetry's current span.
2. `litellm/main.py`, `completion`, then `_complete_ollama_chat`.
   `completion` is one long dispatch: resolve the provider, compute `optional_params`, build
   the `Logging` object's pre-call record, then a long `elif custom_llm_provider == ...`
   chain. Jump to the `"ollama_chat"` branch and into `_complete_ollama_chat`: the API base
   falls back to `OLLAMA_API_BASE` and then `http://localhost:11434`, and the call goes to the
   shared `base_llm_http_handler.completion` with `custom_llm_provider="ollama_chat"`.
3. `litellm/litellm_core_utils/get_llm_provider_logic.py`, `get_llm_provider`.
   How the `provider/` prefix, `api_base` and a few well-known model names decide the
   provider. `ollama/` (the generate API) and `ollama_chat/` (the chat API, with tool
   calling) are different providers with different config classes.
4. `litellm/utils.py`, `get_optional_params` and `add_provider_specific_params_to_optional_params`.
   Which OpenAI parameters a provider supports comes from its config's
   `get_supported_openai_params`. An unsupported one raises `UnsupportedParamsError` unless
   `drop_params` is set. Parameters that are not OpenAI parameters at all (such as `think`)
   are passed through untouched to non-OpenAI-compatible providers, and into `extra_body` for
   OpenAI-compatible ones. This is how `LiteLlm(..., think=False)` reaches Ollama.
5. `litellm/llms/base_llm/chat/transformation.py`, `BaseConfig`.
   The provider contract: `get_supported_openai_params`, `map_openai_params`,
   `validate_environment`, `get_complete_url`, `transform_request`, `transform_response`,
   `get_error_class`. Every provider in `litellm/llms/` implements these.
6. `litellm/llms/ollama/chat/transformation.py`, `OllamaChatConfig`.
   The concrete translation for this repo's calls. In `map_openai_params`: `max_tokens`
   becomes `num_predict`, `response_format` with a JSON schema becomes Ollama's `format`,
   `reasoning_effort` becomes `think`, tools pass through, and `tool_choice` is silently
   removed (the comment says it makes Ollama requests hang). In `transform_request`, `format`,
   `keep_alive`, `think` and `tools` go to the top level and everything else lands in
   `options`. In `transform_response` and `OllamaChatCompletionResponseIterator.chunk_parser`,
   Ollama's `thinking` field becomes `reasoning_content`, and `<think>` tags in streamed
   content are stripped.
7. `litellm/llms/custom_httpx/llm_http_handler.py`, `BaseLLMHTTPHandler.completion`,
   `async_completion`, `_make_common_async_call`.
   The shared sender: `transform_request`, the `acompletion`/`stream` branch (returning a
   coroutine for the async path), the HTTP call through httpx with the timeout, and
   `transform_response`. `fake_stream` and `should_fake_stream` show how a provider without
   streaming is made to look like one.
8. `litellm/utils.py`, `client` (the decorator on `completion`/`acompletion`) and
   `function_setup`.
   Everything around the call: the `Logging` object, the cache lookup before the call and
   the cache write after, success and failure callbacks, `num_retries` (implemented by
   re-entering `completion_with_retries` or `acompletion_with_retries`), and
   `context_window_fallback_dict` (retry on a larger-context model when
   `ContextWindowExceededError` is raised).
9. `litellm/litellm_core_utils/exception_mapping_utils.py`, `exception_type`, and
   `litellm/exceptions.py`.
   Provider error text and status codes mapped onto OpenAI's classes (`RateLimitError`,
   `Timeout`, `APIConnectionError`, `ContextWindowExceededError`, `BadRequestError`, ...).
   The mapping is largely string matching per provider; read `_map_ollama_exception` (the
   Ollama branch of `exception_type`) to see what an Ollama "model not found" or
   out-of-memory error becomes.
10. `litellm/litellm_core_utils/streaming_handler.py`, `CustomStreamWrapper`.
    `__next__`/`__anext__` and `chunk_creator` normalise provider chunks; at the end of the
    stream `litellm.stream_chunk_builder` (in `main.py`) rebuilds a full response so usage
    and cost can be logged. Tool-call arguments arrive as partial JSON strings across chunks.
11. `litellm/litellm_core_utils/litellm_logging.py`, `Logging.pre_call`, `success_handler`,
    `async_success_handler`, `failure_handler`, and `litellm/integrations/custom_logger.py`,
    `CustomLogger`.
    The callback system most observability integrations hook into, and where
    `response_cost` is computed. The OpenInference instrumentor used here is the exception:
    it replaces `litellm.completion`, `acompletion` and their siblings with wrappers
    (`openinference/instrumentation/litellm/__init__.py`, `LiteLLMInstrumentor._instrument`),
    so its spans open around the call rather than from a callback.
12. `litellm/cost_calculator.py`, `completion_cost` and `cost_per_token`, plus
    `litellm/litellm_core_utils/get_model_cost_map.py`, `get_model_cost_map`.
    Cost is a lookup in a price table keyed by model name. On import, `litellm/__init__.py`
    fetches the table from the network unless `LITELLM_LOCAL_MODEL_COST_MAP=True`, in which
    case it reads `litellm/model_prices_and_context_window_backup.json`. Local Ollama tags are
    not in it, so cost is zero or unknown for them.
13. Optional: `litellm/router.py`, `Router`, then
    `litellm/router_rust/surface/retries.py`, `RustRetries.should_retry_this_error`, and
    `litellm/router_utils/cooldown_handlers.py`.
    Load balancing across deployments, retries, fallbacks to other model groups, and
    cooldowns that take a failing deployment out of rotation. The routing and retry
    decisions now live in a native core (`litellm/router_rust/`); the Python modules under
    `surface/` keep the old `Router` API over it and only describe each failure to the core
    and read its answer back, so the rules themselves are no longer readable Python. This is
    the production feature set that the plain `completion` call lacks.

## How to read it

Set `litellm._turn_on_debug()` and run one ADK question against the fixture index; the debug
log prints the exact request body sent to Ollama. Then call
`litellm.completion(model="ollama_chat/<tag>", messages=[...], think=False,
tool_choice="required", tools=[...])` yourself and find, in the logged body, where `think`
went and that `tool_choice` is gone; match each to the line in item 6 responsible.

## Where this repo meets it

- `src/slop_academy/llm.py`: `LiteLlm(model=f"ollama_chat/{tag}", think=False, ...)` for ADK,
  `quiet_litellm()`, and `classify_error`, which maps LiteLLM's (OpenAI-shaped) connection
  and timeout errors onto the app's own errors by name.
- `src/slop_academy/tracing.py`: sets `LITELLM_LOCAL_MODEL_COST_MAP=True` before importing
  LiteLLM so that enabling tracing never opens a network connection, and wires the
  OpenInference LiteLLM instrumentor.
- `src/slop_academy/engines/adk/agent.py`: the comment on why `output_schema` is not set,
  which item 6 (`format` from a JSON schema, `tools` alongside it) explains on the LiteLLM
  side.

## Questions to answer after reading

1. Trace `think=False` from `LiteLlm(...)` to the JSON body Ollama receives. Which function
   decides it is not an OpenAI parameter, and which one moves it out of `options`?
2. Why can an agent on Ollama via LiteLLM not be forced to call a tool, and what would you do
   instead to get reliable tool use from a small local model?
3. `acompletion` is called from an asyncio app. How many threads are involved in one call,
   and what would break if `completion` did not run inside a copied context?
4. Ollama returns HTTP 500 with an out-of-memory message. What exception class does the
   caller see, would `num_retries=2` retry it, and is retrying the right response?
5. A run reports a `response_cost` of 0 for every call. Where does that number come from,
   and how would you get a meaningful cost figure for local models (think tokens, time, or
   energy) in this repo's reports?
