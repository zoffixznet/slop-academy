# Reading the source: the Ollama HTTP API as the installed clients use it

Read against `ollama==0.6.2`, `langchain-ollama==1.1.0`, `openai==3.55.1`,
`pydantic-ai-slim==2.70.0`, `litellm==1.110.0`, `httpx==0.28.1` and `httpx2==2.13.0`. Paths are relative to
site-packages (`uv run python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])'`).
The Ollama server is a Go program and is not in `.venv`; its behaviour below is what the
clients' code and Ollama's API documentation agree on. Ask your server what it is with
`curl -s localhost:11434/api/version`.

Nothing in this repository talks to "Ollama" in one way. The chain, langgraph and lc-agent
engines, the screener and `./slop eval synth` go through LangChain's `ChatOllama` (the `ollama`
Python package, native `/api/chat`); the pydantic-ai engine goes through the OpenAI SDK to
Ollama's OpenAI-compatible `/v1/chat/completions`; the adk engine goes through LiteLLM's
`ollama_chat` provider (native `/api/chat` again, with its own translation); and embeddings,
the guard classifier, `./slop vram` and `./slop doctor` use plain `httpx` against `/api/embed`,
`/api/chat`, `/api/show`, `/api/ps` and `/api/tags`. The same model therefore receives three
differently shaped requests, and the differences decide whether thinking is off, which context
size is used, whether the model is reloaded, and how long it stays in VRAM.

## The model to hold while reading

The native API is JSON in, newline-delimited JSON out. `/api/chat` takes `model`, `messages`,
`tools`, `format` (`"json"` or a JSON schema, enforced by grammar-constrained decoding),
`think`, `keep_alive`, `stream` (true unless you say otherwise) and an `options` object for
everything that is a model or sampler parameter (`num_ctx`, `num_predict`, `temperature`,
`seed`, `stop`, `num_gpu`, ...). Streaming sends one JSON object per line; the last one has
`done: true`, a `done_reason`, and the counters (`prompt_eval_count`, `eval_count`) and
durations in nanoseconds (`total_duration`, `load_duration`, `prompt_eval_duration`,
`eval_duration`). An error after the stream has started arrives as a line with an `error` key
on an HTTP 200 response.

The server keeps a loaded model for `keep_alive` after its last request (a duration string, a
number of seconds, `0` to unload right after the request, a negative value to keep it
forever; the server default is `OLLAMA_KEEP_ALIVE`, five minutes). A loaded runner has a
fixed context size and GPU layer count, so a request for the same model with a different
`num_ctx` or `num_gpu` makes the server reload it. Requests beyond the server's parallel
slots (`OLLAMA_NUM_PARALLEL`) wait in its queue.

The OpenAI-compatible layer under `/v1` maps the chat-completions shape onto the same engine:
messages, tools, `response_format`, `temperature`, `max_tokens`, `seed`, `stop`, streaming
as server-sent events, and `reasoning_effort` for thinking. It has no field for `num_ctx` or
`keep_alive`, so the Modelfile's `PARAMETER num_ctx` and the server's `OLLAMA_KEEP_ALIVE`
apply; `tool_choice` is not among its supported fields; and usage in a stream only comes
with `stream_options.include_usage`.

## Reading order

1. `ollama/_types.py`.
   The request and response models are the most compact specification of the native API
   there is. Read `Options` (every runtime parameter, all optional), `BaseGenerateRequest`
   (`format`, `options`, `keep_alive`), `ChatRequest` (`think` is a bool or `"low"`,
   `"medium"`, `"high"`), `BaseGenerateResponse` (the counters and nanosecond durations),
   `Message` (`thinking`, `tool_calls`, `tool_name`), `EmbedRequest` (`truncate`,
   `dimensions`), `ShowResponse` (`modelfile`, `parameters`, `template`, `details`,
   `model_info`, `capabilities`) and `ProcessResponse.Model` (`size`, `size_vram`,
   `expires_at`, `context_length`).
2. `ollama/_client.py`, `BaseClient.__init__`, `Client._request_raw`, `Client._request`,
   `Client.chat`, `Client.embed`, `Client.show`, `Client.ps`, and `_parse_host`.
   The host comes from the argument or `OLLAMA_HOST`, with the port defaulting to 11434; the
   httpx timeout defaults to `None`, meaning wait forever. Each method builds a request model
   and sends `model_dump(exclude_none=True)`, so `think=False` is sent and `think=None` is
   not. Streaming reads `iter_lines()` and raises `ResponseError` for an `error` line;
   non-streaming maps HTTP errors to `ResponseError` and connection failures to
   `ConnectionError`. `AsyncClient` mirrors all of it.
3. `langchain_ollama/chat_models.py`, `ChatOllama`: the field list, `_set_clients`,
   `_chat_params`, `_create_chat_stream`, `_iterate_over_stream`,
   `_chat_stream_with_aggregation`, `_generate`, `bind_tools`.
   `_chat_params` is the whole translation. Every option set on the model goes into `options`
   unless the call passes its own `options`, in which case none of them are sent; `reasoning`
   becomes `think`; `keep_alive` and `format` go to the top level. `stream` defaults to
   `True` even for `invoke`: `_generate` streams and aggregates, which is why callbacks see
   tokens. `_iterate_over_stream` skips a final chunk with `done_reason == "load"`, and
   `_get_usage_metadata_from_generation_info` turns the counters into `usage_metadata`.
   `bind_tools` accepts `tool_choice` and drops it.
4. `langchain_ollama/_utils.py`, `validate_model`, and `langchain_ollama/embeddings.py`,
   `OllamaEmbeddings.embed_documents`.
   What `validate_model_on_init` costs (a `/api/tags` call), and the LangChain embedding
   path this repository does not use (it calls `/api/embed` itself, item 9).
5. `pydantic_ai/providers/ollama.py`, `OllamaProvider.__init__` and `model_profile`, then
   `pydantic_ai/models/ollama.py`, `OllamaModel`.
   The provider is an `AsyncOpenAI` client pointed at `<base>/v1` with a placeholder API key.
   `model_profile` picks a family profile by *prefix of the model name* and merges
   Ollama-wide overrides: `openai_chat_thinking_field="reasoning"`, no strict tool
   definitions, JSON-schema output supported. `OllamaModel` only adjusts the profile for
   Ollama Cloud; everything else is `OpenAIChatModel`.
6. `pydantic_ai/models/openai/_chat_model.py`, `OpenAIChatModel._completions_create` and
   `_translate_thinking`.
   Where `openai_reasoning_effort` becomes `reasoning_effort`, where a native output schema
   becomes `response_format`, where `tool_choice` is computed (and sent, though Ollama's
   `/v1` does not list it as supported), and which settings travel as `extra_body`.
7. `openai/_base_client.py`, `AsyncAPIClient.request`, `_should_retry` and
   `_calculate_retry_timeout`, with the constants in `openai/_constants.py`.
   The SDK retries connection errors, timeouts, 408, 409, 429 and every 5xx, twice by default
   (`DEFAULT_MAX_RETRIES`), with exponential backoff from `INITIAL_RETRY_DELAY` capped at
   `MAX_RETRY_DELAY`. Against a local server that is overloaded or out of memory, a retry
   repeats the expensive part. `openai/_streaming.py` is the SSE parser the `/v1` stream goes
   through. The 3.x SDK sends through `httpx2`, a separate package from the `httpx` the other
   clients here use, so an `httpx` transport or event hook does not see its requests.
8. `litellm/llms/ollama/chat/transformation.py`, `OllamaChatConfig.map_openai_params` and
   `transform_request`.
   The third translation of the same intent: `max_tokens` to `num_predict`, a JSON-schema
   `response_format` to `format`, `reasoning_effort` to `think`, `tool_choice` removed (the
   comment says it makes Ollama hang), and `format`, `keep_alive`, `think` and `tools` lifted
   to the top level with everything else in `options`. The [LiteLLM guide](litellm.md)
   follows the rest of that call.
9. `httpx/_api.py`, `request`, and `httpx/_config.py`, `Timeout`.
   The repository's own client is one `httpx.request` per call. A bare number passed as
   `timeout` applies to connect, read, write and pool separately, so a streaming response
   that keeps sending lines never times out, and a non-streaming request that is queued
   behind another generation can.

## How to read it

Watch the wire. Put a logging proxy such as
`mitmdump --mode reverse:http://localhost:11434 -p 11435 --flow-detail 3` in front of the
server and point `SLOP_OLLAMA_BASE_URL` at the proxy (`OLLAMA_DEBUG=1` on the server adds the
rendered prompt to its log), then ask one question with the chain engine, one with the
pydantic-ai engine and one with the adk engine. Line up the three request bodies and find, for
each field, the line in items 3, 6 and 8 that produced it. Call `/api/ps` before and after each
run and compare `expires_at` and `context_length`.

## Where this repo meets it

- `src/slop_academy/llm.py`: one factory per framework. `ChatOllama(reasoning=False,
  num_ctx=..., keep_alive=..., client_kwargs={"timeout": ...})`; `OllamaProvider` with
  `max_retries = 0` and `openai_reasoning_effort="none"`, logging the settings `/v1` cannot
  carry, and an `OllamaModel` given the base model's profile when the tag is a derived one
  (`DERIVED_TAG_BASES`); `LiteLlm(model="ollama_chat/...", think=False, keep_alive=...,
  num_ctx=...)`; `classify_error`, which maps the three clients' errors onto the app's. The
  engines' `Sampling` (top_p, top_k, seed) goes into `options` on the two native paths, and
  only top_p and seed reach `/v1`, which has no top_k.
- `src/slop_academy/ollama_api.py`: `/api/version`, `/api/tags`, `/api/ps`, `/api/show`,
  `/api/embed`, and `unload`, a `/api/generate` request with no prompt and `keep_alive: 0`.
  `generate()` and `chat_once()` make one non-streaming call and return a `Generation` with
  `prompt_eval_count` and `eval_count` and, when asked, the `logprobs`; `count_tokens()` is a
  `raw` `/api/generate` that stops after one token and reads `prompt_eval_count`.
- `src/slop_academy/guardrails/policy.py`, `SafetyClassifier`: a non-streaming `/api/chat`
  with `keep_alive: 0` so the guard model never stays resident next to the chat model.
- `src/slop_academy/vram.py`: the estimate from `/api/show` (`model_info` architecture
  fields, `parameters` for `num_ctx`) and the measurement from `/api/ps` (`size_vram`).
- `ollama/slop-qwen3-4b-instruct.Modelfile` and the other Modelfiles: `PARAMETER num_ctx`
  and `PARAMETER num_gpu`, which are what the `/v1` path gets.
- [VRAM budget page](../vram-budget.md) and [Lab 12](../../labs/12-vram-budget-bigger-model.md).

## Questions to answer after reading

1. For the chain, pydantic-ai and adk engines, write down the endpoint, how thinking is
   switched off, and where `num_ctx` comes from. If `SLOP_NUM_CTX` differs from the Modelfile's
   `num_ctx`, what happens on the server when `./slop compare` runs the engines one after
   another, and what does it cost?
2. A generation hangs. For each of the three chat paths and for `OllamaClient`, which timeout
   fires, which exception type reaches `classify_error`, and would anything retry it if the
   repository had not set `max_retries = 0`?
3. `/api/ps` reports a model whose `size_vram` is smaller than its `size`. What does that mean
   for speed, which `/api/show` and Modelfile fields would you look at first, and how does
   `./slop vram` tell this case apart from a model that fits?
4. The chat tag configured here does not begin with `qwen`. Which profile would
   `OllamaProvider.model_profile` give it on its own, and what does that change about tool
   schemas and streamed output compared with a tag that does? `pydantic_ai_model` in
   `src/slop_academy/llm.py` avoids it with `DERIVED_TAG_BASES` and `profile_model_name`:
   why does it pass `profile=` only for a derived tag and leave every other tag to
   `OllamaModel`?
5. A screener session calls `ChatOllama` with `keep_alive="5m"`, then the guard classifier runs
   with `keep_alive: 0`, then an embedding request runs with the configured keep-alive. Which
   models are resident afterwards, for how long, and what would a client sending
   `keep_alive: -1` do to the VRAM budget of every other path?
