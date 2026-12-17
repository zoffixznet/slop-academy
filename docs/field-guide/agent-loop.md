# The agent loop by hand: the raw model API, its two shapes, and reasoning across tool turns

## The concept

Every agent framework runs the same loop. Build a request from the system prompt, the
conversation so far and the tool schemas. Send it. Read the reply. If the reply holds tool
calls, check each one (is the tool known, do the arguments parse, do they fit the schema), run
the ones that pass, append the assistant turn that made the calls and one tool message per
call, and go round again. If the reply is a final answer, check it against the output schema:
finish, or send the problems back and go round again. Stop when the answer is accepted or a
bound is hit. Everything else a framework does (schemas generated from typed functions,
retries, streaming, tracing, provider translation, interrupts, checkpoints) hangs off that
loop.

**Stop conditions.** A loop needs explicit ones, because a model that keeps calling a tool
never decides to stop. The usual set: a maximum number of model calls, a maximum number of
tool calls, a token budget for the run, a wall-clock limit, the same call repeated with the
same arguments, and a reply cut off by the output cap. Each one ends the run with its own
status and reason, so an eval row can tell "ran out of steps" from "the model refused".

**What the loop owes its caller.** A loop sits behind a contract: an answer that validates
against a schema (or an error that says why not), a status, usage counts (model calls, tool
calls, tokens, retries, latency) and a record of the steps taken. A framework fills most of
that in for you. By hand, every count is a line you write, and every one you forget is a
column that reads zero in the eval report.

### The two API shapes

**Chat Completions** is a list of messages in, one message out. A tool is
`{"type": "function", "function": {"name", "description", "parameters"}}`. The reply's message
carries `tool_calls`, each `{"id", "type": "function", "function": {"name", "arguments"}}` with
the arguments as a JSON *string*, and `finish_reason` says why it stopped (`"tool_calls"`,
`"stop"`, `"length"`). A tool result goes back as `{"role": "tool", "tool_call_id", "content"}`
after the assistant message that made the call. The server keeps nothing: every request
resends the whole conversation. Usage is `prompt_tokens` and `completion_tokens`.

**Ollama's native `/api/chat`** is a dialect of that shape. The tool definition is the same.
A reply's tool call is `{"id", "function": {"index", "name", "arguments"}}` with the arguments
as a JSON *object*, the tool message takes `tool_name` (and accepts `tool_call_id`), the
thinking of a thinking model is `message.thinking`, the stop reason is `done_reason` (`"stop"`
or `"length"`), and usage is `prompt_eval_count` and `eval_count`. It streams newline-delimited
JSON unless the request says `"stream": false`.

**Responses** (OpenAI's `/v1/responses`, and the Open Responses specification other providers
implement) replaces messages with *items*. The request has `instructions` and an `input` that
is a string or a list of items: messages, `function_call` items, `function_call_output` items
and `reasoning` items. The reply has an `output` list of the same kinds of item. A tool is flat,
`{"type": "function", "name", "description", "parameters"}`. A call is a `function_call` item
with a `call_id` and the arguments as a JSON string, and its result goes back as
`{"type": "function_call_output", "call_id", "output"}`. Usage is `input_tokens` and
`output_tokens`, with `output_tokens_details.reasoning_tokens`. The API can also keep state: with
`store: true` the server keeps the response, and the next request can send only the new items
with `previous_response_id`. For a hosted reasoning model it is the shape that carries the
reasoning between calls, as an encrypted `reasoning` item the client passes back without
reading it. OpenAI shut down its Assistants API, the older stateful API with threads and runs,
in August 2026 in favour of Responses.

**What Ollama's `/v1/responses` does.** Ollama 0.32.11 answers it with the same model and
template as `/api/chat`. Measured against that version: tools, `instructions`,
`max_output_tokens` and a JSON-schema `text.format` are honoured, and a thinking model returns
a `reasoning` item whose `summary` and `encrypted_content` both hold the plain thinking text.
It keeps no state: a request with `previous_response_id` and only a `function_call_output`
came back with `previous_response_id: null` and was answered as if that output were the whole
conversation (164 input tokens, against 224 for the same turn with the history resent).
`reasoning_tokens` is reported as 0 even when the model thought.

### Reasoning across tool turns

A thinking model plans its tool calls in its thinking: what to search for, what it will do
with the result, what it still needs. When the loop sends the assistant turn back without
that thinking, the next call starts from the bare call and the tool result, and the plan is
gone. Providers disagree on the rule, so the loop has to know its provider's:

- Anthropic's API wants the thinking blocks of the last assistant turn passed back unchanged,
  signatures included, while a tool cycle is in progress.
- OpenAI's reasoning models keep their reasoning in `reasoning` items: kept on the server with
  `store: true`, or returned encrypted (`include: ["reasoning.encrypted_content"]`) for the
  client to pass back when nothing is stored.
- OpenAI-compatible servers disagree among themselves. PydanticAI's profile options document
  that DeepSeek-style APIs reject a tool-calling assistant turn after the last user message
  that lacks its `reasoning_content`.
- Open-weight models decide in their chat template. Qwen3's renders an assistant turn's
  thinking only for turns after the last user message, the current tool cycle, and only when
  the request carries it. Earlier turns lose their thinking whatever the client sends.

Measured on Ollama 0.32.11 with the hybrid `qwen3:4b-q4_K_M`: a first turn that thought for
about 700 characters and called `search_docs`, then a second call with the tool result. The
second call's prompt was 388 tokens with the thinking sent back and 236 without on
`/api/chat` (the `thinking` field), 402 and 236 on `/v1/chat/completions` (`reasoning`), and
401 and 236 on `/v1/responses` (the `reasoning` item). With one more user message after the
tool result it was 247 either way. Leaving `think` out of the request gives the model's
default, which for hybrid Qwen3 is on, so the thinking still went back. That last case is the
one to remember: a loop that sends validation feedback as a user message ends the tool cycle,
and the model's earlier thinking goes with it.

## Where this repo uses it

**Five engines, five loops you do not see.** Each engine's loop is a framework's, with
bounds set by the engine:

- `lc-agent`: LangChain's `create_agent`, bounded by `ModelCallLimitMiddleware` and
  `ToolCallLimitMiddleware` at `_REQUEST_LIMIT` (12) and `_TOOL_CALLS_LIMIT` (6) in
  `src/slop_academy/engines/lc_agent.py`. Without them the compiled graph's recursion limit
  of 9,999 is the only stop.
- `pydantic-ai`: `UsageLimits(request_limit=12, tool_calls_limit=6)` in
  `src/slop_academy/engines/pydantic_ai.py`, with a structuring step for prose answers.
- `adk`: `RunConfig(max_llm_calls=_REQUEST_LIMIT)` in `src/slop_academy/engines/adk/engine.py`.
- `langgraph`: a graph, not a loop: `MAX_REWRITES` and `recursion_limit()` in
  `src/slop_academy/engines/langgraph_rag.py` bound its one cycle.
- `chain`: no loop at all, only the bounded validation retry.

The `chain` and `lc-agent` engines send a citation retry as a new user message (the text of
`src/slop_academy/engines/common.py:retry_feedback` in a `HumanMessage`), which in Qwen3's
template ends the tool cycle, so with thinking on, the retry starts without the thinking that
came before it. PydanticAI sends a retry that names a tool, such as its output validator's
`ModelRetry` on the answer tool, as that call's `tool` message, which keeps the cycle open.

**The pieces a hand-written engine uses.** They are the same ones the framework engines use,
minus the framework:

- The run lifecycle: `src/slop_academy/engines/common.py:RunState`, with `guard_input()`,
  `set_retrieved()` (which runs the context guard), `record_tool_call()`, `note_thinking()`,
  `schema_problem()`, `schema_failure()`, `failed()` and `finish()` (which runs the output
  guard). `Engine.__init_subclass__` in `src/slop_academy/engines/base.py` wraps `answer()` in
  the `engine.answer` span and the answer cache.
- The prompt: `system_prompt()`, `format_context()`, `user_prompt()` and `retry_feedback()` in
  `src/slop_academy/engines/common.py`, `citation_problems()` in `src/slop_academy/citations.py`,
  and `Answer` in `src/slop_academy/schemas.py`, whose `model_json_schema()` is the schema an
  answer tool or a `format` takes.
- The transport: `src/slop_academy/llm.py:ollama_http_client` returns an `httpx.Client` on
  `SLOP_OLLAMA_BASE_URL` with `SLOP_LLM_TIMEOUT_S`, which sends through whatever
  `model_transport()` installed. `translate_errors()` maps what it raises (a refused
  connection, a timeout, an exception whose message says the model was not found) to the
  errors the CLI explains. `ollama_think()` turns `SLOP_REASONING` into the `think` value.
- Tracing: a span named `llm.*` or `tool.*` gets the OpenInference LLM or TOOL kind
  (`src/slop_academy/tracing.py:_span_kind`), so a hand-made model call shows in Phoenix
  beside the instrumentors' own. `report_tool_call()` in the same file records each emitted
  call, parsed strictly, for a lab 62 style comparison.
- Tests: `tests/fake_ollama.py:ScriptedOllama` answers `/api/chat` and `/v1/responses` in the
  shapes above, streams when a request does not turn streaming off, and fails the test on a
  request it has no reply for.

**What the frameworks do with earlier thinking.** All three paths send it back, each in its
own field, when they kept it:

- `langchain_ollama/chat_models.py:ChatOllama._convert_messages_to_ollama_messages`
  (`langchain-ollama` 1.1.0) sends an `AIMessage`'s `reasoning_content` back as `thinking`.
  ChatOllama only keeps that text when its `reasoning` is set, so with `SLOP_REASONING=unset`
  the model thinks and nothing goes back.
- `pydantic_ai/providers/ollama.py:OllamaProvider.model_profile` (`pydantic-ai-slim`
  2.70.0) sets `openai_chat_thinking_field` to `reasoning`, and
  `openai_chat_send_back_thinking_parts` (`pydantic_ai/profiles/openai.py:OpenAIModelProfile`)
  defaults to `auto`, so a thinking part that arrived in `reasoning` leaves in `reasoning`.
- `google/adk/models/lite_llm.py:_content_to_message_param` (`google-adk` 2.14.1) turns thought
  parts into `reasoning_content`, and
  `litellm/llms/ollama/chat/transformation.py:OllamaChatConfig.transform_request` (`litellm`
  1.110.0) turns that into `thinking`.

## Trade-offs and alternatives

**By hand or through a framework.** A hand-written loop shows every byte on the wire: no
argument repairs you did not write, no hidden retries, no second model call you did not make,
and exact control over what goes back to the model, thinking included. It is short for one
provider, a few tools and one output schema, and it has no dependency to upgrade. The price is
everything the framework did that you now re-implement or do without: schemas built from typed
functions, argument validation with a retry, parallel calls, streaming, tracing
instrumentation, other providers, human approval, durable state and MCP clients. Pick it when
the tool set is small and fixed, one provider serves it, and you need to know exactly what was
sent. Pick a framework when several providers, approvals or checkpoints are in the picture.

**The final answer: a tool, a format, or text.** An answer tool (the `Answer` schema as one more
tool, the way `lc-agent` uses `ToolStrategy`) keeps the whole run in one channel, but a small
model often answers in prose instead, and Ollama cannot force a call. A JSON-schema `format`
constrains decoding, but not on a turn that also offers tools: on Ollama 0.32.11 a request with
both, where the model wanted to call a tool, came back with empty content, the call written as
text into `thinking`, and the reply running on to the output cap. After the tool result the
same pair gave valid JSON. The safe pattern is tools while the model gathers, then one
tool-free call with `format` to write the answer. The `pydantic-ai` engine's structuring step
is the same idea: a tool-free agent turns a prose draft into an `Answer`.

**Chat Completions or Responses.** Chat Completions is what every local server implements and
what every framework speaks. Responses carries reasoning between calls as a first-class item,
which matters most for hosted reasoning models, and adds the provider's built-in tools and
optional server-side state. Server-side state sends fewer bytes per request, but the
conversation then lives with the provider (retention, deletion, zero-data-retention
contracts), and a test or a cassette has to fake the server's memory. Client-side state, the
whole conversation in every request, is easier to log, replay and diff, and it is the only
kind Ollama offers.

**Keep or strip earlier thinking.** Keeping it costs prompt tokens on every later step of the
cycle (152 tokens per step in the measurement above, more for a long plan) and can carry a
wrong plan forward. Stripping it saves the tokens and loses the plan. Measure it per task:
the answer depends on how much each step needs the reasoning behind the previous one.

## Common mistakes

- **Forgetting `"stream": false`.** `/api/chat` streams by default. The reply is several JSON
  lines, and `response.json()` fails on the second one with "Extra data".
- **One parser for both shapes.** Arguments are an object on `/api/chat` and a string on the
  OpenAI-shaped routes. Calling `json.loads` on a dict raises `TypeError`, and an assistant turn
  sent back to `/api/chat` with its arguments as a string is refused with a 400 (Ollama 0.32.11
  says "Value looks like object, but can't find closing '}' symbol").
- **Results without the call.** The tool messages go after the assistant turn that made the
  calls, every time. Ollama does not check: a tool message with no call before it is accepted,
  and the model answers a conversation that makes no sense. OpenAI's API rejects it.
- **No bound.** A small model that searches, reads, and searches again will do it until
  something stops it. Count model calls and tool calls, and stop on a repeated call with the
  same arguments.
- **Reading a cut-off reply as an answer.** `done_reason: "length"` (or `finish_reason`
  `"length"`) means the output cap ended the reply. The content can be empty or half a JSON
  object. Treat it as its own failure, not as a refusal or a schema problem.
- **Trusting the status code alone.** A missing model is a 404 with
  `{"error": "model '...' not found"}` and httpx does not raise for it, so check the status and
  read `error`. In a stream, a failure after the first line arrives as a line with `error` on a
  200.
- **`tools` and `format` in one request.** See the trade-off above: the reply can break on the
  very turn that needed a tool call.
- **Feedback as a user message mid-cycle, with thinking on.** It ends the cycle in Qwen3's
  template and drops the thinking that came before it. Put the problem in the tool result when
  it is about a tool call; keep the user message for a rejected final answer.
- **`previous_response_id` on Ollama.** Accepted and ignored. Resend the items.
- **`tool_choice` to force a call.** Ollama's native API has no such option and its `/v1`
  layer ignores it, so forcing or forbidding a call is a prompt instruction.
- **The prompt on your own span.** The framework spans are redacted before export; the app's
  own spans are exported as the app wrote them (`src/slop_academy/tracing.py:_framework_pii_redactor`
  skips them). An `llm.chat` span of yours records counts and sizes, never the messages.
- **Missing counters as zero.** The counters come on the reply's closing line, so a stream
  that broke off has none, and other servers name them differently. Pass None to
  `Usage.add_tokens()`, which leaves the totals unknown instead of wrong.

## How to debug it

- **Read the wire first.** In a test, `ScriptedOllama.bodies` holds every request as it was
  sent. Against the real server, wrap a recording transport in `model_transport()` and build
  the client inside it, the way lab 51's cassettes work, or log `request.content` from an
  httpx event hook.
- **Replay one request by hand.** Save the body and send it again:
  `curl -s localhost:11434/api/chat -d @body.json`. If curl gets the same reply, the problem is
  the request, not your parsing.
- **See what the template made of it.** `ollama show <model> --template` prints the template.
  Send the same conversation with and without a field (the thinking, a tool message) and
  compare `prompt_eval_count`: the difference is what the template rendered. That is how the
  numbers in "Reasoning across tool turns" were taken.
- **Read the run's own record.** `./slop ask -e <engine> --json` shows `trace` (the steps),
  `tool_log` (each call, its status and its reason), `usage` and `thinking`. In an eval report
  the same fields sit on every row, and `./slop eval diff` shows the cases where the path
  changed.
- **Compare with a framework engine.** Run the same question through `lc-agent` or
  `pydantic-ai` with a recorder installed and diff the two request sequences. The difference is
  what the framework does that your loop does not.

## In production

- **Two timeouts.** One per model call (`SLOP_LLM_TIMEOUT_S` here) and one for the run, since
  twelve calls under the per-call limit can still take minutes.
- **Retry the transport, not the content.** A refused connection or a 503 can be retried with
  backoff. A 200 with a bad reply is the loop's business: feed the problem back, do not resend
  the same request.
- **Tools with side effects.** A retried request or a resumed run can execute the same call
  twice. Give side-effecting calls an idempotency key, or record that they ran before running
  them (lab 15).
- **Budgets.** Tokens per run and per user, with the run's cost known before it is spent (lab
  32), and the context kept inside the window as tool results pile up (lab 35).
- **Observability.** Name model-call spans `llm.*` and put the OpenInference attributes on them
  (`llm.model_name`, `llm.token_count.prompt`, `llm.token_count.completion`), with message
  content only after redaction.
- **Portability.** One adapter per API shape (Chat Completions, a native dialect, Responses)
  behind the same loop, and the provider's rules for reasoning in the adapter, not in the loop.
- **Untrusted output.** A tool's result is data, not instructions. Run it through the same guard
  as retrieved text before the model reads it (`RunState.screen_tool_output()` for server
  tools).

## Questions you should be able to answer

- **What does a framework's agent loop do on each turn, in order?** Build the request from the
  system prompt, the history and the tool schemas; call the model; if the reply has tool calls,
  validate each, run the valid ones, append the assistant turn and one tool message per call and
  loop; if it is a final answer, validate it against the output schema and finish or feed the
  problems back; stop when the answer is accepted or a bound is hit.
- **Which stop conditions does a loop need, and why can it not rely on the model?** Limits on
  model calls, tool calls, tokens and wall-clock time, plus a check for the same call repeated
  and for a reply cut off by the output cap. A model that keeps calling a tool never decides to
  stop, and LangChain's `create_agent` would otherwise run up to its graph's 9,999-step
  recursion limit.
- **How do tool-call arguments differ between Ollama's `/api/chat` and the OpenAI-shaped
  routes?** A JSON object on `/api/chat`, a JSON string in Chat Completions and in Responses
  `function_call` items. A parser written for one breaks on the other.
- **How is a tool result matched to its call in each shape?** By position after the assistant
  turn with `tool_name` (or `tool_call_id`) on `/api/chat`, by `tool_call_id` in Chat
  Completions, and by `call_id` on a `function_call_output` item in Responses.
- **What does Responses add over Chat Completions?** Items instead of messages, `reasoning`
  items that carry a model's reasoning between calls (encrypted for hosted models), flat tool
  definitions, separate `instructions`, built-in provider tools and optional server-side state
  through `store` and `previous_response_id`.
- **What state does Ollama's `/v1/responses` keep?** None. `previous_response_id` is ignored
  (the reply echoes it as null), so the client resends every item; a request that relies on
  the stored history is answered without it.
- **What happens to a thinking model's earlier reasoning when the loop leaves it out?** The
  next call starts from the bare tool call and its result. In Qwen3's template the thinking is
  rendered only for turns after the last user message, and only if the request carries it; with
  `qwen3:4b-q4_K_M` on Ollama 0.32.11 the second call's prompt was 388 tokens with it and 236
  without.
- **Why does a validation retry sent as a user message matter with thinking on?** A new user
  message ends the tool cycle, so the template drops the thinking of every earlier turn. The
  `chain` and `lc-agent` engines send their citation retries that way.
- **Which field carries thinking back on each Ollama route?** `thinking` on an assistant message
  to `/api/chat`, `reasoning` on `/v1/chat/completions`, and a `reasoning` input item on
  `/v1/responses`.
- **Why not send `tools` and a JSON-schema `format` in one Ollama request?** On a turn where the
  model wants a tool, the reply can come back broken: empty content, the call written as text
  into `thinking`, and generation running to the cap. Offer tools while it gathers, then make a
  tool-free call with `format` for the answer.
- **What does `done_reason: "length"` tell the loop, and what should it do?** The output cap
  ended the reply, so the content may be empty or cut mid-JSON. Record it as a truncation, raise
  the cap or shorten the context, and do not count it as a refusal or a schema failure.
- **Why must a hand-written engine not put the prompt on its own `llm.chat` span?** The span
  processor that redacts PII only rewrites framework spans; an app span is exported as the app
  set it. Record counts and sizes on it.
- **What does `ollama_http_client()` give a hand-written engine that a bare `httpx.Client`
  does not?** The configured base URL and timeout, and the transport `model_transport()`
  installed, so a test's fake or a cassette recorder sees its requests like the frameworks'.
