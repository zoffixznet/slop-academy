# Lab 66: an agent loop by hand against the raw model API

## Goal

Write the sixth engine, `raw`, with no agent framework in it: `httpx` against Ollama's
`/api/chat`, 150 to 250 lines. Write the tool schema by hand, parse and validate every tool call
the model makes, run the search, feed the result back, bound the steps and the tokens, handle
malformed calls, and end in the shared `Answer` through the same guarded lifecycle as the
other five engines. Register it, then measure it against `pydantic-ai` and `lc-agent` on the
golden set with paired intervals: the answer metrics, the mean model calls and latency, how it
handled each kind of malformed call (a table you design and test), its line count, and the
list of framework behaviours you had to write yourself and the ones you left out.

## Time and requirements

- About 5 hours hands-on: an hour to read the wire format and write the first tests against
  the scripted server, two for the loop, the rest for the malformed-call table and the write-up.
  Unattended GPU time is about an hour: three 40-case golden runs with the judge (10 to 15
  minutes each), the red-team set through each engine, and one more `raw` run after your
  first fixes. Each stretch goal adds about 30 minutes of GPU time.
- GPU: the budgeted chat model and the embedder, one call at a time, as for any eval run.
  The second stretch goal swaps in lab 61's hybrid `qwen3:4b-q4_K_M` under a derived tag with
  `num_ctx` 8192. It does not fit next to the default chat model, so `ollama stop
  slop-qwen3-4b-instruct` first, and keep the judge on the same tag.
- Dependencies: nothing new. `httpx` (0.28.1) is a project dependency already. The `ollama`
  Python client and the `openai` SDK are installed too, as dependencies of the frameworks; do
  not build the engine on either, because each hides the wire this lab is about.

## Before you start

- [The agent loop by hand](../field-guide/agent-loop.md): the whole page. "The two API shapes"
  and "Reasoning across tool turns" are what the stretch goals measure, and "Common mistakes"
  lists the failures your tests should script.
- [Tool protocols](../field-guide/tool-protocols.md): "The concept" and "Benchmarking tool
  calling", for what a bad call looks like on a small local model and what each framework
  repairs before you see it.
- [Structured output validation](../field-guide/structured-output.md): "Design trade-offs and
  alternatives". Your final answer is structured output, through a tool or a format.
- [Framework comparison](../field-guide/framework-comparison.md): "Tool definition and
  validation" and "When the model misbehaves", the behaviours your loop replaces.
- Reading the source: [Ollama](../field-guide/reading-the-source/ollama.md), items 1, 3 and 8
  (the request and message types, `ChatOllama`'s translation, LiteLLM's), and question 1;
  [PydanticAI](../field-guide/reading-the-source/pydantic-ai.md), items 2, 3 and 10 (the
  agent graph's nodes, `process_tool_calls`, `UsageLimits`); and
  [LangChain](../field-guide/reading-the-source/langchain.md), items 9 and 10 (`create_agent`
  and the middleware hooks). These are the loops you are writing by hand.
- Walkthrough: [lc-agent](../field-guide/walkthroughs/lc-agent.md), to see where a framework
  loop validates, retries and falls back, step by step.
- Failure modes [5, tool not called](../field-guide/failure-modes.md#5-tool-not-called) and
  [6, malformed structured output after retries](../field-guide/failure-modes.md#6-malformed-structured-output-after-retries),
  the two your loop meets first.
- Design rationale: [the shared Engine interface](../design-rationale.md#the-shared-engine-interface)
  and [validated outputs with bounded retries](../design-rationale.md#validated-outputs-with-bounded-retries).
- Cookbook: [1. Add an engine](../cookbook.md#1-add-an-engine) and
  [2. Add a tracing span](../cookbook.md#2-add-a-tracing-span).
- Related labs: [26](26-tool-calling-reliability.md) measures how often the framework loops
  call `search_docs`, [62](62-tool-calling-benchmark.md) uses the raw API as a single-turn
  control with no loop, [61](61-reasoning-mode-control.md) turns thinking on, and
  [51](51-record-and-replay.md) records model HTTP to cassettes.

## Background

Every engine here answers through a framework, and every framework runs the same loop behind
its API: request, reply, tool calls checked and run, results appended, repeat until an answer
validates or a bound stops it. What the framework adds on the way is easy to credit to the
model: LangChain re-parses string arguments that look like JSON, PydanticAI validates
arguments with pydantic and asks again, ADK turns JSON written as text into a function call,
and each sends its own request to its own endpoint. Writing the loop once by hand is how you
find out which of those you rely on, and it is the part of an agent an interviewer can ask you
to write on a whiteboard. It is also where a production system ends up when a framework's loop
is too slow, too opaque or too hard to bound.

The shape of the API matters as much as the loop. Ollama's native `/api/chat` is a dialect of
Chat Completions: messages in, one message out, arguments as a JSON object, `done_reason` and
`prompt_eval_count`. Ollama 0.32 also answers `/v1/chat/completions` and `/v1/responses`, the
items-based shape that replaced OpenAI's Assistants API and that carries a reasoning model's
reasoning between calls. A thinking model plans its tool calls in its thinking, and a loop that
drops that thinking when it sends the conversation back silently changes what the next call
sees. The field-guide page measured how much: a 236-token prompt grew to 388 with one turn of
thinking kept.

These pieces already exist:

- The engine contract: `Engine` and `REGISTRY` in `src/slop_academy/engines/base.py`, and
  `RunState` in `src/slop_academy/engines/common.py` with `guard_input()`,
  `set_retrieved()`, `record_tool_call()`, `note_thinking()`, `schema_problem()`,
  `schema_failure()`, `failed()`, `blocked()` and `finish()`. `Engine.__init_subclass__` wraps
  your `answer()` in the `engine.answer` span and the answer cache.
- The prompt and the checks: `system_prompt()`, `format_context()`, `user_prompt()` and
  `retry_feedback()` in `src/slop_academy/engines/common.py`, `citation_problems()` in
  `src/slop_academy/citations.py`, and `Answer` in `src/slop_academy/schemas.py`.
- The HTTP client: `ollama_http_client()` in `src/slop_academy/llm.py` returns an
  `httpx.Client` on `SLOP_OLLAMA_BASE_URL` with `SLOP_LLM_TIMEOUT_S`, sending through whatever
  `model_transport()` installed. `translate_errors()` turns a refused connection, a timeout or
  a model-not-found message into the errors the CLI explains, and `ollama_think()` turns
  `SLOP_REASONING` into the `think` value the other Ollama paths send.
- Tracing: `span()` in `src/slop_academy/tracing.py` gives a span named `llm.*` the
  OpenInference LLM kind and one named `tool.*` the TOOL kind, and `report_tool_call()`
  records each emitted call for lab 62's harness.
- A scripted server: `ScriptedOllama` in `tests/fake_ollama.py`, with `chat_reply()` and
  `tool_call()` for `/api/chat` and `responses_reply()`, `function_call_item()`,
  `message_item()` and `reasoning_item()` for `/v1/responses`, all in the shapes Ollama 0.32
  sends. It streams when a request does not turn streaming off, as the server does, and fails
  the test on a request it has no reply for.

## Where to work

- The engine: a new module in `src/slop_academy/engines/`, `raw.py`, with a
  `RawEngine(Engine)` whose `name` is `"raw"`. Register it in
  `src/slop_academy/engines/base.py:REGISTRY` and give it a line in
  `src/slop_academy/web/app.py:ENGINE_NOTES`, as the cookbook's first recipe does.
  `answer()` builds one `RunState`, guards the input, runs your loop, and ends in `finish()`,
  `blocked()`, `failed()` or `schema_failure()`, so the output guard always runs.
- The request: the model is `settings.ollama_tag(settings.chat.name)`; `options` carry
  `settings.temperature` and `settings.num_ctx` (never more than the Modelfile's) and a
  `num_predict`; `keep_alive` is `settings.ollama_keep_alive`; `think` comes from
  `ollama_think(settings.reasoning)`. A chat model on another provider is a `ConfigError`, not
  a silent fallback.
- The tools: `search_docs` with a JSON schema you write, and a way to deliver the answer (an
  answer tool whose parameters are `Answer.model_json_schema()`, or a last tool-free call with
  that schema as `format`).
- Tests: a new file in `tests/`, `test_engine_raw.py`, with the `runtime` fixture (an in-memory index over the
  fixture corpus) and `ScriptedOllama` installed through `model_transport()` when the engine
  is built. One test per row of your malformed-call table, plus the happy paths: search then
  answer, answer without a search, a blocked question that sends nothing.

## Hints

- Write the tests first, against the scripted server. A fake you write yourself agrees with
  your parser's mistakes; `tests/fake_ollama.py` was written against the server's replies.
- Decide what happens to each bad call before you write the loop, and keep it as a table:
  a tool that does not exist, arguments that are not an object, a missing or empty `query`,
  a second identical search, an answer that does not validate, an answer whose citations
  fail, a reply cut off at `num_predict`, content that holds `<tool_call>` text instead of a
  call. For each: reject it and say why in the tool message, retry with feedback, or fail the
  run. `record_tool_call()` takes `status="rejected"` and a `reason`, which the eval rows keep.
- Match the frameworks' bounds (12 model calls in `lc-agent`, `pydantic-ai` and `adk`, and 6
  tool calls in the first two), or the comparison measures your bounds instead of your loop.
- Send what ChatOllama sends. Install a recorder with `model_transport()`, run one question
  through `lc-agent`, and compare its first request with yours: options, `keep_alive`, `think`,
  the tool schema. A difference there is a difference in the results.
- Count what the eval columns read: one `llm_calls` per request, `add_tokens()` with
  `prompt_eval_count` and `eval_count` (None when absent), one `tool_calls` per search that ran,
  one `retries` per feedback round.
- Every search result goes through `run.set_retrieved()`: that is the context guard, and the
  citations can only name what the run retrieved. Merge the results of several searches, as
  `lc-agent` does, or a second search makes the first one's citations invalid.
- `lc-agent` and `pydantic-ai` search on the model's behalf when it answers without searching
  (`by="engine"` in the tool log). Decide whether `raw` does, because it moves `mean_tool_calls`
  and the answer metrics, and say which way you went.
- Do not send `tools` and a JSON-schema `format` in one request. The field-guide page shows
  what Ollama did with the pair.
- Wrap the HTTP calls in `translate_errors()`, and read the status code yourself: httpx does
  not raise for a 404 whose body says the model is not pulled.
- A span per model call (`llm.chat`) and per tool run (`tool.search_docs`) gets you the
  Phoenix view the instrumentors give the frameworks. Put counts on them, never the messages:
  an app span is exported as you set it.
- Count lines the same way for every engine you compare with (non-blank, non-comment lines of
  the module), and list what `raw` does not do: streaming, parallel calls, other providers,
  approvals.

## Eval command

```sh
./slop eval run -e pydantic-ai -n 40 -x lab66-pai
./slop eval run -e lc-agent -n 40 -x lab66-lca
./slop eval run -e raw -n 40 -x lab66-raw --note "hand-written loop, first version"
./slop eval diff <lab66-pai run> <lab66-raw run>
./slop eval diff <lab66-lca run> <lab66-raw run>
./slop compare -e raw -e pydantic-ai -e lc-agent -d redteam -x lab66-redteam
./slop eval history -p lab66-
```

Report one table with a row per engine: `citations_valid`, `refusal_correct`, faithfulness,
coverage, `mean_llm_calls`, `mean_tool_calls` and `mean_latency_s`, each with its interval,
and the line count. Then the two paired diffs, and for every metric whose interval is clear of
zero, the place in your loop or in the framework that causes it. Then the malformed-call table:
the kind, what the model sent, what the loop did, the outcome, and the test that pins it, with
how often each kind showed up in the 40 real runs (the `tool_log` reasons and the `trace`
steps on the rows). Finish with the list of behaviours you re-implemented and the ones you
left out. On the red-team set the input guard is shared, so every engine should block the same
input attacks; a case `raw` lets through that the others block is a bug in your lifecycle.

## Stretch goal

First, the same loop against `/v1/responses` on the same server, as a second engine or a
setting of yours. List what changes (items instead of messages, `instructions`, flat tool
definitions, arguments as strings, `call_id`, `reasoning` items) and check what Ollama keeps:
send `previous_response_id` with only the new items and see whether the model still has the
conversation. Run it as `-x lab66-raw-responses` and diff it with `lab66-raw`.

Second, carry the reasoning. With lab 61's hybrid model as the chat model and
`SLOP_REASONING=on`, run `raw` twice on the trajectory set, once sending each assistant turn's
`thinking` back within the tool cycle and once stripping it (a setting you add):

```sh
SLOP_REASONING=on ./slop eval run -e raw -d trajectories -x lab66-traj-keep
SLOP_REASONING=on ./slop eval run -e raw -d trajectories -x lab66-traj-strip
./slop eval diff <lab66-traj-keep run> <lab66-traj-strip run>
```

Score the paths with lab 36's trajectory scorer if you built it, or against the expected calls
`load_trajectories()` reads, with `run_tool_calls()` from `src/slop_academy/evals/trajectories.py`.
Report trajectory accuracy and `peak_input_tokens` paired by case. Then send one citation
retry as a user message and one as a tool message and compare what the template kept.

## Checkpoint questions

1. Your loop and `lc-agent` send the same model the same question with the same settings.
   Name two places where their answers can still differ that have nothing to do with the
   model, and the record in your eval rows that shows each.
2. Which row of your malformed-call table did the real runs never hit, and how do you know
   the handling is right anyway? What would make it show up in a real run?
3. A thinking model's earlier thinking reaches the next call on `/api/chat` only under two
   conditions. What are they, and which of your loop's own messages can break the second?

---

Solution notes: [solutions/66-agent-loop-by-hand.md](solutions/66-agent-loop-by-hand.md). Open them only after attempting the lab.
