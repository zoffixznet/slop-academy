# Lab 62: a tool-calling benchmark across the five frameworks

## Goal

Find out how well the local model calls tools when the tool is not `search_docs` and the
question has nothing to do with the docs, and how much of what you see is the model and how
much is the framework in between. Build a small benchmark in the style of BFCL, the Berkeley
Function Calling Leaderboard. You need three parts. The first is a dataset of cases in six
categories: a simple call, a choice among several tools, parallel calls, a missing required
argument (the model has to ask), an irrelevant question (no call at all), and nested JSON
arguments. The second is a scorer that checks every response for schema validity, the right
function, exact arguments, hallucinated tools and unnecessary calls. The third is a harness
that offers each case's tools to the model through the five frameworks: LangChain, LangGraph,
PydanticAI, Google ADK and LiteLLM. The raw Ollama chat API runs beside them as the control,
with no framework at all.

Run every path in two calling styles. Native tool calling sends the tools in the request.
JSON mode describes the tools in the prompt and asks for a schema-constrained JSON reply.
Report the results per path, per style and per category, with intervals. Explain every
difference between a framework and the control that is clear of zero, and point at the code
that causes it.

[Part 2](#part-2-tool-context-scaling-many-tool-schemas-tool-search-on-demand-and-code-mode),
after the checkpoint questions, takes the same benchmark from a handful of tools to a hundred:
what every schema costs in the window, where accuracy falls, and whether retrieving the tools
on demand gets it back.

## Time and requirements

- About 10 hours hands-on: 6 for part 1 (an hour or two for the dataset, the rest for the
  scorer, the six adapters and the harness) and 4 for part 2 (the distractor pool, the padding
  and the window accounting, tool retrieval and the search tool). The code-mode stretch goal
  of part 2 adds 2 to 3 hours.
- Unattended GPU time is about 30 minutes for part 1 and about an hour for part 2. Part 1's
  60-case set through six paths and two styles is about 720 model calls, most well under a
  second, and you run it three times. Part 2 runs the set at four tool counts on two paths,
  then twice more with retrieval, twice each. A request that fills the window takes about
  twenty times the prompt time of one of part 1's.
- GPU: the budgeted chat model, one call at a time. Part 1 loads nothing else, does not touch
  the index or the embedder, and can run without `./slop ingest`. Part 2 also loads the
  budgeted embedding model to embed the tool descriptions. The two fit the budget together,
  as they do for every engine. Part 2 needs no index either.
- Dependencies: nothing new. LangChain, LangGraph, PydanticAI, ADK, LiteLLM and the `ollama`
  client are all project dependencies already. `jsonschema` (4.26) is installed only because
  another package depends on it. If your scorer validates arguments with it, add it to the
  project's dependencies. Part 2's code-mode stretch runs the model's programs in the sandbox
  from [lab 52](52-sandboxed-code-execution.md) (yours, or the `sandbox.py` module on the
  `solutions/lab-52` branch), with whatever that sandbox needs.

## Before you start

- [Tool protocols](../field-guide/tool-protocols.md): "The concept", "Where this repo uses
  it" and "Benchmarking tool calling". The last one covers the BFCL categories, where each
  framework puts the calls it parsed and the ones it could not, the repairs it makes on the
  way, and the pitfalls of small local models.
- [Structured output validation](../field-guide/structured-output.md): "Design trade-offs and
  alternatives". JSON mode is constrained decoding, and a tool call is structured output that
  arrives through another channel.
- [Framework comparison](../field-guide/framework-comparison.md): "Tool definition and
  validation" and "When the model misbehaves". They explain why one bad call looks different
  in each framework.
- [Judge statistics](../field-guide/judge-statistics.md), for bootstrap intervals and paired
  differences on small sets.
- Reading the source: [Ollama](../field-guide/reading-the-source/ollama.md) (tools on the chat
  API), [LangChain](../field-guide/reading-the-source/langchain.md),
  [PydanticAI](../field-guide/reading-the-source/pydantic-ai.md),
  [Google ADK](../field-guide/reading-the-source/google-adk.md) and
  [LiteLLM](../field-guide/reading-the-source/litellm.md). Each framework turns a schema into
  a request and a response into calls in its own code. Read those functions before you trust
  a row of your table.
- Failure mode [5, tool not called](../field-guide/failure-modes.md#5-tool-not-called), the
  end-to-end symptom that this benchmark studies in isolation.
- Related labs: [26](26-tool-calling-reliability.md) measures the same model on the real
  engines and the real tool, [21](21-structured-output-modes.md) compares output modes, and
  [36](36-trajectory-evals.md) scores whole tool trajectories rather than single turns.
- For part 2: [Tool protocols](../field-guide/tool-protocols.md), "Many tools: schema
  budgets, tool search and code mode" (what a schema costs, what Ollama does with a prompt
  past the window, tool retrieval, search on demand and code mode).
  [Context engineering](../field-guide/context-engineering.md), "The concept": tool schemas
  are part of the window like everything else.
  [Agent tools and sandboxing](../field-guide/agent-tools-and-sandboxing.md), "The concept",
  before the code-mode stretch goal. [Lab 35](35-context-engineering.md) does the window
  accounting for retrieved chunks, [lab 24](24-metadata-filters-and-source-routing.md) routes
  a question to sources rather than to tools, and [lab 10](10-mcp-search-docs.md) and
  [lab 63](63-mcp-tool-poisoning.md) are where large tool listings come from and what a
  hostile one carries.

## Background

A tool call is the point where a model's output becomes a program's input. If the function
name is wrong, an argument is invented, or a call is made where none was needed, something
runs that should not have. End-to-end evals mix that up with retrieval and answer quality.
Lab 26 counts how often the engines search, but `search_docs` takes one string, so it cannot
tell a model that picks the wrong tool from one that fills arguments badly. A tool-calling
benchmark removes everything else. It gives a question and a set of tools, takes one model
turn, and compares the calls against the expected ones without running anything.

BFCL, from UC Berkeley's Gorilla project, is the best-known benchmark of this kind. Its first
version set the categories this lab borrows: simple, multiple (choose one of several tools),
parallel, parallel-multiple, and relevance detection (no tool fits, so no call). It also set
the method. An AST check parses each call and compares the function name, the required
parameters, unexpected parameters, the types, and each value against a list of acceptable
values. Parallel calls are matched without regard to order. Later versions added multi-turn
cases with missing parameters and missing functions, and then agentic tasks. The missing
argument category here is the single-turn form of that idea: the right response is a
question back to the user, not a call with a value the model made up.

The same weights behave differently behind different frameworks, because each one builds the
request and reads the response its own way:

- The wire differs. `ChatOllama` (langchain-ollama 1.1.0, which LangGraph shares) and
  LiteLLM's `ollama_chat/` provider (LiteLLM 1.110.0, under ADK 2.14.1's `LiteLlm`) call
  Ollama's native `/api/chat`. There the arguments come back as a JSON object. PydanticAI
  2.70.0 calls the OpenAI-compatible `/v1/chat/completions`, where they come back as a JSON
  string.
- The parsing differs. `ChatOllama` re-parses string values that look like JSON objects or
  arrays into structures. ADK's `LiteLlm` repairs Python-literal arguments, and when the
  model writes a JSON object as text instead of a tool call, ADK turns it into a function
  call. A row can score better than the control for reasons that have nothing to do with the
  model.
- The validation differs. LangGraph's `ToolNode` checks the tool name, and checks arguments
  only against a pydantic `args_schema`, not a JSON Schema dict. PydanticAI validates them
  with pydantic and asks the model again. The raw API validates nothing.

These pieces already exist:

- `kind: toolcall` datasets. `load_dataset()` returns a `ToolCallSet`
  (`src/slop_academy/evals/datasets.py`): the tools once, as `ToolSpec` entries with a name, a
  description and a JSON Schema, and cases with a question, a category, the tools offered and
  the `ExpectedCall`s. The loader rejects a case that does not fit its category, an expected
  call to a tool the case does not offer, and an expected argument the tool does not declare.
  `ToolSpec.openai_tool()` gives the entry that Ollama's chat API, LiteLLM and `bind_tools`
  accept. `./slop eval run` refuses these sets, because no engine answers them.
- The capture hook. `report_tool_call()` in `src/slop_academy/tracing.py` turns one emitted
  call into an `EmittedToolCall` (`src/slop_academy/schemas.py`). The record holds the name,
  the raw arguments, the parsed object (or None, with the reason), the source that reported
  it, and the eval case it belongs to. The call lands in every open `capture_tool_calls()`
  block and, when tracing is on, as a `tool_call.emitted` event on the current span. Parsing
  is strict JSON on purpose, so you can tell a framework's repair from what the model sent.
- The model factories in `src/slop_academy/llm.py`: `langchain_chat_model()`,
  `pydantic_ai_model()` and `adk_model()`. They point each framework at the budgeted tag with
  thinking off, so your adapters can start from the same configuration the engines use.
- `bootstrap_mean()` and `paired_bootstrap()` in `src/slop_academy/evals/stats.py`, for
  rates with intervals and differences paired by case.

## Where to work

- The dataset: a new file in `evals/datasets/`, `toolcall.yaml`, with `kind: toolcall` and
  a dataset card at the top like the other sets have. One case looks like this:

  ```yaml
  kind: toolcall
  name: toolcall
  tools:
    - name: get_weather
      description: Current weather for a city.
      parameters:
        type: object
        properties:
          city: {type: string}
          unit: {type: string, enum: [celsius, fahrenheit]}
        required: [city]
  cases:
    - id: tc-simple-01
      question: What is the weather in Lisbon, in celsius?
      category: simple
      tools: [get_weather]
      expected_calls:
        - {name: get_weather, arguments: {city: Lisbon, unit: celsius}}
  ```

  Eight to ten cases per category is enough to see the big differences and too few to see
  the small ones. Say so in the card.
- The scorer: a module of your own in `src/slop_academy/evals/` (say `toolcalls.py`). Give
  it a function that takes a case, the set, the `EmittedToolCall`s and the reply text, and
  returns named assertions, as `StructureChecks` in `src/slop_academy/evals/evaluators.py`
  does for engine results.
- The adapters: one per path, each taking the question and the case's `ToolSpec`s, making one
  model turn without running any tool, and reporting every call with
  `report_tool_call(name, arguments, source=...)`. Also keep the reply text, because the
  missing-argument and irrelevant categories are scored on it.
- The harness: a script in `scripts/` (say `tool_bench.py`). Loop over paths, styles, cases
  and repeats inside `capture_tool_calls()`, set the case id with `tracing.set_case_id()` so
  every record carries it, write one JSON line per response under the data dir, and print
  the table.
- Tests: the scorer on hand-written `EmittedToolCall` lists, one per assertion and per
  category. Then each adapter with a fake model: `FakeToolCallingChat` in
  `tests/test_engine_lc_agent.py`, PydanticAI's `FunctionModel`, `ScriptedAdkModel` in
  `tests/test_engine_adk.py`, and an `httpx.MockTransport` for the raw and LiteLLM paths.

## Hints

- Write the scorer first and test it on calls you made up by hand. A scorer bug looks exactly
  like a framework difference.
- Decide what "exact arguments" means before you see any results, and write the decision in
  the card. Do strings compare after trimming and case-folding? Is `1` equal to `1.0`? Does
  an optional argument left at its default count as a match? `ExpectedCall.alternatives`
  holds the other values you accept. BFCL's answer is a list of acceptable values per
  parameter.
- Parallel cases need a matching, not a comparison. Pair each expected call with at most one
  emitted call, in any order. A duplicate call is then an unnecessary call, not a second
  match.
- Keep the failures apart. A call to a tool that was not offered is a hallucinated tool. A
  call on an irrelevant or missing-argument case is an unnecessary call. On a
  missing-argument case, a call with an invented value is the worst result of all: it runs,
  and nothing downstream knows the value was made up.
- Record two layers when a framework disagrees with the control. Report what the framework
  handed you, and also what came over the wire: `model_transport()` in
  `src/slop_academy/llm.py` sees every LangChain and PydanticAI request, and LiteLLM has its
  own logging callbacks. Without both, you cannot say which side made the difference.
- Stopping at the call takes a different move in each framework. PydanticAI has external
  tools whose calls end the run as deferred requests. ADK's `before_tool_callback` can return
  a result without running the tool. LangGraph's `ToolNode` runs the stubs you give it, so
  decide what the LangGraph row is meant to show. Check the reading guides for the exact
  names.
- A JSON-mode schema can enumerate the offered tool names, which a native call cannot. Then
  ask yourself how a JSON-mode reply would ask the user for a missing argument. If your
  schema has no way to do it, the category measures your schema, not the model.
- `tool_choice` gets you nothing on Ollama. The native API has no such option, and the
  OpenAI-compatible one accepts it and ignores it, so "force a call" and "forbid a call" are
  prompt instructions, not request options. Keep the prompt the same on every path, or the
  prompt becomes the variable.
- Hold everything else fixed: temperature 0, a fixed `seed` in the options, the same
  derived tag (so the same `num_ctx`), and thinking off on every path. Even then, run three
  repeats and count the cases whose result changed. That disagreement rate is your noise
  floor.
- Ten cases per category give intervals near plus or minus 0.3. Compare paths on the whole
  set, paired by case with `paired_bootstrap()`, and treat the per-category columns as a
  description, not a ranking.

## Eval command

The benchmark is your harness, not `./slop eval run`. A run of it looks like this:

```sh
uv run python scripts/tool_bench.py -d toolcall --styles native,json --repeats 3 --seed 1
```

Then measure the three engines that call tools on golden, as the baseline for the stretch
goal and for comparison with what the benchmark predicts:

```sh
./slop eval run -e lc-agent -n 40 --no-judge -x lab62-lca-before
./slop eval run -e pydantic-ai -n 40 --no-judge -x lab62-pai-before
./slop eval run -e adk -n 40 --no-judge -x lab62-adk-before
./slop eval history -p lab62-
```

Report one table with a row per path and style and a column per assertion of your scorer.
Each cell is a rate with its interval (`bootstrap_mean()`). Add the mean latency per call and
the disagreement rate across repeats. Then give a second table of paired differences between
each framework and the raw control, on overall correctness (`paired_bootstrap()`), and
explain every row whose interval is clear of zero by naming the function that causes it.
Does the order of the frameworks on the benchmark match `mean_tool_calls` and the share of
`fallback_search` in the three golden runs? If not, say why.

## Stretch goal

Take the largest effect you found and fix it where an engine meets it. That could be a tool
description, a schema change, or the repair a framework applies or lacks. Show with a paired
`./slop eval diff` between `lab62-<engine>-before` and a new `-x lab62-<engine>-after` run that
the engine's tool use moved and `schema_valid` and `refusal_correct` did not drop. As a second
stretch, add a multi-turn missing-argument category in the style of BFCL's later versions:
the harness answers the model's question, and the call that follows has to be complete.

## Checkpoint questions

1. The LangChain and LangGraph rows send the same request through the same `ChatOllama`
   client. Where can their scores still differ, and which records in your capture show it?
2. A framework scores higher than the raw control on "right function". Name two places in the
   installed code where that can come from without the model doing anything better. How does
   recording the wire as well as the framework's output tell them apart?
3. Missing-argument cases score very differently in native and JSON mode. How much of that is
   the model, and how much is the reply format each style gives it to ask with?

## Part 2: tool-context scaling: many tool schemas, tool search on demand, and code mode

### Goal

Part 1 offered each case one to four tools. An agent wired to a few MCP servers is offered
dozens, and every schema goes into the prompt on every turn. Measure what that does to the
same model. Pad every case of your part 1 set with distractor tools until it offers 5, 20,
50 and 100 schemas, and report against the number of tools:

- tool selection and argument accuracy, with part 1's scorer: `right_function`,
  `exact_arguments`, `no_unnecessary_call` and `correct`, each with an interval over cases;
- the prompt tokens each request cost, read from the server's `prompt_eval_count` and not
  estimated, as a share of the chat model's window (8,192 tokens on the budgeted tag);
- the point where the prompt no longer fits the window, and what the server and each framework
  path hand back there.

On the budgeted model, 100 schemas will not fit the window; that row of the table is a
finding, not a failed run. Then fix it the way agents over large APIs now do: retrieve the
tools instead of sending all of them. Embed every tool's description once, offer each case the top-k tools for its
question plus a `search_tools` tool the model can call to find others, and measure accuracy,
tokens and model calls again with all 100 tools in the pool. The stretch goal is code mode:
the tools as a typed Python API, one program per question, run in a sandbox.

### Background

A tool schema is prompt text. The chat template renders every offered tool's name,
description and JSON Schema into the system turn, before the conversation, on every request.
A flat schema with two or three described parameters costs on the order of 100 to 150
tokens in Qwen3's template, and a nested one several times that. Published counts for real
deployments start in the tens of thousands of tokens before the user has typed anything
(Anthropic's write-up on tool search describes 58 tools taking about 55,000). The budgeted
tag's window is 8,192 tokens for the prompt and the reply together, so on this model the
cliff comes at a few dozen tools, not a few hundred.

What happens past the window depends on the server and its version, so find out rather than
assume. Ollama 0.32 refuses a single message that does not fit with HTTP 400 and an
`exceed_context_size_error` that names the prompt's token count. A longer conversation, such
as the second request of a search turn, is not refused: Ollama drops its oldest messages,
keeping the system prompt and the last message, until the rest fits. Older releases, and other
servers, cut the prompt to fit and answer as if nothing happened, and then
`prompt_eval_count`, the number of prompt tokens the model evaluated, is the only sign that it
saw less than you sent. Either way a padded benchmark has to record what came back for every
request, not just score the calls. Accuracy usually falls before the window is full: more
candidates, near-miss names, the right tool buried in the middle of a long list, and a small
model's attention spread over a context it was not trained to use well. The field-guide
section in "Before you start" covers both, and what `prompt_eval_count` reports when the
server reuses a cached prefix.

The fixes all stop sending every schema. Tool retrieval embeds the tool descriptions like
documents and offers only the top-k for the question. It costs no model call, and fails
silently when the right tool is not in the top-k. Tool search on demand also gives the model
a `search_tools` tool: when nothing offered fits, the model searches, the harness answers
with the matches, and their schemas join the next turn. Hosted platforms ship the same idea
as deferred tools that load on demand. It costs a turn whenever the model searches, and lets
it recover from a retrieval miss. Code mode goes further. The model reads the tools as a
typed Python API and writes one program that calls them, the program runs in a sandbox, and
only what it prints comes back into the context.

These pieces exist:

- `ToolSpec` (`src/slop_academy/evals/datasets.py`) takes two optional fields, and neither
  reaches a model through `openai_tool()`. `tags` labels a tool for your harness and your
  report (`distractor`, `near-miss`). `returns` is a JSON Schema for what a call returns,
  like MCP's `outputSchema`. Native calling never shows it to the model, and a code-mode stub
  turns it into the return annotation. A `kind: toolcall` set with `cases: []` is a tool pool
  that `load_dataset()` validates like any other set.
- `python_stub()` on a `ToolSpec`, and `render_stubs()` in
  `src/slop_academy/evals/tool_stubs.py` for several tools, render tools as keyword-only Python
  function stubs. They carry a `TypedDict` for each nested object, `Literal` for enums, the
  schema's defaults, and every constraint keyword a type cannot carry in the docstring. The
  body is `...`: what a call does is up to your harness.
- `chat_context_window()` and `context_window()` in `src/slop_academy/vram.py` return the
  window the chat model runs with. While the model is loaded that is `context_length` from
  `/api/ps`, and otherwise the Modelfile's `num_ctx`. `OllamaClient.show()` returns the
  whole `/api/show` payload.
- `OllamaEncoder` in `src/slop_academy/store/embeddings.py` embeds with the budgeted embedding
  model and adds the model's document and query prefixes (`embed_documents()`,
  `embed_query()`). The `DenseEncoder` protocol beside it is what a fake for your tests
  implements.
- Your part 1 harness and scorer, and `report_tool_call()` with a `source` of your choice, so a
  call that came out of a search turn or a program is scored like any other.

### Where to work

- The pool: a second file of your own in `evals/datasets/`, say `toolpool.yaml`, with
  `kind: toolcall`, a card, only `tools`, and `cases: []`, with `tags` on each tool. A case
  that offers one tool of its own needs 99 distractors to reach 100, so the pool needs at
  least 99 tools that are not in your part 1 set.
- The padding: a function in your harness that takes a case, the set, the pool, n and a seed,
  and returns the offered list, which is the case's tools plus distractors up to n. Record
  where each expected tool ended up in the list.
- The window: store `prompt_eval_count` per response from part 1's raw path (and the prompt
  token count each framework path reports: `input_tokens` in LangChain's `usage_metadata`,
  PydanticAI's run usage, `usage.prompt_tokens` from LiteLLM), with `chat_context_window()` as
  the denominator, read after the run.
- Tool retrieval: a module of your own in `src/slop_academy/evals/` (say `toolsearch.py`).
  Index the pool and the set's tools once with `embed_documents()`, rank by cosine similarity
  against `embed_query()` of the question, and return the top k. Then the search turn: a
  `ToolSpec` of your own for `search_tools` with one `query` string. When the model calls
  it, reply with the matches' names and one-line descriptions, add their schemas to the
  offered list, and give the model one more turn.
- Tests: the padding (deterministic for a seed, never drops or repeats one of the case's own
  tools, and the n it was asked for), the window share, retrieval with a fake `DenseEncoder`
  whose vectors you choose, and the search turn with a fake model that calls `search_tools`
  first and the real tool second.

### Hints

- Build the pool before you run anything, and give it two kinds of distractor. Unrelated
  tools (an invoicing API next to a weather question) cost tokens. Near-misses
  (`get_weather_forecast` and `get_air_quality` next to `get_weather`) cost accuracy. Tag them
  so the report can tell the two apart. A pool generated from a template is fine for counting
  tokens and useless for measuring selection.
- A near-miss that can also answer the question makes its case unscoreable. Read every
  near-miss against every case it can land in, and keep the ones that are clearly wrong for
  it.
- Position is a variable. Shuffle with a seed per case and record where the right tool sat,
  then report accuracy by position (first, middle and last third of the list) at 50 tools.
  Or fix the position and say so.
- Count the tools' tokens from the server. Send each case once with no tools and subtract.
  Do it on one framework path as well as the raw one: a framework that rewrites or drops
  schema keywords on the way out sends a different count, and comparing the two is how you
  would notice.
- Know what `prompt_eval_count` counts before you trust it. Send the same 50-tool request
  twice in a row and compare the two counts and the two latencies: the server reuses a
  cached prefix, and you need to know whether that shows in the count, the time, or both.
  Then decide whether to rotate cases between sizes so that no two consecutive requests share
  a long prefix.
- To find the cliff, step the list up by ten tools past 50 and record, per request, the
  status, the error and `prompt_eval_count`. A request that fails is a result, not a crash:
  keep the error on the response (part 1's paths already do) and count it in the table, then
  see what each framework makes of it (an exception, a retry, an empty reply). If your
  server cuts instead of refusing, put the right tool first and then last in an over-long
  list to see which end it cut.
- Do not raise `num_ctx` to make the cliff go away without counting its cost. The KV cache
  grows linearly with the window ([Running local models on a VRAM budget](../field-guide/vram-budget.md)),
  and a larger window on the same card means a smaller model or partial offload. If you try
  it, use a derived tag and check `./slop vram` before and after.
- Embed what the model reads: the name and the description, and perhaps the parameter
  descriptions. Measure retrieval on its own first, as recall@k of each case's expected tools.
  The irrelevant and missing-argument cases have no expected tool, so report them apart.
  Without the search tool, end-to-end accuracy cannot beat recall@k.
- Keep the search tool's reply short (names and one line each), and send the schemas only for
  the tools the model then uses. Score the turn after the search with part 1's scorer, and
  report the search call itself apart: it is neither a hallucinated tool nor an unnecessary
  call. A model that calls `search_tools` on an irrelevant question has made one call too
  many.
- A search result is a tool result, so it is untrusted input. A poisoned description
  ([lab 63](63-mcp-tool-poisoning.md)) now reaches the model through the search reply, and the
  same screening applies.
- Count model calls per case and latency next to accuracy. Search on demand trades a second
  turn on some cases for a short prompt on all of them, and whether that is cheaper depends on
  how often the model searches.

### Measurement

The harness and its options are yours. A run of it might look like this:

```sh
uv run python scripts/tool_bench.py -d toolcall --pool toolpool --tools 5,20,50,100 --paths raw,langchain --styles native --repeats 2 --seed 1
uv run python scripts/tool_bench.py -d toolcall --pool toolpool --tools 100 --retrieve 5 --paths raw --styles native --repeats 2 --seed 1
uv run python scripts/tool_bench.py -d toolcall --pool toolpool --tools 100 --retrieve 5 --search-tool --paths raw --styles native --repeats 2 --seed 1
./slop vram
```

Success is one table per path with a row per tool count (5, 20, 50, 100) and columns for
`correct`, `right_function`, `exact_arguments` and `no_unnecessary_call` with intervals, the
mean prompt tokens, the share of the window, how many requests did not fit and what came
back for them (an error, or a prompt that was truncated), and the mean latency. Add accuracy
by distractor kind and by position at 50 tools. Then report recall@k of the retrieval alone at
k = 3, 5 and 10. Report the 100-tool pool with top-5 retrieval, and with top-5 plus
`search_tools`, in the same columns plus model calls per case and the share of cases that
searched. Pair both on `correct` with `paired_bootstrap()` against the 5-tool run and against
the largest tool count whose requests all fit. Say which tool count you would put in front of
this model without retrieval, and why.

### Stretch goal

Code mode. Render each case's tools with `render_stubs()` and ask for one Python program in a
fenced block that calls them and prints what the user needs. Run it in
[lab 52](52-sandboxed-code-execution.md)'s sandbox with an output cap. Inside the sandbox,
put a body behind each stub that records the call (one JSON line per call on a channel you
can tell apart from the program's own output) and returns canned data, then report each call
with `report_tool_call(name, arguments, source="code")` so part 1's scorer scores it. First
compare the prompt tokens of the stubs and of the schemas for the same tools. Then run part
1's cases at 20 and 100 tools and report `correct` next to the share of programs that did not
run at all, by cause (no code block, syntax error, an unknown function, a positional
argument, the sandbox's limits).

Then write eight to ten multi-step tasks where one result feeds the next call ("email me the
tracking status of my three most recent orders"), with fake tools whose `returns` schemas
type the results. Compare code mode against a native tool loop on part 1's raw path that runs
the fake tools until the model stops calling them. Report task success, model calls per task,
and the bytes of tool results that went back into the model's context. Code mode on a 4B
model may fail often. That is a finding, so report it with the failure kinds.

### Checkpoint questions

1. At which tool count did the prompt stop fitting the window, what came back from the server
   and from each framework path, and how far below that count did accuracy start to fall?
2. Retrieval before the first turn and a `search_tools` call on demand fail in different
   ways. Which failure can each one recover from, and what did each cost per case in model
   calls and prompt tokens on your set?
3. Code mode sends stubs instead of schemas and returns only what the program prints. On your
   tasks, which of the two savings was larger, and what did it cost in programs that failed?

---

Solution notes: [solutions/62-tool-calling-benchmark.md](solutions/62-tool-calling-benchmark.md). Open them only after attempting the lab.
