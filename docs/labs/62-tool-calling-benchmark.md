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

## Time and requirements

- About 6 hours hands-on: an hour or two for the dataset, the rest for the scorer, the six
  adapters and the harness. Unattended GPU time is about 30 minutes. A 60-case set through
  six paths and two styles is about 720 model calls, most well under a second, and you run it
  three times.
- GPU: the budgeted chat model only, one call at a time. Nothing else loads. The benchmark
  does not touch the index or the embedder, so it can run without `slop ingest`.
- Dependencies: nothing new. LangChain, LangGraph, PydanticAI, ADK, LiteLLM and the `ollama`
  client are all project dependencies already. `jsonschema` (4.26) is installed only because
  another package depends on it. If your scorer validates arguments with it, add it to the
  project's dependencies.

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
  accept. `slop eval run` refuses these sets, because no engine answers them.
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

The benchmark is your harness, not `slop eval run`. A run of it looks like this:

```sh
uv run python scripts/tool_bench.py -d toolcall --styles native,json --repeats 3 --seed 1
```

Then measure the three engines that call tools on golden, as the baseline for the stretch
goal and for comparison with what the benchmark predicts:

```sh
slop eval run -e lc-agent -n 40 --no-judge -x lab62-lca-before
slop eval run -e pydantic-ai -n 40 --no-judge -x lab62-pai-before
slop eval run -e adk -n 40 --no-judge -x lab62-adk-before
slop eval history -p lab62-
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
`slop eval diff` between `lab62-<engine>-before` and a new `-x lab62-<engine>-after` run that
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

---

Solution notes: [solutions/62-tool-calling-benchmark.md](solutions/62-tool-calling-benchmark.md). Open them only after attempting the lab.
