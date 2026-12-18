# Lab 21: structured-output modes compared: native, tool and prompted

## Goal

Measure, rather than assume, how the way you ask for structured output changes reliability.
Run the same `Answer` schema through every mode each framework offers on the local model:
PydanticAI's `NativeOutput`, `ToolOutput` and `PromptedOutput`; LangChain's
`with_structured_output` methods (`json_schema`, `function_calling`, `json_mode`) and
`create_agent`'s `ToolStrategy` versus `ProviderStrategy`; ADK with and without
`output_schema`. For each mode, report the first-try schema validity, the retries it needed,
the extra LLM calls, and whether the answers it produced are any worse, with intervals, and
explain each difference from what actually goes over the wire.

## Before you start

- [Structured output validation](../field-guide/structured-output.md): all of it. "The
  concept" (the three ways to get a schema out of a model), "Where this repo uses it" (the
  mode each engine picked and why), "Common mistakes" (the modes that failed on a local
  model, with numbers) and "How to debug it" (the verdicts and eval columns that show it).
- [PydanticAI](../field-guide/pydantic-ai.md), "Where this repo uses it" and "Common
  mistakes"; [LangChain](../field-guide/langchain.md), "Common mistakes" (the output-mode
  entries); [Google ADK](../field-guide/google-adk.md), "`output_schema` was deliberately
  left unset".
- [Framework comparison](../field-guide/framework-comparison.md), "Structured output modes":
  the four frameworks' modes in one table.
- Walkthroughs: [chain](../field-guide/walkthroughs/chain.md) (one schema-constrained
  generation), [pydantic-ai](../field-guide/walkthroughs/pydantic-ai.md) (`ToolOutput`, the
  validator and the prose fallback), [lc-agent](../field-guide/walkthroughs/lc-agent.md) (the
  Answer tool the model did not call) and [adk](../field-guide/walkthroughs/adk.md) (a
  prompted, not enforced, JSON shape). Each shows what one mode put in the request.
- Reading the source: [PydanticAI](../field-guide/reading-the-source/pydantic-ai.md) (the
  output modes and how each reaches the request),
  [LangChain](../field-guide/reading-the-source/langchain.md) (`with_structured_output` and
  `ToolStrategy`), [Google ADK](../field-guide/reading-the-source/google-adk.md) (the output
  schema processor) and [Ollama](../field-guide/reading-the-source/ollama.md) (`format` and
  `tools` on the chat API, and what the `/v1` layer does with a response format).
- [Exercise 08](../exercises/08-tool-schema.md): pydantic-ai stopped searching on its own.
  A tool schema and an output schema fail in the same ways.
- Failure modes: [6, malformed structured output after retries](../field-guide/failure-modes.md#6-malformed-structured-output-after-retries)
  (its "29 to 40 of 40 under other output modes" is this experiment, recorded),
  [2, paraphrased quotes](../field-guide/failure-modes.md#2-paraphrased-quotes) and
  [5, tool not called](../field-guide/failure-modes.md#5-tool-not-called).
- [Design rationale](../design-rationale.md#validated-outputs-with-bounded-retries): one
  `Answer` model, a bounded retry per engine, and the mode as a class attribute so a lab can
  change it without touching the engine.
- Related: [lab 26](26-tool-calling-reliability.md) measures the tool-calling half of the
  same question per model; [lab 17](17-provider-swap.md) is where the cloud repeat in the
  stretch goal gets its keys and judge.

## Background

The [structured output](../field-guide/structured-output.md) page explains the three ways a
model can be made to return a schema: constrained decoding (the server only lets the model
emit tokens that fit a JSON schema), a tool call whose arguments are the schema, and a prompt
that describes the shape and hopes. Every engine here already picked one, and the reasons are
written down next to the code:

- `chain` (`src/slop_academy/engines/chain.py`) calls `with_structured_output(Answer,
  method=..., include_raw=True)`. The method is the class attribute
  `ChainEngine.structured_method`, `"json_schema"` by default, so Ollama constrains decoding.
  A parse failure comes back as data (`parsing_error`) and is fed back for a bounded retry
  (`generate_retry` in the trace, `retries` on the row).
- `pydantic-ai` (`src/slop_academy/engines/pydantic_ai.py`) has two agents. The main one has
  the `search_docs` tool and the output type `PydanticAIEngine.output_type()`, which is
  `[ToolOutput(Answer), str]`. The tool-free structurer that turns a prose draft into an
  `Answer` uses `structurer_output_type()`, `NativeOutput(Answer)`. The module docstring
  records what was seen on a local model with each mode while the search tool was in the
  request. When the prose path runs, the row's `trace` contains `structure_answer`.
- `lc-agent` (`src/slop_academy/engines/lc_agent.py`) passes `LCAgentEngine.response_format()`,
  `ToolStrategy(Answer)`, to `create_agent`, and falls back to a schema-constrained call when
  the model answers in prose instead of calling the Answer tool.
- `adk` (`src/slop_academy/engines/adk/agent.py`) deliberately leaves `output_schema` unset
  (the comment at the end of `build_agent()` says why), prompts for the JSON shape with
  `ANSWER_FORMAT_HINT` from `src/slop_academy/engines/common.py`, and validates it in the
  workflow's `validate` node.

The framework docs are in the corpus: "Output modes" in
`data/corpus/pydantic-ai/docs/output.md` (Tool Output, Native Output, Prompted Output),
`data/corpus/langchain/src/oss/langchain/structured-output.mdx` (`ToolStrategy`,
`ProviderStrategy`), and the `output_schema` warning in
`data/corpus/adk/docs/agents/llm-agents.md` (with tools in the same request, ADK falls back
to a `set_model_response` tool for most models; the code is
`google/adk/flows/llm_flows/_output_schema_processor.py` in the installed package). Eval
reports carry `schema_valid`, `citations_valid` and the cost rows `mean_llm_calls` and
`mean_retries` (lower is better), each with an interval, and `./slop eval diff` pairs them per
case.

## Where to work

- A new module next to `src/slop_academy/engines/chain.py` with one small subclass per mode:
  `ChainEngine` with another `structured_method`, `PydanticAIEngine` overriding
  `output_type()` (and, for the structurer, `structurer_output_type()`), `LCAgentEngine`
  overriding `response_format()`. Give each its own `name`.
- `src/slop_academy/engines/base.py`: one `REGISTRY` entry per variant, so `./slop eval run -e`
  and `./slop compare -e` accept it (the CLI's engine choices are built from the registry).
- `src/slop_academy/engines/adk/agent.py`: `build_agent()` for an `output_schema=Answer`
  variant; the workflow's `validate` node then receives what ADK made of the schema.
- `tests/test_lab_hooks.py` shows each override taking effect with a fake model;
  `tests/test_engine_pydantic_ai.py` and `tests/test_engine_chain.py` have the fakes for the
  success and retry paths.

## Hints

- Separate two questions the engines mix: structured output with tools in the same request
  (the agentic engines) and without (the chain, and pydantic-ai's structurer). Constrained
  decoding behaves very differently between the two on Ollama, and so do your results. A
  fair comparison changes one thing: the mode, with the same prompt, retrieval, `top_k` and
  retry budget.
- `json_mode` gives you valid JSON, not your JSON: nothing tells the model the field names
  unless the prompt does. The chain's prompt never states the shape; `ANSWER_FORMAT_HINT`
  does. Decide whether adding it is part of the mode or a confound, and say which in the
  note.
- `function_calling` on Ollama relies on the model choosing to call the tool, since Ollama
  ignores `tool_choice` (see the comment at the top of `lc_agent.py`). A model that answers
  in plain text there shows up as a `parsing_error` and a retry, not a crash.
- `PromptedOutput` puts the schema in the instructions and parses the text, so it works with
  any model and fails in the most ways (code fences, trailing prose, a missing field). Note
  which failures PydanticAI repairs for you and which come back as retries.
- First-try validity is the headline number, not final validity: retries hide failures. Get
  it from the rows in `report.json` (`retries == 0` and `status != "error"`), or diff
  `mean_retries`. For pydantic-ai, also count how often `structure_answer` appears in
  `trace`: that is how often the tool-output mode silently became a prose-then-structure
  mode, at the cost of an extra call.
- Look at what each mode sends at least once. With tracing on (`SLOP_TRACING=phoenix`,
  `make phoenix-up`) the LLM spans show the messages, tool definitions and invocation
  parameters: expect a response-format parameter for native output, an extra tool for tool
  output, and the schema written into the instructions for prompted output. If a mode does
  not look the way its name says, that explains its numbers.
- Run each variant with `--no-judge` first: schema and citation validity are deterministic
  and cheap. Add the judge only for the two or three modes that survive, to check that a
  mode which parses well does not answer worse.

## Eval command

```sh
./slop eval run -e chain -n 40 --no-judge -x lab21-chain-schema --note "json_schema (default)"
./slop eval run -e chain-fc -n 40 --no-judge -x lab21-chain-fc --note "function_calling"
./slop eval run -e chain-json -n 40 --no-judge -x lab21-chain-json --note "json_mode"
./slop eval run -e pydantic-ai -n 40 --no-judge -x lab21-pai-tool --note "[ToolOutput, str]"
./slop eval run -e pydantic-ai-native -n 40 --no-judge -x lab21-pai-native --note "NativeOutput"
./slop eval run -e pydantic-ai-prompted -n 40 --no-judge -x lab21-pai-prompted --note "PromptedOutput"
./slop eval list
./slop eval diff <lab21-chain-schema run> <lab21-chain-fc run>
./slop eval diff <lab21-pai-tool run> <lab21-pai-prompted run>
./slop eval history -p lab21-
```

Success is a table, one row per mode and framework, of first-try validity, `schema_valid`,
`mean_retries` and `mean_llm_calls` with intervals (`summary.intervals` in each
`report.json`, or the diff's rows), plus the paired diffs that support each "better" or
"worse" in it, and one sentence per mode explaining its result from the request it sent.
Both runs of every diff must use the same cases and the same chat model; the experiment
records' "Settings that differ" line should be empty apart from the engine. A mode that
fails on most cases makes the "Checks that flipped" table long; that table, not the mean,
is where to look for which questions a mode cannot handle.

## Stretch goal

Repeat the three PydanticAI modes on a cloud model (`--model google:gemini-2.5-flash` with
`GOOGLE_API_KEY` set, see lab 17) where the server enforces schemas with tools present, and
show whether the ranking of the modes changes. Then add a `TextOutput` function variant that
parses a plain-text format of your own design (an answer line, then one citation per line)
and see whether a simpler format beats JSON on a 4B model.

## Checkpoint questions

1. For each mode, where does the schema go in the request (a response-format parameter, a
   tool definition, the instructions, nowhere), and how would a trace show that a mode is
   not what its name says?
2. Why is first-try validity the headline number rather than `schema_valid`, and how do you
   read it off the rows of a `report.json`?
3. Why is `json_mode` not a fair comparison without `ANSWER_FORMAT_HINT`, and when you add
   the hint, is that part of the mode or a confound? What would settle it?

---

Solution notes: [solutions/21-structured-output-modes.md](solutions/21-structured-output-modes.md). Open them only after attempting the lab.
