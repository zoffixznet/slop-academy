# Lab 21 solution notes: structured-output modes compared

Open this only after attempting [the lab](../21-structured-output-modes.md).

## Approach

Change one thing per run: how the `Answer` schema is requested. Each mode is a subclass of an
existing engine that overrides a single hook, so the prompt, retrieval, `top_k`, the retry
budget (`output_retries=2`) and the guards are inherited untouched, and `./slop eval diff`
between a mode and its framework's default compares exactly that one choice.

| framework | default (what the engine ships with) | variants |
|---|---|---|
| LangChain `with_structured_output` (`chain`) | `json_schema` | `chain-fc` (`function_calling`), `chain-json` (`json_mode`) |
| PydanticAI (`pydantic-ai`) | `[ToolOutput(Answer), str]` | `pydantic-ai-native` (`NativeOutput`), `pydantic-ai-prompted` (`PromptedOutput`) |
| LangChain `create_agent` (`lc-agent`) | `ToolStrategy(Answer)` | `lc-agent-provider` (`ProviderStrategy(Answer)`) |
| ADK (`adk`) | no `output_schema`, shape in the prompt | `adk-schema` (`output_schema=Answer`) |

Two decisions shape the numbers.

`json_mode` sends `format: "json"` and no schema, so nothing tells the model the field names.
I count stating the shape as part of that mode, not a confound: `chain-json` appends
`ANSWER_FORMAT_HINT` to the system prompt, and the other two chain modes do not, because their
schema already travels in the request. Without the hint, `json_mode` cannot produce an
`Answer` at all, and "json_mode fails" would be a statement about the prompt.

The headline number is first-try schema validity, and the engines did not record it. The
`retries` counter mixes two kinds of retry (the reply did not fit the schema; it fit, but a
citation was bad), and PydanticAI and `create_agent` retry a schema failure inside their own
run, where the engine never sees it. So the solution adds a `schema_error` step to the
trace whenever a reply fails the schema, in all four engines, and makes the two agent
frameworks' in-run schema retries count in `retries` like the chain's always did. From the
rows of `report.json`:

- direct first try: the case did not error, has no `schema_error` and no `structure_answer`
  (the prose-then-structure fallback); that is, the mode itself produced the `Answer`.
- clean first try: the lab's definition, `retries == 0` and not an error. This one also counts
  citation retries, so it measures the whole first attempt, not only the schema.

## The code

`src/slop_academy/engines/output_modes.py` holds the variants; each is a few lines:

```python
class ChainFunctionCallingEngine(ChainEngine):
    name = "chain-fc"
    structured_method = "function_calling"

class ChainJsonModeEngine(ChainEngine):
    name = "chain-json"
    structured_method = "json_mode"
    format_hint = "\n" + ANSWER_FORMAT_HINT   # json_mode carries no schema

class PydanticAINativeEngine(PydanticAIEngine):
    name = "pydantic-ai-native"
    def output_type(self):
        return NativeOutput(Answer)

class PydanticAIPromptedEngine(PydanticAIEngine):
    name = "pydantic-ai-prompted"
    def output_type(self):
        return PromptedOutput(Answer)

class LCAgentProviderEngine(LCAgentEngine):
    name = "lc-agent-provider"
    def response_format(self):
        return ProviderStrategy(Answer)

class ADKOutputSchemaEngine(ADKEngine):
    name = "adk-schema"
    output_schema = Answer
```

Two small hooks make that possible. `ChainEngine` gains `format_hint: str = ""`, appended to
the system prompt. `ADKEngine` gains `output_schema: type | None = None`, and `build_agent()`
passes `output_schema=engine.output_schema` to the `Agent`. Each variant has a `REGISTRY`
entry in `engines/base.py` so `./slop eval run -e` accepts it; `./slop compare` without `-e` now
runs `MAIN_ENGINES` (the five engines) rather than every registry entry, so the variants do
not multiply the default comparison.

`NativeOutput` and `PromptedOutput` cannot be combined with `str` in PydanticAI, so those two
variants have no prose path: a reply that does not parse is retried inside the agent run.

The schema-error markers. In the chain loop, where `parsed is None`:

```python
if parsed is None:
    run.step("schema_error")
    err = out.get("parsing_error")
```

In PydanticAI, a reply that fails the output schema comes back to the model as a
`RetryPromptPart` whose content is the list of validation errors, while a `ModelRetry` from
the output validator or the tool carries a string. `capture_run_messages()` gives the run's
messages even when it raises:

```python
def _note_schema_errors(run, messages):
    for message in messages:
        if not isinstance(message, ModelRequest):
            continue
        for part in message.parts:
            if (isinstance(part, RetryPromptPart)
                    and not isinstance(part.content, str)
                    and part.tool_name != "search_docs"):
                run.step("schema_error")
                run.usage.retries += 1

# in answer(), around the main agent run (and the same around the structurer):
with capture_run_messages() as messages:
    try:
        result = self.agent.run_sync(run.clean_question, deps=deps, usage=usage,
                                     usage_limits=limits)
    finally:
        _note_schema_errors(run, messages)
```

In `create_agent`, `ToolStrategy` answers an `Answer` call whose arguments fail validation
with a `ToolMessage` that starts `"Error: "` and lets the model try again within the same
`invoke()`. The engine counts those among the messages the invoke added:

```python
result = agent.invoke({"messages": messages})
...
self._note_schema_errors(run, result["messages"][len(messages):])

@staticmethod
def _note_schema_errors(run, new_messages):
    for msg in new_messages:
        if (isinstance(msg, ToolMessage) and msg.name == Answer.__name__
                and str(msg.content).startswith("Error:")):
            run.step("schema_error")
            run.usage.retries += 1
```

ADK's `validate` node gets the same `run.step("schema_error")` in its parse-failure branch,
and one real fix (see Gotchas): with `output_schema` set, ADK hands the next node a parsed
`dict`, not text.

```python
def validate(ctx: Context, node_input: str | dict) -> Event:
    ...
    answer = (Answer.model_validate(node_input) if isinstance(node_input, dict)
              else Answer.model_validate_json(_strip_code_fence(node_input)))
```

Tests in `tests/test_output_modes.py` check, with fake models, that each variant sends its
mode (the chain's `with_structured_output` method, PydanticAI's `output_mode` and output
tools), that a schema failure is marked and a citation retry is not, for the chain,
PydanticAI and `create_agent`, and both ADK behaviours (prose fails the run before `validate`,
a valid reply reaches it as a dict).

## Measurement

Ten runs with `--no-judge`, the first 40 golden cases each, the default local chat model
(a 4B instruct model), temperature 0.1, `output_retries=2`, one experiment per mode:

```sh
./slop eval run -e chain -n 40 --no-judge -x lab21-chain-schema --note "json_schema (default)"
./slop eval run -e chain-fc -n 40 --no-judge -x lab21-chain-fc --note "function_calling"
./slop eval run -e chain-json -n 40 --no-judge -x lab21-chain-json --note "json_mode plus the shape in the prompt"
./slop eval run -e pydantic-ai -n 40 --no-judge -x lab21-pai-tool --note "[ToolOutput, str]"
./slop eval run -e pydantic-ai-native -n 4 --no-judge -x lab21-pai-native --note "NativeOutput"
./slop eval run -e pydantic-ai-prompted -n 40 --no-judge -x lab21-pai-prompted --note "PromptedOutput"
./slop eval run -e lc-agent -n 40 --no-judge -x lab21-lca-tool --note "ToolStrategy"
./slop eval run -e lc-agent-provider -n 40 --no-judge -x lab21-lca-provider --note "ProviderStrategy"
./slop eval run -e adk -n 40 --no-judge -x lab21-adk-prompt --note "no output_schema, shape in the prompt"
./slop eval run -e adk-schema -n 40 --no-judge -x lab21-adk-schema --note "output_schema=Answer"
```

Every pair's experiment records show no settings difference apart from the engine. The
native run is 4 cases, not 40, for a reason that is itself the result (below). Means with 95%
bootstrap intervals; "direct" and "clean" first try are defined in Approach; "prose path" is
the share of cases where the mode never produced the `Answer` itself and the engine's
prose-then-structure fallback did.

| framework, mode | direct first try | clean first try | schema errors per case | prose path | `schema_valid` | `mean_retries` | `mean_llm_calls` |
|---|---|---|---|---|---|---|---|
| chain, `json_schema` | 1.00 [1.00, 1.00] | 0.60 [0.45, 0.75] | 0.00 | - | 1.00 | 0.78 [0.50, 1.08] | 1.78 [1.50, 2.08] |
| chain, `function_calling` | 0.00 [0.00, 0.00] | 0.00 | 2.95 [2.85, 3.00] | - | 0.03 [0.00, 0.08] | 1.98 [1.93, 2.00] | 2.98 [2.93, 3.00] |
| chain, `json_mode` + shape | 0.90 [0.80, 0.97] | 0.55 [0.40, 0.70] | 0.12 [0.03, 0.28] | - | 1.00 | 0.75 [0.48, 1.03] | 1.75 [1.48, 2.03] |
| PydanticAI, `[ToolOutput, str]` | 0.00 [0.00, 0.00] | 0.33 [0.20, 0.47] | 0.00 | 1.00 | 1.00 | 1.50 [1.13, 1.90] | 4.25 [3.93, 4.58] |
| PydanticAI, `NativeOutput` (4 cases) | 0.00 | 0.00 | - | - | 0.00 (4 of 4 crashed) | - | - |
| PydanticAI, `PromptedOutput` | 0.85 [0.72, 0.95] | 0.38 [0.23, 0.53] | 0.20 [0.05, 0.38] | 0.05 [0.00, 0.12] | 1.00 | 0.90 [0.68, 1.15] | 3.45 [3.10, 3.83] |
| create_agent, `ToolStrategy` | 0.00 [0.00, 0.00] | 0.53 [0.38, 0.68] | 0.00 | 1.00 | 1.00 | 0.85 [0.58, 1.15] | 5.30 [4.45, 6.15] |
| create_agent, `ProviderStrategy` | 0.28 [0.15, 0.42] | 0.28 | 0.00 | - | 0.28 [0.15, 0.43] (29 of 40 crashed) | 0.00 (11 cases) | 1.00 (11 cases) |
| ADK, prompt only | 0.95 [0.88, 1.00] | 0.60 [0.45, 0.75] | 0.05 [0.00, 0.12] | - | 1.00 | 0.55 [0.33, 0.80] | 1.55 [1.33, 1.80] |
| ADK, `output_schema` | 1.00 [1.00, 1.00] | 0.68 [0.53, 0.82] | 0.00 | - | 1.00 | 0.45 [0.25, 0.68] | 1.45 [1.25, 1.68] |

Paired against each framework's default (`./slop eval diff A B`, B minus A, plus the same
paired bootstrap over the per-case first-try flags):

| pair (A -> B) | first try, direct | `schema_valid` | `mean_retries` | `mean_llm_calls` | other rows with a direction |
|---|---|---|---|---|---|
| `json_schema` -> `function_calling` | -1.00 [-1.00, -1.00] | -0.97 [-1.00, -0.93] | +1.20 [+0.93, +1.50] | +1.20 [+0.93, +1.50] | `refusal_correct` -0.93 [-1.00, -0.85] |
| `json_schema` -> `json_mode` + shape | -0.10 [-0.20, -0.03] | 0.00 | -0.03 [-0.33, +0.30] | -0.03 [-0.33, +0.30] | latency -1.30 s [-2.07, -0.57] |
| `ToolOutput, str` -> `PromptedOutput` | +0.85 [+0.72, +0.95] | 0.00 | -0.60 [-0.97, -0.23] | -0.80 [-1.15, -0.42] | `citations_valid` +0.31 [+0.14, +0.52], `refusal_correct` -0.17 [-0.30, -0.07], latency -7.2 s |
| `ToolOutput, str` -> `NativeOutput` (4 shared) | 0.00 | -1.00 [-1.00, -1.00] | - | - | every case crashed |
| `ToolStrategy` -> `ProviderStrategy` | +0.28 [+0.12, +0.42] | -0.72 [-0.88, -0.57] | - | - | on the 11 cases that did not crash: `hit@5` -0.88, `refusal_correct` -0.73 |
| prompt only -> `output_schema` (ADK) | +0.05 [0.00, +0.12] | 0.00 | -0.10 [-0.25, +0.03] | -0.10 [-0.25, +0.03] | latency +0.51 s [+0.03, +1.09] |

Then the judge, for the modes that survived, to check that parsing better does not mean
answering worse (40 cases each, judged by the same local model):

| pair (A -> B) | coverage | faithfulness | `citations_valid` | `refusal_correct` | `mean_llm_calls` |
|---|---|---|---|---|---|
| chain `json_schema` -> `json_mode` + shape | -0.01 [-0.08, +0.05] | +0.02 [0.00, +0.05] | 0.00 [-0.21, +0.21] | +0.03 [0.00, +0.07] | +0.15 [-0.15, +0.47] |
| PydanticAI `ToolOutput, str` -> `PromptedOutput` | +0.05 [-0.05, +0.17] | +0.01 [-0.04, +0.07] | +0.11 [-0.11, +0.32] | -0.12 [-0.25, 0.00] | -0.45 [-0.82, -0.05] |

No detectable difference in answer quality anywhere. One more number worth knowing before
reading the `citations_valid` rows: the two `json_schema` chain runs (no judge, then judged)
have identical settings and scored 0.56 and 0.74, so a citation difference of that size
between two single runs is within run-to-run variation at this sample size.

What each mode sent, and why it scored what it did. A small probe sent the same question
straight to Ollama with each combination and `max_tokens=300`:

| request | finish | reply |
|---|---|---|
| response format = `Answer` schema, `search_docs` tool present | `length`, 300 tokens | empty content, no tool call |
| response format = `Answer` schema, no tool | `stop`, 58 tokens | valid `Answer` JSON |
| response format = `json_object`, tool present | `stop`, 58 tokens | plain prose |
| tool only | `stop`, 59 tokens | plain prose |

The native `/api/chat` endpoint (what `ChatOllama` uses) behaves the same as the OpenAI-
compatible one (what PydanticAI uses) for the first two rows.

- `json_schema` on the chain: no tools in the request, so the schema is enforced as a grammar;
  zero schema errors in 40, and every retry it needed was a citation retry.
- `function_calling` on the chain: the schema is an `Answer` tool and nothing forces the call
  (Ollama ignores `tool_choice`). The model answers in prose 39 times out of 40, three times
  in a row. The retry feedback did not help because it said nothing: with no tool call,
  `with_structured_output(..., include_raw=True)` returns `parsing_error=None`, so the
  message fed back was "did not match the Answer schema (None)".
- `json_mode` plus the shape: `format: "json"` guarantees JSON, the prompt supplies the field
  names, and 1 reply in 10 still has wrong or missing fields. It was faster by 1.3 to 1.4 s
  per question in both pairs, and the judge finds no difference in quality.
- `[ToolOutput(Answer), str]`: the model never called the `final_result` tool in 40 cases. It
  always answered in prose, which the engine's `NativeOutput` structurer (no tools in that
  request, so the schema is enforced) turned into an `Answer`. Reliable only because of the
  fallback, at 4.25 calls a question.
- `NativeOutput` with the search tool: the request carries a schema and a tool, the first
  probe row. The reply never ends; without a token cap the request runs until the 120 s client
  timeout, and the OpenAI client retries it twice more, so each case cost six minutes and
  ended as a crash. That is why the run is 4 cases.
- `PromptedOutput`: on Ollama, PydanticAI sends the schema in the instructions and
  `response_format: {"type": "json_object"}`, and the third probe row shows the JSON
  constraint is dropped while tools are present: it is a prompt and nothing else. It is still
  the best agentic mode here: 85% direct, 0.8 calls a question fewer than the default, a
  schema error on 1 case in 5 that PydanticAI's own retry fixes inside the run. Its cost is
  over-refusal (`refusal_correct` 0.82 in both runs, see Gotchas).
- `ToolStrategy`: the same story as `ToolOutput`. The model never called the `Answer` tool;
  the engine's prose fallback structured every answer, at 5.3 calls a question.
- `ProviderStrategy`: `ChatOllama` turns its `response_format` into `format=<schema>` next to
  the tool, the first probe row again, but `ChatOllama` caps replies at 2048 tokens, so it
  fails fast instead of hanging: 29 cases came back unparseable and `create_agent` raised
  `StructuredOutputValidationError`, which the engine does not catch. The other 11 produced
  JSON at once, in under a second, without ever searching, and all 11 were refusals.
- ADK `output_schema`: the schema goes out next to `search_docs`, as with the two failures
  above, and works perfectly. The difference is the prompt: the ADK workflow retrieves first
  and puts the excerpts in the question, and the model never called `search_docs` in either
  ADK run (0 tool calls in 80 cases). A model that does not want to call a tool is not
  disturbed by the grammar; one that does (PydanticAI's and create_agent's prompts say
  "always call search_docs first") is broken by it.

## Gotchas

- Retries hide the failures. The chain's `json_schema` run averages 0.78 retries, which
  looks like a schema problem and is entirely citations. Without a marker for which retry was
  which, first-try schema validity cannot be read off a report at all, and the agent
  frameworks' in-run schema retries do not show up in `retries` unless the engine digs them
  out of the message history.
- A schema plus tools on Ollama does not degrade gracefully, it hangs. PydanticAI's
  `OllamaModel` sets no output-token cap, so the request runs into the client timeout and the
  OpenAI client's two automatic retries triple the wait. The first attempt at the native run
  held the model for 25 minutes and was killed by an outer `timeout` before it wrote a
  report; budget six minutes per case or set `max_tokens` before trying.
- `PromptedOutput` is not "prompt plus JSON mode" on Ollama while tools are present; the
  `json_object` format is silently ignored. PydanticAI strips a Markdown code fence for you
  (`strip_markdown_fences`, which also skips prose before the fence), but a reply that starts
  with `{` and has anything after the closing brace fails as "trailing characters" and costs a
  retry. In one case the model, fed that validation error, answered with an explanation of
  the JSON error instead of the question.
- Over-refusal under prompted output: most of its extra refusals came after a citation retry,
  with answers like "the provided documents do not contain an exact quote ... ". The citation
  feedback plus a schema with a `refused` field gives a small model an easy way out.
- `function_calling` with no tool call gives `parsing_error=None`. Feeding that back as the
  retry message tells the model nothing; a useful message would say "call the Answer tool".
- ADK with `output_schema` changes the type flowing through the workflow: ADK validates the
  reply itself and hands the next node a `dict`. The `validate` node was annotated
  `node_input: str`, and the workflow enforces annotations, so the first `adk-schema` run
  crashed on all 40 cases after the model had produced a valid answer each time
  (`1 validation error for str`). It also means a prose reply raises inside ADK before
  `validate` can ask for a retry; the unit test shows both.
- `ProviderStrategy` raises on an unparseable reply instead of retrying (`ToolStrategy` has
  `handle_errors`, `ProviderStrategy` has no equivalent), and the `lc-agent` engine only
  catches what `translate_errors` knows about, so those cases are crashes, not
  `schema_failure` rows.
- Do not keep the notes or anything else uncommitted while runs execute: each experiment
  record stores the commit and a dirty flag, and a dirty tree makes the record ambiguous.

## What to try next

- Cap output tokens for the PydanticAI Ollama model (`max_tokens` in the model settings),
  rerun `pydantic-ai-native` on all 40 cases and see whether it fails fast like
  `ProviderStrategy` instead of hanging; then catch `StructuredOutputValidationError` in
  `lc-agent` so `ProviderStrategy` failures become retries. (2026-12-18: the PydanticAI path on
  Ollama now sends `max_tokens=2048`, like the LangChain path's `num_predict`, so the cap is in
  place; the measured runs above predate it, and the rerun is what is left.)
- Test the explanation for the ADK result: give `pydantic-ai-native` the retrieve-first prompt
  (excerpts in the question, search only for follow-ups) and see whether a schema plus a tool
  then works, as it does in ADK.
- Make `function_calling` fair: a system line that says "call the Answer tool", and a retry
  message for `parsing_error=None` that says the same. That is the hint the lab mentions for
  `json_mode`, applied to the tool mode.
- The stretch goal: the three PydanticAI modes on a cloud model (`GOOGLE_API_KEY`, see
  lab 17), where the server enforces a schema with tools present. That needs a key and is not
  measured here.
- Run each surviving mode on `golden-hard`, where answers are longer and the shape is more
  likely to break, and repeat the default and best variant two or three times each to put a
  number on run-to-run noise before trusting any `citations_valid` difference.
