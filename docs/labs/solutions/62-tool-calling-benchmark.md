# Lab 62 solution notes: a tool-calling benchmark across the five frameworks

Open this only after attempting [the lab](../62-tool-calling-benchmark.md).

## Approach

Three parts, as the lab asks, plus one piece it hints at: a recording proxy, so every response
is scored at two layers.

The dataset, `evals/datasets/toolcall.yaml`, has 60 cases, 10 per category, over 13 small
tools (weather, currency, flights, email, reminders, stocks, translation, restaurant booking,
parcels, tips, calendar events, orders, tickets). The nested cases use three tools with
arrays of objects and objects inside objects (`create_event.attendees`,
`place_order.items` and `.shipping.address`, `create_ticket.assignee`). The missing-argument
cases each leave out a required value, and four of the ten irrelevant cases offer a tempting
tool ("explain a stock split" with `get_stock_price`). The equality rules are in the
card at the top of the file and were fixed before the first run. Strings are case-folded,
with whitespace collapsed and one trailing full stop dropped. Numbers compare by value and
never equal a string. Lists compare in order, and objects key by key with no extra keys. An
unasked argument passes only as a listed alternative or at the schema's `default`.

The scorer, `src/slop_academy/evals/toolcalls.py`, returns seven named assertions per
response. `correct` is the headline: no path error, schema-valid, exact arguments, no extra
calls and no hallucinated tool, or no call at all on the two no-call categories. `asked` is
reported on missing-argument cases and is not part of `correct`: a reply that declines without
a question mark is not dangerous, while a call with an invented value is. Parallel calls are
paired with a maximum bipartite matching, so order does not matter and a duplicate is an extra
call rather than a second match.

The six paths, in `src/slop_academy/evals/toolbench.py`, all send the same system prompt,
temperature 0, seed 1 and no `num_ctx`, with thinking off. Each takes one model turn and runs
nothing:

| path | native | JSON mode | where the calls are read |
|---|---|---|---|
| raw | `POST /api/chat` with `tools` | `format` = the reply schema | `message.tool_calls` |
| langchain | `ChatOllama.bind_tools()` | `ChatOllama(format=...)` | `AIMessage.tool_calls` and `invalid_tool_calls` |
| langgraph | the same model in a `StateGraph` node, then a `ToolNode` of stubs | the same, the JSON calls turned into an `AIMessage` | the model node; the `ToolNode` verdicts go in the record |
| pydantic-ai | `Agent` with an `ExternalToolset` and `output_type=[str, DeferredToolRequests]` | `NativeOutput(StructuredDict(...))` | `DeferredToolRequests.calls` |
| litellm | `litellm.completion(model="ollama_chat/...", tools=...)` | `response_format` with a JSON Schema | `choices[0].message.tool_calls` |
| adk | `LiteLlm.generate_content_async(LlmRequest)` with `FunctionDeclaration`s | `config.response_schema` | `function_call` parts |

Two choices there deserve a line each. The ADK path calls the model layer, not a `Runner`:
that layer holds the request conversion and the repairs the field guide credits ADK with,
and skipping the agent layer keeps the prompt identical (an `LlmAgent` prepends its own
identity instruction) and means nothing can dispatch a tool. The LangGraph row is meant to show
what the graph adds on top of the LangChain model, so the stubs carry the cases' JSON Schemas
and the graph ends after the `ToolNode`; its verdict on each call (ran, or rejected with an
error message) is stored beside the score.

The JSON-mode reply schema is `{"calls": [{"name": <enum of the offered tools>, "arguments":
{}}], "message": ""}`, with `calls` first. The `message` field is how a JSON-mode reply asks for
a missing value; without it, the missing-argument category would measure the schema.

The wire. `WireRecorder` is a small HTTP proxy in front of Ollama, and every path's base URL
points at it. For each response the harness scores the calls the framework handed over and,
separately, the calls in the first chat response that came over the wire, parsed with the same
strict JSON. Then "framework minus its own wire" is what the framework did to the model's
output (parsing, repairing, retrying), and "a path's wire minus the control's wire" is what it
did to the request. This answers checkpoint question 2 without reading a single trace: the two
places a framework can win without the model doing anything better are separate columns.

## The code

The whole change is about 2,800 lines with the tests and the 60-case set, so it lives on the
`solutions/lab-62` branch: `evals/datasets/toolcall.yaml`,
`src/slop_academy/evals/toolcalls.py` (scorer and aggregation),
`src/slop_academy/evals/toolbench.py` (paths and the wire recorder), `scripts/tool_bench.py`
(harness), `tests/test_toolcalls.py` and `tests/test_toolbench.py`, the fix
`src/slop_academy/llm.py:keep_ollama_tool_schemas`, and `jsonschema==4.26.0` as a direct
dependency. The branch also drops the test in `tests/test_lab_hooks_62.py` that checks these
files do not exist. The snippets below carry the design.

Equality and the argument check, the part every number depends on:

```python
def _norm(text):
    text = " ".join(text.split()).casefold()
    return text[:-1] if text.endswith(".") else text

def values_equal(expected, actual):
    if isinstance(expected, bool) or isinstance(actual, bool):
        return isinstance(expected, bool) and isinstance(actual, bool) and expected == actual
    if isinstance(expected, (int, float)) or isinstance(actual, (int, float)):
        return (isinstance(expected, (int, float)) and isinstance(actual, (int, float))
                and float(expected) == float(actual))
    if isinstance(expected, str) or isinstance(actual, str):
        return isinstance(expected, str) and isinstance(actual, str) and _norm(expected) == _norm(actual)
    if isinstance(expected, Mapping) or isinstance(actual, Mapping):
        return (isinstance(expected, Mapping) and isinstance(actual, Mapping)
                and set(expected) == set(actual)
                and all(values_equal(expected[k], actual[k]) for k in expected))
    if isinstance(expected, list) or isinstance(actual, list):
        return (isinstance(expected, list) and isinstance(actual, list)
                and len(expected) == len(actual)
                and all(values_equal(e, a) for e, a in zip(expected, actual)))
    return expected == actual

_MISSING = object()

def argument_problems(expected, actual, spec):
    problems = []
    for name in sorted(set(expected.arguments) | set(expected.alternatives) | set(actual)):
        value = actual.get(name, _MISSING)
        accepted = list(expected.alternatives.get(name, []))
        if name in expected.arguments:
            accepted.insert(0, expected.arguments[name])
        if value is _MISSING:
            if name in expected.arguments and None not in accepted:
                problems.append(f"{name} missing")
            continue
        if any(a is not None and values_equal(a, value) for a in accepted):
            continue
        default = spec.properties.get(name, {}).get("default", _MISSING)
        if not accepted and default is not _MISSING and values_equal(default, value):
            continue
        problems.append(f"{name}={value!r}, expected {accepted[0]!r}" if accepted
                        else f"{name}={value!r} not expected")
    return problems
```

Schema validity is `jsonschema.Draft202012Validator(spec.parameters).iter_errors(arguments)`.
`match_calls(expected, emitted, specs, by_name_only=False)` builds the edges (same name, and
`argument_problems()` empty unless `by_name_only`) and runs Kuhn's augmenting-path matching.
`score_response()` then reads:

```python
stray = [c.name for c in calls if c.name not in offered]
out["no_hallucinated_tool"] = Check(not stray, ...)
if calls or error:  # every call parses to an object and fits its tool's schema
    out["schema_valid"] = Check(not problems, ...)
if case.category in NO_CALL_CATEGORIES:
    out["no_unnecessary_call"] = Check(not calls, ...)
    if case.category == "missing_argument":
        out["asked"] = Check(not calls and "?" in reply, ...)
    out["correct"] = Check(not calls and not error, ...)
    return out
out["no_unnecessary_call"] = Check(len(calls) <= len(case.expected_calls), ...)
by_name = match_calls(expected, calls, specs, by_name_only=True)
out["right_function"] = Check(all(j is not None for j in by_name)
                              and all(c.name in wanted for c in calls), ...)
exact = match_calls(expected, calls, specs)
out["exact_arguments"] = Check(all(j is not None for j in exact), ...)
out["correct"] = Check(not error and all(out[k].ok for k in (
    "schema_valid", "exact_arguments", "no_unnecessary_call", "no_hallucinated_tool") if k in out), ...)
```

Aggregation: `per_case()` averages an assertion over repeats per case id, `rate()` bootstraps
that over cases (`bootstrap_mean()`), `disagreement()` counts the cases whose result changed
across repeats, and `paired_against(records, "raw", layer=...)` runs `paired_bootstrap()`
between each path and the control in the same style.

The paths share one base class; a framework exception becomes the response's `error` instead of
crashing the run. The PydanticAI native path shows the "stop at the call" move:

```python
defs = [ToolDefinition(name=t.name, description=t.description,
                       parameters_json_schema=t.parameters) for t in tools]
agent = Agent(model, system_prompt=SYSTEM_PROMPT, toolsets=[ExternalToolset(defs)],
              output_type=[str, DeferredToolRequests],
              model_settings={"seed": seed, "temperature": 0.0})
result = agent.run_sync(question)
if isinstance(result.output, DeferredToolRequests):
    for call in result.output.calls:
        report_tool_call(call.tool_name, call.args, source="pydantic-ai")
```

ADK, at the model layer:

```python
model = adk_model(settings.chat, settings)  # the shared LiteLlm factory
config = types.GenerateContentConfig(
    system_instruction=SYSTEM_PROMPT, temperature=0.0, seed=seed,
    tools=[types.Tool(function_declarations=[
        types.FunctionDeclaration(name=t.name, description=t.description,
                                  parameters_json_schema=t.parameters) for t in tools])])
request = LlmRequest(model=model.model, config=config,
                     contents=[types.Content(role="user", parts=[types.Part(text=question)])])
async for resp in model.generate_content_async(request, stream=False):
    last = resp
for part in last.content.parts:
    if part.function_call is not None:
        report_tool_call(part.function_call.name, part.function_call.args, source="adk")
```

LangGraph: a `TypedDict("State", {"messages": Annotated[list, add_messages]})` (the functional
form; see Gotchas), a `model` node that calls the LangChain path and reports its calls, and

```python
stubs = [StructuredTool(name=t.name, description=t.description, args_schema=t.parameters,
                        func=lambda **kw: "recorded") for t in tools]
graph.add_node("tools", ToolNode(stubs, handle_tool_errors=True))
graph.add_conditional_edges("model", tools_condition)
graph.add_edge("tools", END)
```

The wire recorder is a `ThreadingHTTPServer` on `127.0.0.1:0` whose handler forwards each
request to Ollama with httpx, reads the whole response, keeps `(path, request JSON, body)` for
`/api/chat` and `/v1/chat/completions`, and writes the body back. `parse_exchange()` reads
both shapes (NDJSON lines from a streamed `/api/chat`, one JSON object from `/v1`) into
`(name, arguments)` pairs, and `wire_calls()` reports them with `source="wire"` inside their own
`capture_tool_calls()` block.

The harness loops repeat, case, path, style, sets the case id with `tracing.set_case_id()`,
and writes one JSON line per response under `<data dir>/tool_bench/`: both layers' calls,
reply, scores and reasons, latency, model requests, the `ToolNode` verdicts, prompt tokens and
the request options the wire saw. `--report FILE...` prints the tables for earlier runs,
`--rescore` scores stored calls again after a scorer change, and `--first-repeat` splits a run
into separate invocations (useful when the GPU is shared).

Tests: `tests/test_toolcalls.py` (35) covers each assertion and category on hand-written
`EmittedToolCall`s, the equality rules, the matching, the aggregation, and a check that every
expected call in the committed set scores `correct` when reported as is.
`tests/test_toolbench.py` (35) runs every path and style against a fake Ollama, an
`httpx.MockTransport` that answers both APIs. LiteLLM takes it through
`client=HTTPHandler(client=httpx.Client(transport=...))`, and ADK's `LiteLlm` through an
`AsyncHTTPHandler` put in its `_additional_args`. The tests cover the same prompt, temperature
and seed on every path, ADK's two repairs (a Python-literal argument string, a JSON object
written as text) against the raw path, PydanticAI's retry on an unknown tool, the `ToolNode`
verdicts, the wire parser and the harness tables.

### The fix

The benchmark's one real framework effect (Measurement) comes from the `ollama` Python client
(0.6.2) that `ChatOllama` sends its requests through. It validates every tool into its own
`Tool` model before the request goes out (`_copy_tools()` in the package's `_client.py`), and
that model's `Property` (`Tool.Function.Parameters.Property` in `_types.py`) declares only
`type`, `items`, `description` and `enum`. Everything else on a top-level argument is
dropped without a warning: a nested object's `properties` and `required`, `default`,
`minimum`. So `place_order.shipping` reached the model as `{"type": "object"}`. The fix,
called from `langchain_chat_model()` for Ollama:

```python
def keep_ollama_tool_schemas() -> None:
    from ollama import _types
    from pydantic import BaseModel

    prop = _types.Tool.Function.Parameters.Property
    if prop.model_config.get("extra") == "allow":
        return
    prop.model_config["extra"] = "allow"
    # Every model that embeds a Tool (ChatRequest among them) compiled the old Property into
    # its own validator and serialiser, so rebuild the nested ones first, then the rest.
    tool = _types.Tool
    nested = [prop, tool.Function.Parameters, tool.Function, tool]
    rest = [m for m in vars(_types).values()
            if isinstance(m, type) and issubclass(m, BaseModel)
            and m.__module__ == _types.__name__ and m not in nested]
    for model in [*nested, *rest]:
        model.model_rebuild(force=True)
```

`test_every_native_path_sends_a_nested_schema_whole` sends a nested schema with a `default`
and a `minimum` through all six paths and compares what reached the fake server.

## Measurement

All runs use the default 4B instruct chat model on its derived tag (thinking off, temperature 0,
seed 1), one call at a time. Nothing else is loaded for the benchmark; the golden runs also
load the default embedding model for retrieval.

### The benchmark, before the fix

`scripts/tool_bench.py --repeats 1 --first-repeat N --seed 1 -x lab62-bench-rN` for N = 0 and
1, then `--report` over both files: 60 cases, six paths, two styles, two repeats, 1,440
responses. A third repeat sat in the GPU queue behind other jobs for two hours and was dropped;
given what the first two show (below), it would have added nothing but time. An earlier full
pass, thrown away for the dataset bug in Gotchas, matched these on every case the bug did not
touch. Rates are over cases (each case's mean over the repeats) with 95% bootstrap intervals:

| path | style | correct | schema_valid | right_function | exact_arguments | no_unnecessary_call | asked | latency s |
|---|---|---|---|---|---|---|---|---|
| raw | native | 0.87 [0.77, 0.95] | 1.00 | 0.97 [0.93, 1.00] | 0.88 [0.75, 0.97] | 0.95 [0.88, 1.00] | 0.70 [0.40, 1.00] | 0.64 |
| langchain | native | 0.78 [0.68, 0.88] | 0.86 [0.74, 0.95] | 0.97 [0.93, 1.00] | 0.75 [0.62, 0.88] | 0.95 [0.88, 1.00] | 0.70 [0.40, 1.00] | 0.57 |
| langgraph | native | 0.78 [0.68, 0.88] | 0.86 [0.74, 0.95] | 0.97 [0.93, 1.00] | 0.75 [0.62, 0.88] | 0.95 [0.88, 1.00] | 0.70 [0.40, 1.00] | 0.56 |
| pydantic-ai | native | 0.88 [0.80, 0.97] | 1.00 | 0.97 [0.93, 1.00] | 0.90 [0.80, 0.97] | 0.95 [0.88, 1.00] | 0.70 [0.40, 1.00] | 0.58 |
| litellm | native | 0.87 [0.77, 0.95] | 1.00 | 0.97 [0.93, 1.00] | 0.88 [0.75, 0.97] | 0.95 [0.88, 1.00] | 0.70 [0.40, 1.00] | 0.59 |
| adk | native | 0.87 [0.77, 0.95] | 1.00 | 0.97 [0.93, 1.00] | 0.88 [0.75, 0.97] | 0.95 [0.88, 1.00] | 0.70 [0.40, 1.00] | 0.58 |
| every path | json | 0.88 [0.80, 0.95] | 0.98 [0.93, 1.00] | 1.00 | 0.90 [0.80, 0.97] | 0.95 [0.88, 1.00] | 0.60 [0.30, 0.90] | 0.63 |

`no_hallucinated_tool` is 1.00 everywhere: the model never named a tool it was not offered,
natively or in JSON mode, so the enum in the JSON schema bought nothing on this set. The six
JSON-mode rows score the same on every case. The disagreement rate across the repeats is
0.00 on every row, and the stored calls and replies are byte for byte the same: no response
changed between repeats. Across sessions it is not
quite zero: the after-fix run below, on unchanged code for that path, changed one of 720
responses (PydanticAI native, `tc-nested-08`, a postcode `99999` written as `99900`). That one
case is the whole PydanticAI +0.02 in the next table.

Paired against the raw control on `correct`, by case, same style:

| path | style | framework layer | wire layer | framework minus its own wire |
|---|---|---|---|---|
| langchain | native | -0.08 [-0.17, -0.02] | -0.08 [-0.17, -0.02] | +0.00 |
| langgraph | native | -0.08 [-0.17, -0.02] | -0.08 [-0.17, -0.02] | +0.00 |
| pydantic-ai | native | +0.02 [+0.00, +0.05], no detectable difference | the same | +0.00 |
| litellm, adk | native | +0.00 | +0.00 | +0.00 |
| every path | json | +0.00 | +0.00 | +0.00 |

One difference is clear of zero, and the columns place it. LangChain and LangGraph lose 0.08,
and they lose it on the wire too: the model sent those arguments. So the framework did not
parse the response wrongly; it built a different request. Per category the whole loss is
nested: 0.30 [0.10, 0.60] against the control's 0.80 [0.50, 1.00]. The model wrote
`shipping.address` as a single string (`"12 Example St, Springfield, 12345"`, three cases) and
gave `assignee` a `name` key the schema never had (`{"name": "web team"}` for `{"team": "web"}`,
three cases). The prompt
token counts show why: 343 against 428 on `tc-nested-02`, 85 tokens shorter on every case that
offers `place_order` or `create_ticket`. Those tokens are the nested schemas, dropped by the
`ollama` client's `Tool` model on the way out (`Tool.Function.Parameters.Property` in the
package's `_types.py`).

The framework-minus-wire column is zero on every row. No framework changed a single response
after the model sent it: ADK's two repairs never fired (the model always produced a clean
Hermes-style call that Ollama parsed), PydanticAI never retried (`model_requests` was 1 on all
720 of its responses), and `ChatOllama`'s re-parsing of string values had nothing to do.
LangGraph's `ToolNode` ran every call it was handed in every repeat (107 per repeat), the six
schema-invalid native ones included (see Gotchas).

### The benchmark, after the fix

`-x lab62-bench-after-r0`, one repeat (the before runs had no repeat-to-repeat disagreement):
every native path scores the same as the control on every case, including LangChain and
LangGraph on nested (0.80 [0.50, 1.00]). LangChain native `correct` 0.78 to 0.87, paired
+0.08 [+0.02, +0.17] against its own before run, and `schema_valid` 0.86 to 1.00; the
differences against the control are all +0.00. The JSON rows did not move.

### What the model does, the same on every path

- `correct` 0.87 native and 0.88 JSON on the control, paired difference +0.02 [-0.05, +0.10]
  (no detectable difference). The styles fail partly on different cases: natively the model
  skips the call on `tc-multiple-04` and writes a return date as `202_12-04`, and in JSON
  mode it adds `"user": ""` to two nested `assignee` objects; both styles track the same
  parcel twice on `tc-parallel-05` and invent a name for the one attendee given only by email
  on `tc-nested-04`.
- Missing arguments: three of ten cases get a call with an invented value in both styles,
  the same three: `tc-missing-03` (a 19:00 booking time natively; in JSON mode the call simply
  leaves `time` out, which is why JSON `schema_valid` is 0.98), `tc-missing-08` (German, never
  mentioned) and `tc-missing-10` (an order shipped to "123 Main St, Anytown, 12345"). On the
  other seven both styles ask. `asked` is 0.70 natively and 0.60 in JSON mode only because
  one JSON reply asks with "Please provide the subject and body of the email." and no question
  mark. With a `message` field to ask in, JSON mode asks as often as native calling does, so
  checkpoint question 3 has a clean answer for this model: the gap a calls-only schema would
  show is the format, not the model.
- Irrelevant questions: 1.00 on every path and style, tempting tools included.

### Golden: does the benchmark predict the engines?

`slop eval run -e <engine> -n 40 --no-judge -x lab62-<engine>-before` on the code before the fix:

| engine | mean_tool_calls | model searches per case | fallback_search | refusal_correct | schema_valid |
|---|---|---|---|---|---|
| lc-agent | 1.48 | 1.23 [0.93, 1.52] | 10 of 40 cases | 0.97 | 1.00 |
| pydantic-ai | 0.92 | 0.85 [0.72, 0.95] | 3 of 37 cases | 0.95 | 0.93 (3 errors) |
| adk | 0.00 | 0.00 | none | 0.97 | 1.00 |

The order does not match the benchmark, and it should not be expected to. The benchmark says
the three frameworks hand over the same calls for the same request. The golden numbers measure
how each engine builds the request and what it does when the model does not search.
`adk` retrieves before the first turn, so the model never needs `search_docs`. `pydantic-ai`
leaves the first search to the model and nags once. `lc-agent` searches for the model when it
skips, which is the 10 fallbacks. `search_docs` takes one string, so the one framework
difference the benchmark found (nested schemas) cannot reach any engine.

### The stretch goal

The fix is in `langchain_chat_model()`, so it reaches `lc-agent` and `langgraph`. Its
prediction for golden is "no change", because `search_docs` has a flat schema. Paired
`slop eval diff 20261106-124536-lc-agent-golden 20261106-144315-lc-agent-golden`
(`lab62-lca-before` and `lab62-lca-after`, 40 shared cases):

| metric | before | after | difference |
|---|---|---|---|
| schema_valid | 1.00 | 1.00 | 0.00, no detectable difference |
| refusal_correct | 0.97 | 1.00 | +0.03 [0.00, +0.07], no detectable difference |
| citations_valid | 0.86 | 0.86 | 0.00 [-0.14, +0.14], no detectable difference |
| hit@5 | 0.61 | 0.61 | 0.00 |
| mean_llm_calls | 4.47 | 4.67 | +0.20 [-0.62, +1.00], no detectable difference |
| model searches per case | 1.23 | 1.32 | +0.10 [-0.15, +0.35], no detectable difference |
| fallback_search share | 0.25 | 0.25 | 0.00 |
| mean_latency_s | 19.50 | 9.06 | -10.43 [-20.01, -2.86] |

As predicted: the engine's tool use did not move, and `schema_valid` and `refusal_correct`
did not drop. The latency difference is load, not the change: the GPU and CPU were shared
with other jobs, more heavily during the before run, and the fix runs once per process and
adds nothing per call. Seven checks flipped in both directions (citations on six cases, one
refusal), the usual run-to-run churn of an engine at temperature 0.1. `slop eval diff` takes
run directory names, so the experiment names are given in brackets.

### The checkpoint questions, from these runs

1. LangChain and LangGraph sent identical requests (the same options and prompt-token
   counts) and scored the same on every case. Their responses still differ in text on two
   cases, the same way in both repeats (`tc-nested-02`: `SKU-2002` from one, `SKU-2_002` from
   the other); see the run-order gotcha. Beyond that they can only differ after the model
   node: in the `ToolNode` (which, with JSON Schema stubs, checks names and nothing else) and
   in what the graph does with its error messages on a later turn. The `tool_node` field of
   each LangGraph record is the evidence; here it holds 107 successes per repeat and no
   rejection.
2. A framework can beat the control by repairing the response (ADK's
   `_parse_tool_call_arguments()` and `_split_message_content_and_tool_calls()` in
   `google/adk/models/lite_llm.py`, `ChatOllama`'s `_parse_arguments_from_tool_call()`) or by
   asking again (PydanticAI's retry prompt). The first shows as a non-zero "framework minus
   its own wire", the second as `model_requests` above 1. Both were zero here. A framework can
   also lose by changing the request, which is what happened: the wire column moved with the
   framework column, and the prompt-token count pointed at the cause.
3. With a `message` field to ask in, JSON mode asked on the same seven cases as native calling
   and invented values on the same three. For this model the difference is the format a calls-only
   schema would impose, not the model.

## Gotchas

- The extension points needed no change. `report_tool_call()` taking a mapping or a string
  and parsing strictly is what made the two-layer comparison cheap: the wire layer reports
  through the same hook with `source="wire"`.
- The `ollama` client drops schema keywords (see The fix). Nothing warns: the request is
  valid, the model answers, and the arguments are wrong in a way that looks like a weak model.
  Only the prompt-token count gives it away (343 tokens for `tc-nested-02` through `ChatOllama`
  against 428 on every other path), which is why the harness stores `prompt_eval_count` per
  response. Any code that passes dict tools to `ollama.chat()` hits the same thing; the raw
  path here posts JSON with httpx, so it is unaffected.
- A YAML flow mapping ate a description. `{type: number, description: Tip percentage, for
  example 15.}` parses as a `description` of "Tip percentage" plus a property keyword
  `for example 15.` with a null value. Every path sent the broken schema, so no comparison
  showed it; the `ChatOllama` path dropped the stray key and sent a different prompt from the
  others on four cases. The value is now quoted, and a test rejects null keywords in the set's
  schemas. The run before the fix was thrown away.
- `ToolNode` validates arguments only against a pydantic `args_schema`. With a JSON Schema
  dict, `BaseTool._parse_input()` (`langchain_core/tools/base.py`) returns the input
  unchanged, so the stubs ran with `shipping.address` as a string. The `ToolNode` rejected
  only unknown names, and there were none. "LangGraph validates arguments before running the
  tool" holds for tools written as typed Python functions, not for schemas from elsewhere
  (an MCP server, a dataset like this one).
- A class-based `TypedDict` inside a method of a module with `from __future__ import
  annotations` fails when LangGraph resolves its hints: `NameError: name 'Annotated' is not
  defined`, because the annotation strings are evaluated in the module's globals. The
  functional form `TypedDict("State", {...})` avoids it.
- The proxy has to drop `content-encoding`, `transfer-encoding` and `content-length` from the
  upstream response before writing the body back: httpx has already decoded and de-chunked
  it.
- `ChatOllama` streams (`"stream": true`) and adds `num_predict: 2048`; LiteLLM and ADK send
  `options` the way the raw path does; PydanticAI sends `temperature` and `seed` at the top
  level of a `/v1` request and `reasoning_effort: "none"`. None of that changed a score:
  with the schemas fixed, every native path scores the same as the control on every case.
- Run order leaves a trace. The harness runs the paths in a fixed order per case, raw first.
  Identical requests then give slightly different text: across the six paths the control is
  the odd one out on four or five replies and one or two calls per style ("provide your
  departure city" against "specify your departure city"), and LangChain and LangGraph, which
  send identical requests one after the other, differ on two nested cases in both repeats.
  The most likely cause is Ollama reusing the cached prompt for a request that follows an
  identical one, which changes the arithmetic slightly; these runs do not prove it. No score
  changed except on the one PydanticAI case in Measurement, but rotating the path order per
  case (or restarting the model between paths) would take it out of the comparison.
- Importing LiteLLM costs about 20 seconds the first time in a process (it is the slowest
  part of the adapter tests). ADK's model is driven with `asyncio.run()` per call, which makes
  LiteLLM's logging worker log "event loop changed" warnings; they are harmless.
- Latency follows whatever else the GPU and CPU are doing: on a heavily loaded CPU the same
  calls took 3.5 s instead of 0.6 s. The paths run interleaved per case, so latencies compare
  within a run, not across runs.

## What to try next

- Multi-turn missing arguments, the lab's second stretch: answer the model's question from
  a scripted user turn and score the call that follows. The three cases where the model
  invented a value would show whether it uses the answer or keeps its guess.
- Harder relevance cases. Every path scored 10 of 10 on irrelevant questions; tools that
  almost fit ("convert 5 miles to km" with `convert_currency`) would make the category
  discriminate.
- A model with another template. Qwen3's Hermes-style `<tool_call>` blocks parse cleanly on
  Ollama, so ADK's repairs never fired; a model that writes Python-literal arguments or bare
  JSON (some Llama 3.2 and Mistral builds do) would make the framework-minus-wire column
  non-zero.
- Report the fix upstream, or pin a newer `ollama` client once its `Property` model keeps
  undeclared keywords. `keep_ollama_tool_schemas()` reaches into a private module.
- A pydantic `args_schema` built from each JSON Schema for the LangGraph stubs, so the
  `ToolNode` row shows what real validation would have caught.

## Changelog

- 2026-11-18: the tool-schema fix is named by its symbol,
  `src/slop_academy/llm.py:keep_ollama_tool_schemas`. No figure changed.
