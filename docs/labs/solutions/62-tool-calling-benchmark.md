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

`./slop eval run -e <engine> -n 40 --no-judge -x lab62-<engine>-before` on the code before the fix:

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
`./slop eval diff 20261106-124536-lc-agent-golden 20261106-144315-lc-agent-golden`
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
refusal), the usual run-to-run churn of an engine at temperature 0.1. `./slop eval diff` takes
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

## Part 2: many tool schemas, tool search and code mode

### Approach

The distractor pool, `evals/datasets/toolpool.yaml`, is a `kind: toolcall` set with 100 tools
and no cases. 26 are near-misses, two for each tool of part 1's set, tagged `near-miss` and
`near:<that tool>`: the same domain and the wrong action (`get_weather_forecast` for a day
ahead next to `get_weather`, `save_email_draft` next to `send_email`, `get_order_status` by
order number next to `track_package`). Each was read against every case it can land in, and
none answers a case's question. The other 74 come from unrelated domains (HR, invoicing, smart
home, deployments, CRM, fitness) and are tagged `unrelated` and `domain:<name>`. Two kinds of
tool are left out on purpose: web search, a dictionary, unit conversion or a calculator would
answer the irrelevant cases, and anything that knows the user's location, contacts or orders
would answer the missing-argument cases. No schema has a nested object: each takes zero to four
described parameters, and three of them take a list of strings.

Padding is `pad_tools()` in `src/slop_academy/evals/toolsearch.py`: the case's own tools plus
distractors up to n. The pool is shuffled once per seed and case and then cut, so 50 tools keep
every distractor that 20 chose. The offered list is shuffled again per seed, case and n, and
where each of the case's tools landed is recorded. Position is therefore a recorded variable,
not a fixed one. Size 0 offers no tools at all, which is the baseline for counting tokens.

Scoring is part 1's scorer against what was offered. `scored_case()` in the harness replaces the
case's tool list with the offered names, so a call to a distractor is a wrong function and a
call to a tool that was never offered is a hallucinated one. Each wrong call is also labelled
near-miss, unrelated, or one of the set's own tools.

The window: `chat_context_window()` is read before and after each run (the harness says so if
the two differ, and they never did), the first turn's `prompt_eval_count` is stored per
response, and the server's body is kept on a refusal. Part 1's raw path called
`raise_for_status()`, which keeps the status and drops the body, and the body is where Ollama
names the token count. It now raises with the first 300 characters of the body.

Retrieval is `ToolIndex`. Every tool of the set and the pool is embedded once with
`embed_documents()`: the name with its underscores as spaces, the description, and each
parameter's name and description. The question goes through `embed_query()`, tools rank by
cosine similarity, and the top k come from the case's own 100-tool padded list, so the
candidates are exactly what the 100-tool run would have sent.

The search turn is `search_turn()`. The first turn offers the top k plus `SEARCH_TOOL`, which
takes one `query` string. If the model calls it, the reply is one line per match (the name and
the description's first line), the matches' schemas join the offered list, and the model gets
one more turn, which is the one scored. A second search is recorded, not answered. Calls to
`search_tools` never reach the scorer, so they count as neither hallucinated nor unnecessary,
and the report counts them apart. Two options came out of the first results (see Gotchas):
`--search-prompt` swaps part 1's system prompt for `SEARCH_SYSTEM_PROMPT`, and
`--retrieve 0 --search-tool --search-k 5` offers `search_tools` alone, the shape of deferred
tools.

### The code

About 3,000 lines with the tests and the pool, on the `solutions/lab-62` branch:
`evals/datasets/toolpool.yaml`; `src/slop_academy/evals/toolsearch.py` (padding, window share,
the index, recall@k, the search tool and its prompt, the search turn; it makes no server calls,
so the tests drive it with a fake encoder and a fake model); the harness options in
`scripts/tool_bench.py` (`--pool`, `--tools`, `--retrieve`, `--search-tool`, `--search-prompt`,
`--search-k`, `--twice`, `--at`, and two measure-only modes, `--recall` and `--stub-tokens`);
the raw path's error body in `src/slop_academy/evals/toolbench.py`; and
`tests/test_toolsearch.py`. The branch also drops the test in
`tests/test_lab_hooks_62_scaling.py` that checks none of this exists.

The padding, which every table depends on:

```python
def pad_tools(case_id, own, pool, n, seed):
    own = list(own)
    if n < len(own):
        raise ValueError(f"{case_id}: {n} tools asked, but the case offers {len(own)} of its own")
    taken = {t.name for t in own}
    candidates = [t for t in pool if t.name not in taken]
    need = n - len(own)
    if need > len(candidates):
        raise ValueError(f"{case_id}: the pool has {len(candidates)} distractors, {need} needed")
    order = list(candidates)
    random.Random(f"{seed}:{case_id}").shuffle(order)  # once per case: the sizes nest
    offered = own + order[:need]
    random.Random(f"{seed}:{case_id}:{n}").shuffle(offered)  # then per size
    positions = {t.name: i for i, t in enumerate(offered) if t.name in taken}
    return Padded(offered, positions)
```

The search turn, up to the second model call:

```python
def search_turn(chat, messages, offered, search, source):
    offered = list(offered)
    first = chat(list(messages), [*offered, SEARCH_TOOL])
    calls = _calls(first)
    queries = [_query_of(args) for name, args in calls if name == SEARCH_TOOL.name]
    if not queries:
        for name, args in calls:
            report_tool_call(name, args, source=source)
        return SearchOutcome(offered, reply=str(first.get("content") or ""))
    follow = [*messages, {"role": "assistant", **dict(first)}]
    for name, args in calls:
        if name == SEARCH_TOOL.name:
            found = search(_query_of(args), [t.name for t in offered])
            names = {t.name for t in offered}
            offered += [t for t in found if t.name not in names]
            content = search_reply(found)
        else:
            content = "Not run. Call it again if you still need it."
        follow.append({"role": "tool", "tool_name": name, "content": content})
    second = chat(follow, [*offered, SEARCH_TOOL])
    # report the second turn's real calls; a second search_tools call is only recorded
```

### Measurement

All runs use the default 4B instruct chat model on its derived tag, with a window of 8,192
tokens (read before and after every run), temperature 0, seed 1, native calling and one
repeat. Part 1 found no response changing between repeats at temperature 0, so the intervals
are over the 60 cases. Retrieval also loads the default embedding model. The runs, about an
hour of GPU time in all:

```sh
TB="uv run python scripts/tool_bench.py -d toolcall --pool toolpool --seed 1 --repeats 1"
$TB --paths raw --styles native --tools 0,5,20,50,60,70,100 -x lab62-scale-raw
$TB --paths langchain --styles native --tools 0,5,20,50,70 -x lab62-scale-langchain
$TB --paths raw,langchain,langgraph,pydantic-ai,litellm,adk --styles native --tools 70,100 --limit 10 -x lab62-scale-paths
$TB --paths raw --styles native --tools 50 --twice --limit 10 -x lab62-twice
$TB --recall 3,5,10 --tools 100
$TB --paths raw --styles native --tools 100 --retrieve 5 -x lab62-top5
$TB --paths raw --styles native --tools 100 --retrieve 5 --search-tool -x lab62-top5-search
$TB --paths raw --styles native --tools 100 --retrieve 5 --search-tool --search-prompt -x lab62-top5-search-prompt
$TB --paths raw --styles native --tools 100 --retrieve 0 --search-tool --search-prompt --search-k 5 -x lab62-search-only
$TB --stub-tokens --tools 0,20,50
```

The same three retrieval runs with `--retrieve 3` make the top-3 rows. `--report` over the raw
run and the retrieval runs together pairs each retrieval row against the padded sizes.

#### Tool count against accuracy and the window

Raw path, 60 cases. Prompt tokens are the mean `prompt_eval_count`; tokens per tool subtract
each case's no-tools count and divide by the tools offered:

| tools | correct | right_function | exact_arguments | no_unnecessary_call | prompt tokens | share of window | tokens per tool | did not fit | latency s |
|---|---|---|---|---|---|---|---|---|---|
| none | 0.33 [0.22, 0.47] | 0.00 | 0.00 | 1.00 | 108 | 0.01 | - | 0/60 | 0.68 |
| 5 | 0.90 [0.82, 0.97] | 0.97 [0.93, 1.00] | 0.95 [0.88, 1.00] | 0.93 [0.87, 0.98] | 654 | 0.08 | 109 | 0/60 | 0.57 |
| 20 | 0.88 [0.80, 0.97] | 0.95 [0.88, 1.00] | 0.93 [0.82, 1.00] | 0.93 [0.87, 0.98] | 1,960 | 0.24 | 93 | 0/60 | 0.86 |
| 50 | 0.88 [0.80, 0.97] | 0.97 [0.93, 1.00] | 0.95 [0.88, 1.00] | 0.92 [0.83, 0.98] | 4,544 | 0.55 | 89 | 0/60 | 1.53 |
| 60 | 0.87 [0.77, 0.95] | 0.95 [0.88, 1.00] | 0.90 [0.80, 0.97] | 0.93 [0.87, 0.98] | 5,417 | 0.66 | 88 | 0/60 | 1.94 |
| 70 | 0.85 [0.75, 0.93] | 0.90 [0.80, 0.97] | 0.88 [0.78, 0.97] | 0.93 [0.87, 0.98] | 6,280 | 0.77 | 88 | 0/60 | 2.22 |
| 100 | 0.00 | 0.00 | 0.00 | 1.00 | refused (8,779 to 9,035 by the server's count) | 1.08 | - | 60/60 | 0.73 |

Paired by case on `correct`:

| tools | against 5 tools | against 70 tools, the largest that fits |
|---|---|---|
| 5 | - | +0.05 [+0.00, +0.12], no detectable difference |
| 20 | -0.02 [-0.05, +0.00], no detectable difference | +0.03 [+0.00, +0.08], no detectable difference |
| 50 | -0.02 [-0.05, +0.00], no detectable difference | +0.03 [-0.03, +0.10], no detectable difference |
| 60 | -0.03 [-0.08, +0.00], no detectable difference | +0.02 [-0.03, +0.07], no detectable difference |
| 70 | -0.05 [-0.12, +0.00], no detectable difference | - |
| 100 | -0.90 [-0.97, -0.82] | -0.85 [-0.93, -0.75] |

Below the cliff, no step is detectable on 60 cases. Every difference goes the same way,
though. Against 5 tools the model lost one case at 20, one at 50, two at 60 and three at 70,
gained none at any size, and `right_function` is lowest at 70. That is what a slow decline
looks like, and 60 cases with one repeat cannot tell it from noise. What did not happen is
clearer. In 300 padded requests that fit (60 cases at five sizes), the model never called a
distractor, near-miss or unrelated. The cases it lost went four other ways:

- It did not see an offered tool. On `tc-multiple-01` ("is it raining in Oslo") at 20 and 70
  tools, it replied that none of the available functions gives current weather, with
  `get_weather` 11th of 20 and 59th of 70.
- It wrote the call as JSON text in the reply instead of a tool call. On `tc-parallel-10` at 60
  and 70 tools the content is `{"name": "translate_text", "arguments": {...}}`; the raw path
  does not parse calls out of text, so the scorer sees no call.
- It slipped on the calls themselves: one call of two parallel ones (`tc-parallel-09` at 70) and
  a wrong nested argument (`tc-nested-06` at 60).
- It filled in a value it should have asked for. On `tc-missing-05` at 50 tools it called
  `set_reminder` instead of asking, the one missing-argument case the padding moved.

The missing-argument cases sit at 5 or 6 of 10 at every size: padding did not change how often
the model invents a value. Latency grows with the prompt, 0.57 s at 5 tools to 2.22 s at 70.
Each size shuffles its own list, so consecutive requests share little beyond the system prompt
and most of every prompt is evaluated afresh.

At 50 tools, on the 40 cases that need a tool:

| first third | middle third | last third | near-miss offered | no near-miss |
|---|---|---|---|---|
| 1.00 (n=14) | 0.94 [0.82, 1.00] (n=17) | 0.89 [0.67, 1.00] (n=9) | 0.97 [0.90, 1.00] (n=31) | 0.89 [0.67, 1.00] (n=9) |

Position runs the expected way, and the intervals overlap. The near-miss split runs the other
way: with the right tool on the list, the near-misses cost nothing. They cost accuracy later,
when retrieval left the right tool out.

LangChain, the same sizes on all 60 cases, sent the same prompt-token count as the raw path on
all 300 requests and scored the same `correct` on 299 of them (one missing-argument case at 20
tools went the other way). With part 1's schema fix in, `ChatOllama` sends what the raw path
sends.

#### The cliff, and what each path hands back

70 tools took 6,131 to 6,460 prompt tokens and fit. 100 tools needed 8,779 to 9,035, and every
request was refused. 80 and 90 tools were not run; at 88 tokens per distractor, the prompt alone
would pass 8,192 tokens at about 90 tools. Every refusal was HTTP 400 with
`exceed_context_size_error`, and the message names the count: `request (8847 tokens) exceeds
the available context size (8192 tokens), try increasing it`. Nothing was truncated. On the ten
simple cases, through all six paths:

| path | 70 tools: correct | prompt tokens | 100 tools: what came back |
|---|---|---|---|
| raw | 10/10 | 6,256 | `httpx.HTTPStatusError`, the harness's own, with the body |
| langchain, langgraph | 10/10 | 6,256 | `ollama.ResponseError` with the server's JSON |
| pydantic-ai | 10/10 | 6,256 | `ModelRequestRejectedError`, status 400, the body in the message (through `/v1`) |
| litellm, adk | 10/10 | 6,256 | `litellm.BadRequestError`, "Ollama_chatException" and the body |

Each path sent exactly one request and raised. None retried, none returned an empty reply, and
the harness kept each exception on the response and counted it under "did not fit". The
OpenAI-compatible endpoint that PydanticAI uses refuses the same way as `/api/chat`. The count is
identical on every path at 70 tools, so no framework changed the schemas on the way out.

#### What `prompt_eval_count` counts

The same 50-tool request twice in a row, on ten simple cases: 4,524 tokens both times on every
case, and 1.59 s then 0.45 s. Ollama reuses the cached prefix and still reports the whole
prompt, so the count is the prompt's size, not the work done, and the cache shows only in the
latency. It shows in the six-path run too: the raw path goes first on each case and takes
1.66 s, and the five framework paths after it, sending the same prompt, take 0.52 s to 0.63 s.
Latencies across paths in one run measure the run order, not the frameworks. The token counts
need no rotation, since the cache does not change them.

#### Tool retrieval alone

recall@k of the case's needed tools within its 100-tool list (mean over cases):

| embedded text | cases | recall@3 | recall@5 | recall@10 |
|---|---|---|---|---|
| name, description (needs a tool) | 40 | 0.80 [0.68, 0.91] | 0.90 [0.81, 0.97] | 0.91 [0.82, 0.99] |
| name, description, parameters (needs a tool) | 40 | 0.85 [0.74, 0.94] | 0.89 [0.79, 0.97] | 0.94 [0.86, 1.00] |
| name, description (missing argument) | 10 | 0.80 [0.50, 1.00] | 0.80 [0.50, 1.00] | 0.90 [0.70, 1.00] |
| name, description, parameters (missing argument) | 10 | 0.80 [0.50, 1.00] | 0.80 [0.50, 1.00] | 0.90 [0.70, 1.00] |

Adding the parameter descriptions made no detectable difference; the index embeds them. For a
missing-argument case the needed tool is the one it would call once given the value
(`expected_tools()`), and irrelevant cases need none, so neither is in the first two rows.

#### Retrieval and search with 100 tools in the pool

Raw path, 60 cases, the 70-tool row repeated for reference:

| first turn offers | correct | right_function | exact_arguments | no_unnecessary_call | prompt tokens | share of window | latency s | model calls | searched |
|---|---|---|---|---|---|---|---|---|---|
| all 70 (no retrieval) | 0.85 [0.75, 0.93] | 0.90 [0.80, 0.97] | 0.88 [0.78, 0.97] | 0.93 [0.87, 0.98] | 6,280 | 0.77 | 2.22 | 1.00 | - |
| top 5 | 0.87 [0.77, 0.95] | 0.88 [0.78, 0.97] | 0.85 [0.72, 0.95] | 0.97 [0.92, 1.00] | 691 | 0.08 | 0.59 | 1.00 | - |
| top 5 + `search_tools` | 0.83 [0.73, 0.92] | 0.85 [0.72, 0.95] | 0.80 [0.65, 0.90] | 0.97 [0.92, 1.00] | 811 | 0.10 | 0.63 | 1.00 | 0/60 |
| top 5 + `search_tools`, search prompt | 0.85 [0.75, 0.93] | 0.85 [0.72, 0.95] | 0.82 [0.70, 0.93] | 0.97 [0.92, 1.00] | 850 | 0.10 | 0.62 | 1.00 | 0/60 |
| top 3 | 0.83 [0.73, 0.92] | 0.82 [0.70, 0.93] | 0.80 [0.68, 0.93] | 0.97 [0.92, 1.00] | 498 | 0.06 | 0.52 | 1.00 | - |
| top 3 + `search_tools` | 0.80 [0.68, 0.90] | 0.82 [0.70, 0.93] | 0.78 [0.62, 0.90] | 0.95 [0.88, 1.00] | 618 | 0.08 | 0.58 | 1.00 | 0/60 |
| top 3 + `search_tools`, search prompt | 0.82 [0.72, 0.90] | 0.82 [0.70, 0.93] | 0.78 [0.62, 0.90] | 0.97 [0.92, 1.00] | 657 | 0.08 | 0.56 | 1.00 | 0/60 |
| `search_tools` alone, search prompt | 0.33 [0.22, 0.47] | 0.00 | 0.00 | 1.00 | 344 | 0.04 | 0.44 | 1.00 | 0/60 |

Paired by case on `correct`:

| first turn offers | against 5 tools | against 70 tools |
|---|---|---|
| top 5 | -0.03 [-0.12, +0.05], no detectable difference | +0.02 [-0.08, +0.12], no detectable difference |
| top 5 + `search_tools` | -0.07 [-0.17, +0.02], no detectable difference | -0.02 [-0.12, +0.08], no detectable difference |
| top 5 + `search_tools`, search prompt | -0.05 [-0.13, +0.03], no detectable difference | +0.00 [-0.10, +0.10], no detectable difference |
| top 3 | -0.07 [-0.17, +0.03], no detectable difference | -0.02 [-0.13, +0.10], no detectable difference |
| top 3 + `search_tools` | -0.10 [-0.18, -0.02] | -0.05 [-0.15, +0.05], no detectable difference |
| top 3 + `search_tools`, search prompt | -0.08 [-0.18, +0.02], no detectable difference | -0.03 [-0.15, +0.08], no detectable difference |
| `search_tools` alone | -0.57 [-0.72, -0.42] | -0.52 [-0.67, -0.37] |

Top-5 retrieval is the result. With all 100 tools in the pool it scores within noise of 5 tools
and of 70, at 691 prompt tokens instead of 6,280 (8% of the window instead of 77%) and about a
quarter of the latency. Its failures are retrieval misses. Seven cases had a needed tool outside
the top 5. On four of them the model answered in text ("I cannot provide the current trading
price of NVDA"), on one it called the near-miss that outranked the right tool
(`save_email_draft` for `send_email`), and two were missing-argument cases that a miss turns
into a pass, because nothing is left to misuse. Top 3 misses nine and trails top 5 by
+0.03 [+0.00, +0.08] paired, no detectable difference.

Search on demand recovered nothing, because the model never searched: not once in 300 requests
across the five search configurations, including every request whose top k had missed the
needed tool. Part 1's system prompt says "If no offered tool fits, answer directly without
calling a tool", the opposite of what a search tool needs, so `--search-prompt` replaces it
with `SEARCH_SYSTEM_PROMPT`, which says to call `search_tools` when no offered tool fits. Still
no search. With `search_tools` as the only tool and that prompt, the model answered all 60
questions in text ("I cannot track parcels directly as no tool is available for this task")
and scored exactly as with no tools at all, case for case. The same model calls part 1's
`search_docs` readily in the engines (1.23 model searches per case in the stretch-goal runs
above), so it can call a search tool. What it does not do is treat a tool as a way to find other
tools. On this model the search tool only costs: 120 prompt tokens on every request (160 with
the longer prompt), and its presence moved two cases at k = 5 and two at k = 3 without being
called (-0.03 [-0.08, +0.00] paired against the same top k, no detectable difference).

#### Code mode: stubs against schemas

Whole prompts, counted by the server with one generated token: part 1's system prompt with the
tools as native schemas, against the code-mode prompt with `render_stubs()` of the same tools.

| tools | cases | schemas | stubs | stubs / schemas |
|---|---|---|---|---|
| the case's own | 60 | 351 | 214 | 0.61 |
| 20 | 60 | 1,960 | 1,156 | 0.59 |
| 50 | 60 | 4,544 | 2,677 | 0.59 |

The stubs take 40% fewer tokens at every size. At that ratio 100 tools as stubs would come to
about 5,200 tokens and fit the window that refused them as schemas; that is an extrapolation,
since 100 was not counted. The rest of the stretch goal, programs run in lab 52's sandbox and the
multi-step tasks against a native loop, is not in this solution, which has no sandbox.

### The checkpoint questions, part 2

1. 70 tools fit (6,131 to 6,460 of 8,192 tokens) and 100 did not (8,779 to 9,035). The server
   refused with HTTP 400 and `exceed_context_size_error`, naming the count, and every path
   raised after one request: `HTTPStatusError` from the raw path, `ollama.ResponseError` from
   LangChain and LangGraph, `ModelRequestRejectedError` from PydanticAI, and
   `litellm.BadRequestError` from LiteLLM and ADK. No fall below the cliff is detectable on 60
   cases; the drift from 5 to 70 tools is -0.05 [-0.12, +0.00], all of it one way. Without
   retrieval I would put about 20 tools in front of this model. Accuracy never separates from 5
   tools below the cliff, so the window is the constraint, and 20 tools cost a quarter of it
   while 50 cost more than half, which an agent loop needs for its conversation and tool
   results.
2. Retrieval fails before the first turn, silently. When the top k misses, the model never sees
   the tool, answers in text or takes a near-miss, and nothing in the turn can recover. It costs
   no model call, only an embedding of the question, and here took the prompt from 6,280 tokens
   to 691. Search on demand can recover from a retrieval miss at the price of a second model
   call whenever it is used, and costs its own schema on every request. On this model it was
   never used, so it recovered nothing and cost 120 tokens per request.
3. Only the first saving was measured here: stubs cut the prompt by about 40% at every size.
   The second saving, only what the program prints coming back, and the programs that fail
   need the sandbox runs, which this solution does not include.

### Gotchas, part 2

- The system prompt fought the search tool. Part 1's prompt tells the model to answer directly
  when no offered tool fits, so a search turn built on it measures the prompt as much as the
  model. Replacing it changed nothing on this model, but without the second prompt the 0 of 60
  would have had two explanations.
- `raise_for_status()` drops the reason. Its message carries the status and the URL; the body,
  where Ollama names the token count and the error type, is lost unless the harness keeps it.
- Tokens per tool is not a constant. The set's own tools are nested and the distractors flat, so
  the mean falls as n grows (109 at 5 tools, 88 at 70), and the tools retrieved for a question
  cost about 117 each because they tend to be the set's own. Count your real tools, not a
  template.
- `prompt_eval_count` counts the cached prefix (see above). Comparing latency across paths, or
  across two sends of one request, compares the cache.
- Padding shuffles per size, so a case's tool moves between 20 and 70 tools, and the paired
  size comparison carries position along with count. The position table at 50 tools is the
  check, and it showed no detectable effect.
- `--limit 10` takes the first ten cases of the file, which are all simple ones. The six-path
  cliff check answers "what comes back", not "how accurate".
- A retrieval miss turns a missing-argument case into a pass. Report those cases apart in
  recall, as the table does, or they flatter the end-to-end rows.
- Near-miss calls showed up only in the retrieval runs, never with the right tool on the list.
  Labelling each wrong call by kind is what separates "the model confused two tools" from
  "retrieval left the right one out".

### What to try next, part 2

- The code-mode runs: lab 52's sandbox, a recording body behind each stub, 20 and 100 tools,
  and the multi-step tasks against a native loop. The stub count says 100 tools fit as stubs
  where they do not as schemas; whether a 4B model writes runnable programs against them is
  the open question.
- A search the model does not have to choose: list every tool's name in the system prompt (a
  few tokens each) and send a schema once the model names it, or search for the model when its
  reply says no tool fits, as part 1's `lc-agent` fallback does for documents.
- A model that searches. The 0 of 300 belongs to this model; a larger instruct model, or one
  trained with deferred tools, may call `search_tools`, and then the "found a missed tool"
  column starts to mean something.
- 80 and 90 tools, to place the edge, and two repeats at 50 and 70 tools, to see whether the
  one-way drift holds.
- A derived tag with a 16,384-token window, and `./slop vram` before and after, to put a price on
  moving the cliff.
- BM25 over tool names and descriptions beside the embedding, for questions that name the thing
  by a word the description does not use.

## Changelog

- 2026-11-18: the tool-schema fix is named by its symbol,
  `src/slop_academy/llm.py:keep_ollama_tool_schemas`. No figure changed.
- 2026-11-19: notes for part 2 added (many tool schemas, tool retrieval, tool search on demand
  and the code-mode token count). Part 1's figures are unchanged.
- 2026-11-19: part 2's list of lost cases gains `tc-missing-05` at 50 tools, positions count
  from one, and the pool's tags and parameter counts are given exactly. No figure changed.
