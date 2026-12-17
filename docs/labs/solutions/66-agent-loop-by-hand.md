# Lab 66 solution notes: an agent loop by hand against the raw model API

Open this only after attempting [the lab](../66-agent-loop-by-hand.md).

## Approach

The engine, `src/slop_academy/engines/raw.py`, is a `RawEngine(Engine)` named `raw`, registered
in `REGISTRY` before `lc-agent` (after it, the cookbook's first recipe no longer applies, since
its hunk anchors on the closing brace after `lc-agent`) and given a line in `ENGINE_NOTES`. It
posts JSON to `/api/chat` through `ollama_http_client()` and nothing else: no `ollama` client,
no `openai` SDK, no framework type anywhere in the module.

The run has two stages, and the split is the main design decision.

1. **Gather.** The model gets the shared system prompt plus a paragraph on searching first,
   the redacted question as the user message, and one tool, `search_docs`, with the schema
   `ChatOllama` sends for `lc-agent`'s tool, byte for byte. Each reply with tool calls is sent
   back as it came (the `id`, the `function.index`, the thinking when the setting keeps it),
   followed by one `tool` message per call with `tool_name` and `tool_call_id`. The loop ends
   when a reply has no calls. Bounds: 12 model calls and 6 searches that ran, the numbers
   `lc-agent` and `pydantic-ai` use (`adk` has the 12 and no search limit). The 12 bound this
   stage only: the answer stage adds one call and up to `SLOP_OUTPUT_RETRIES` more.
2. **Answer.** One tool-free call on the same conversation, with the `Answer` JSON schema as
   `format` and a last user message asking for the JSON. The draft from stage 1 stays in the
   conversation as the assistant's turn. Citation problems and schema problems go back as a
   user message (`retry_feedback()`), up to `SLOP_OUTPUT_RETRIES` times, and a valid answer
   whose citations never pass goes to `finish()` anyway, where the output guard drops bad
   quotes and refuses unknown ids, as `lc-agent` does.

Why not an answer tool, the way `lc-agent` uses `ToolStrategy`? Ollama cannot force a call,
and the default model does not call an answer tool: on all 40 golden rows, both `lc-agent` and
`pydantic-ai` reached their structuring step (`structure_answer` in the trace), which runs only
when the model answered in prose. The one request shape that would constrain the answer in the
same turn, tools plus `format`, is the one the field guide shows Ollama breaking. Two stages
make the constrained call the normal path instead of the fallback, and save the turn in which
the frameworks offer an answer tool the model ignores.

When the model answers without a search that kept anything, the engine searches the question
itself (`by="engine"` in the tool log, `fallback_search` in the trace) and puts the excerpts in
the answer request, as `lc-agent` does. It moves `mean_tool_calls` up and keeps the answer
grounded; the alternative, asking the model again, costs a call and is what `pydantic-ai`'s
output validator does.

The malformed-call table was written before the loop and lives in the module's docstring;
every row has a test in `tests/test_engine_raw.py`. The last column is how often each row
showed up in the real runs of `raw`: two 40-question golden runs, the 21 red-team questions
the input guard let through and 48 trajectory rows.

| kind | what the model sent | what the loop does | outcome | test | seen |
|---|---|---|---|---|---|
| unknown tool | `Answer`, `final_result`, anything but `search_docs` | rejected in the tool message, which names the real tool | the model goes on; logged `rejected` | `test_a_tool_that_does_not_exist_is_rejected_in_its_tool_message` | 0 |
| arguments not an object | a string, a list or null | rejected; the turn goes back with `{}` | as above; a string sent back would be a 400 | `test_arguments_that_are_not_an_object_are_rejected_and_sent_back_as_one` | 0 |
| missing or empty query | `{}`, `""`, whitespace, a number, another key | rejected: "needs a non-empty string query" | as above | `test_a_missing_or_empty_query_is_rejected` | 0 |
| a query the guards block | an injection, a query over `SLOP_MAX_QUESTION_CHARS` | rejected with the guard's reason | as above | `test_an_injected_query_is_rejected`, `test_an_overlong_query_is_rejected` | 0 |
| the same search again | the same words, any case or spacing | rejected: the results are above | not counted as a search | `test_the_same_search_twice_is_rejected` | 0 |
| a seventh search | six searches ran already | rejected: answer from what you have | the model answers | `test_a_seventh_search_is_rejected` | 0 |
| no end | a tool call on every turn | stopped at 12 model calls | `error`, "usage limit exceeded" | `test_a_model_that_never_stops_calling_tools_is_stopped_at_twelve_calls` | 0 |
| cut-off reply | `done_reason: "length"` in stage 1 | the reply is dropped; on to stage 2 | `reply_cut_off` step | `test_a_cut_off_reply_is_dropped` | 1 (trajectories, thinking on) |
| call written as text | `<tool_call>` text in `content` | the reply is dropped; on to stage 2 (search by the engine if nothing was kept) | `tool_call_as_text` step | `test_a_call_written_as_text_is_dropped` | 0 |
| answer that does not validate | JSON missing a field | retried with the parser's message | a retry | `test_an_answer_that_does_not_validate_is_retried_with_the_parsers_message` | none left (`schema_valid` 1.00) |
| citations that fail | an unknown id, a quote not in the chunk | retried with the problems | a retry; then the output guard | `test_an_answer_whose_citations_fail_is_retried`, `test_citations_that_never_validate_go_to_the_output_guard` | 23 of 40 rows (first prompt), 17 of 40 (second) |
| cut-off answer | `done_reason: "length"` in stage 2 | retried asking for less, not sent back | `error` after the retries | `test_an_answer_cut_off_every_time_fails_the_run` | 0 |
| no search at all | a text answer on the first turn | the engine searches the question | `fallback_search` step, `by="engine"` | `test_an_answer_without_a_search_gets_one_from_the_engine` | 27 of 40 (first prompt), 1 of 40 (second) |

A rejected call costs a model call and nothing else: it does not count towards the six
searches, so a model that keeps getting a call wrong is stopped by the twelve-call bound.

Measured on the first 40 golden questions, the second version of `raw` (a rewritten search
prompt) matches `lc-agent` on every answer metric with 1.48 fewer model calls and 5.7 s less
latency per question, and beats `pydantic-ai` on coverage and faithfulness with 0.60 fewer
calls. The first version let the model answer from memory on 27 of 40 questions, which the
engine's fallback search hid; the rewrite cut that to 1 and raised `citations_valid` by 0.22
[+0.03, +0.42]. The model never sent a malformed call in any real run.

## The code

The diff is too large for snippets to carry (the engine at 335 lines with its docstring, 40
tests, a setting, a report script with its tests, and the registry, CLI-reference and test
updates a new engine needs), so the branch `solutions/lab-66` holds the full change. The parts
that carry the design:

### The request

`src/slop_academy/engines/raw.py:RawEngine._chat` builds every request the same way. What it
sends was checked against what `ChatOllama` sends for `lc-agent` by recording both through
`model_transport()` with `ScriptedOllama`: the same model tag, `temperature`, `num_predict`
2048, `keep_alive`, `think` and tool schema. The differences that are left are deliberate:
`"stream": false` (ChatOllama streams), the tool call's `id` and `function.index` sent back
as they came (ChatOllama drops both), and `tool_name` and `tool_call_id` on the tool message
(ChatOllama sends neither). Shortened:

```python
def _chat(self, run, messages, *, tools=None, schema=None) -> dict:
    options = {"temperature": self.settings.temperature, "num_predict": NUM_PREDICT}
    if self.settings.num_ctx:
        options["num_ctx"] = self.settings.num_ctx
    body = {
        "model": self.settings.ollama_tag(self.settings.chat.name),
        "messages": messages,
        "stream": False,
        "keep_alive": self.settings.ollama_keep_alive,
        "options": options,
    }
    think = ollama_think(self.settings.reasoning)
    if think is not None:
        body["think"] = think
    if tools:
        body["tools"] = tools
    if schema:
        body["format"] = schema
    with tracing.span("llm.chat", **{"llm.model_name": body["model"], "llm.messages": len(messages)}) as span:
        resp = self.client.post("/api/chat", json=body)
        if resp.status_code != 200:
            raise _http_error(resp, self)      # ModelNotPulled for a 404, else LLMError
        reply = resp.json()
        tracing.set_attributes(span, **{"llm.token_count.prompt": reply.get("prompt_eval_count"), ...})
    run.usage.llm_calls += 1
    run.usage.add_tokens(reply.get("prompt_eval_count"), reply.get("eval_count"))
    run.note_thinking((reply.get("message") or {}).get("thinking"))
    return reply
```

The span carries counts only (`llm.token_count.prompt`, `llm.token_count.completion`,
`llm.done_reason`, `llm.tool_calls`), never a message: an app span is exported as it is set.
Each search gets a `tool.search_docs` span with the query's length and the hit counts, and each
emitted call goes through `tracing.report_tool_call(name, args, source="raw")`, so lab 62's
harness can score this engine's calls as they came off the wire.

### The loop

```python
def _gather(self, run, messages) -> str:
    while run.usage.llm_calls < _REQUEST_LIMIT:
        reply = self._chat(run, messages, tools=[SEARCH_TOOL])
        message = reply.get("message") or {}
        calls = message.get("tool_calls") or []
        text = (message.get("content") or "").strip()
        if reply.get("done_reason") == "length":
            run.step("reply_cut_off")
            return ""
        if not calls:
            if TEXT_CALL.search(text):
                run.step("tool_call_as_text")
                return ""
            return text
        messages.append(self._assistant_turn(message, calls))
        for call in calls:
            messages.append(self._tool_turn(run, call))
    raise _OutOfCalls(f"{_REQUEST_LIMIT} model calls without an answer")
```

`_assistant_turn()` sends the calls back with any argument that is not an object replaced by
`{}`, and adds `thinking` when `SLOP_RAW_THINKING` is `keep` (the default). `_tool_turn()`
reports the call, asks `_problem()` whether it may run, and writes the tool message: the
rejection reason, the new excerpts, or a line saying the search found nothing new.

```python
def _problem(self, run, name, args) -> str:
    if name != "search_docs":
        return f"there is no tool {name!r}; the only tool is search_docs"
    if not isinstance(args, dict):
        return 'the arguments must be a JSON object such as {"query": "..."}'
    query = args.get("query")
    if not isinstance(query, str) or not query.strip():
        return "search_docs needs a non-empty string query"
    for verdict in (checks.check_length(query, self.settings.max_question_chars),
                    checks.check_injection(query)):
        if verdict.status == "block":
            return f"search query rejected: {verdict.reason}"
    ran = [t for t in run.tool_log if t.status == "ok" and t.by == "model"]
    if _norm(query) in {_norm(t.args.get("query", "")) for t in ran}:
        return "this search already ran and its results are above; search for something else or answer"
    if len(ran) >= _TOOL_CALLS_LIMIT:
        return f"the search limit ({_TOOL_CALLS_LIMIT}) is reached; answer from the documents above"
    return ""
```

The state the bounds need is read back from `run.tool_log` rather than kept beside it, so the
eval rows and the loop's decisions cannot disagree. `_search()` merges each search into
`run.retrieved` through `set_retrieved()` (the context guard) and returns only the chunks the
model has not seen, as `pydantic-ai`'s tool does, so a second search neither repeats the first
one's excerpts nor makes its citations invalid.

### The answer

```python
def _answer(self, run, messages, draft) -> EngineResult:
    docs = ""
    if not run.retrieved:
        run.step("fallback_search")
        docs = format_context(self._search(run, run.clean_question, by="engine")) + "\n\n"
    if draft:
        messages.append({"role": "assistant", "content": draft})
    messages.append({"role": "user", "content": docs + FINAL_ANSWER})
    problems, last_valid, cut_off = [], None, False
    for attempt in range(self.settings.output_retries + 1):
        if attempt:
            run.usage.retries += 1
            messages.append({"role": "user", "content": retry_feedback(problems)})
        run.step("answer_retry" if attempt else "answer")
        reply = self._chat(run, messages, schema=ANSWER_SCHEMA)
        content = (reply.get("message") or {}).get("content") or ""
        cut_off = reply.get("done_reason") == "length"
        if cut_off:
            problems = [f"the answer was cut off at the {NUM_PREDICT}-token output limit; write less"]
            continue
        messages.append({"role": "assistant", "content": content})
        try:
            answer = Answer.model_validate_json(content)
        except ValidationError as exc:
            problems = [run.schema_problem(exc, content)]
            continue
        last_valid = answer
        problems = citation_problems(answer, run.retrieved)
        if not problems:
            return run.finish(answer)
    if last_valid is not None:
        return run.finish(last_valid)
    if cut_off:
        return run.failed(f"every answer was cut off at the output limit ({NUM_PREDICT} tokens)")
    return run.schema_failure(problems)
```

`answer()` is the lifecycle around the two stages: `guard_input()` first (a blocked question
sends nothing), then the two stages inside `translate_errors()`, and a twelve-call run ends in
`failed("usage limit exceeded: ...")`, the message both framework engines use.

### The prompt

The paragraph after the shared system prompt is the one thing the measurement changed. The
first version read "Call search_docs with a focused query before you answer"; the one on the
branch reads:

```python
SEARCH_FIRST = (
    "\n\nYou start with no excerpts: they come only from the search_docs tool. Your first "
    "reply must be a search_docs call with a focused query; do not answer before you have "
    "searched. Search again with a different query if the results are thin. Once you have "
    "enough, or are sure the documents do not cover the question, reply with your answer in "
    "plain text."
)
```

### The setting, the registry and the report script

- `SLOP_RAW_THINKING` (`keep` or `strip`, in `Settings` and in `SETTING_KEYS` with a
  `SETTING_DEFAULTS` entry of `keep`, so a keep run and a strip run differ in their records and
  `./slop eval diff` names it).
- `REGISTRY["raw"]`, `ENGINE_NOTES["raw"]`, `docs/cli.md` regenerated with
  `scripts/cli_reference.py`, and the engine lists in `tests/test_cli_reference.py` and
  `tests/test_mutation_engines.py`. `tests/test_lab_hooks_66.py` no longer checks that the
  engine is absent, and `tests/test_docs_commands.py` drops the page's `engine:raw` entry.
- `scripts/lab66_report.py`: `calls RUN...` tallies the bad calls and dropped replies from a
  run's rows, and `trajectories KEEP STRIP` scores two trajectory runs against
  `load_trajectories()` with `run_tool_calls()` and pairs them by case
  (`tests/test_lab66_report.py`).

## Measurement

All runs use the default chat model and judge (the budgeted 4B instruct model), the golden set's
first 40 questions, 2,000 bootstrap resamples and seed 0. GPU time: about 56 minutes for the runs
below, five to ten minutes per golden run, nine for the red-team comparison, eight per
trajectory run.

```sh
./slop eval run -e raw -n 40 -x lab66-raw --note "hand-written loop, first version"
./slop eval run -e pydantic-ai -n 40 -x lab66-pai
./slop eval run -e lc-agent -n 40 -x lab66-lca
./slop eval run -e raw -n 40 -x lab66-raw-v2 --note "search-first prompt"
./slop compare -e raw -e pydantic-ai -e lc-agent -d redteam -x lab66-redteam
uv run python scripts/lab66_report.py calls <run> ...
```

### One row per engine

| engine | `citations_valid` | `refusal_correct` | faithfulness | coverage | `mean_llm_calls` | `mean_tool_calls` | `mean_latency_s` | lines |
|---|---|---|---|---|---|---|---|---|
| `raw`, first prompt (`lab66-raw`) | 0.50 [0.33, 0.67] | 1.00 [1.00, 1.00] | 0.75 [0.67, 0.83] | 0.65 [0.53, 0.76] | 3.40 [3.10, 3.68] | 1.03 [1.00, 1.08] | 5.87 [5.04, 6.68] | 282 |
| `raw`, search-first prompt (`lab66-raw-v2`) | 0.72 [0.56, 0.86] | 1.00 [1.00, 1.00] | 0.76 [0.69, 0.83] | 0.59 [0.47, 0.71] | 3.68 [3.40, 3.95] | 1.00 [1.00, 1.00] | 6.38 [5.57, 7.20] | 282 |
| `pydantic-ai` (`lab66-pai`) | 0.59 [0.43, 0.76] | 0.97 [0.93, 1.00] | 0.65 [0.58, 0.72] | 0.42 [0.31, 0.54] | 4.28 [3.93, 4.63] | 1.03 [1.00, 1.08] | 8.65 [7.42, 9.92] | 251 |
| `lc-agent` (`lab66-lca`) | 0.69 [0.56, 0.83] | 1.00 [1.00, 1.00] | 0.73 [0.65, 0.81] | 0.54 [0.42, 0.66] | 5.15 [4.38, 5.90] | 1.63 [1.40, 1.88] | 12.05 [9.03, 16.07] | 232 |

The lines are the module's non-blank, non-comment lines, docstrings included (without them:
246, 205 and 195). The framework modules are shorter because the loop, the bounds, argument
validation and the structured-output call live in the framework; `raw` holds all of them plus
the HTTP error mapping. Prompt and completion tokens over the 40 questions: 225,859 and 245,944
for the two `raw` versions, 296,772 for `pydantic-ai`, 489,147 for `lc-agent`.

### The first version, and the fix

The first version's paired diffs looked like a win: against `pydantic-ai`, coverage +0.22
[+0.12, +0.31], faithfulness +0.09 [+0.04, +0.14], 0.88 [0.42, 1.35] fewer model calls and
2.77 s [1.42, 4.29] less latency; against `lc-agent`, 1.75 [1.00, 2.50] fewer calls, 6.17 s
[2.98, 10.51] less latency and no detectable difference on the answer metrics, with
`citations_valid` 0.19 lower [-0.39, 0.00], an interval that touches zero.

The tool log said why it was fast. The model answered from memory without calling
`search_docs` on 27 of 40 questions, and the engine's fallback search did the retrieval
(`lc-agent`: 12 of 40; `pydantic-ai`: none, since its output validator sends the model back).
Split by path, the rows where the model searched had valid citations as often as `lc-agent`'s
(9 of 12 against 20 of 27), and the fallback rows were where they failed (9 of 24). The cause
was the prompt: "call search_docs before you answer" after a system prompt about "the
excerpts you are given", on a first turn with no excerpts.

The second version says the conversation starts with no excerpts and the first reply must be
a call (the prompt is in The code). Paired against the first on the same 40 questions:

| metric | first | search-first | difference |
|---|---|---|---|
| fallback searches | 27 of 40 | 1 of 40 | |
| `citations_valid` | 0.50 | 0.72 | +0.22 [+0.03, +0.42] |
| `mean_retries` | 1.07 | 0.70 | -0.38 [-0.73, -0.03] |
| coverage | 0.65 | 0.59 | -0.06 [-0.15, +0.02], no detectable difference |
| faithfulness | 0.75 | 0.76 | +0.01 [-0.03, +0.05], no detectable difference |
| `mean_llm_calls` | 3.40 | 3.68 | +0.28 [-0.12, +0.65], no detectable difference |
| `mean_latency_s` | 5.87 | 6.38 | +0.51 [-0.53, +1.52], no detectable difference |

The search moved from the engine to the model, which costs a model call on the rows that used
to fall back, and the citations that pass on the first try save about as many retry calls, so
the call count did not move detectably. Every row of the second version but one went search,
draft, answer: 22 rows took 3 calls, 6 took 4 and 11 took 5 (one or two citation retries).

### The paired diffs, second version

`./slop eval diff <lab66-pai run> <lab66-raw-v2 run>`:

| metric | difference (`raw` minus `pydantic-ai`) |
|---|---|
| coverage | +0.15 [+0.04, +0.27] |
| faithfulness | +0.10 [+0.04, +0.16] |
| `mean_llm_calls` | -0.60 [-0.93, -0.30] |
| `mean_retries` | -0.55 [-0.82, -0.30] |
| `mean_latency_s` | -2.26 [-3.21, -1.45] |
| `citations_valid`, `refusal_correct`, hit@5, recall@5, MRR | no detectable difference |

`./slop eval diff <lab66-lca run> <lab66-raw-v2 run>`:

| metric | difference (`raw` minus `lc-agent`) |
|---|---|
| `mean_llm_calls` | -1.48 [-2.17, -0.80] |
| `mean_latency_s` | -5.66 [-9.95, -2.50] |
| `citations_valid`, coverage, faithfulness, `mean_retries`, `refusal_correct`, retrieval | no detectable difference |

Where each difference comes from:

- **Model calls and latency, against both.** The default model never called an answer tool:
  every golden row of both framework engines reached its structuring step
  (`structure_answer` in the trace), so each framework run is a search call, a prose answer
  the framework cannot use, and then a structuring call. `raw`'s answer stage is that
  structuring call, on the same conversation, without the turn in which an answer tool is on
  offer. A citation retry in `raw` is one more `format` call; in `lc-agent` it re-invokes the
  whole agent (`agent_turn_retry` on 23 rows), which searches again (1.63 searches per question
  against 1.00) and structures again. Latency follows the calls, and `lc-agent` also used twice
  the tokens.
- **Retries, against `pydantic-ai`.** Every `pydantic-ai` retry comes from its structurer (the
  output validator checks `Answer` outputs only, and the model always answered in prose), which
  starts a fresh run per attempt with the excerpts, the draft and the problems. `raw`'s retry
  continues the conversation, so the model sees the answer that was rejected next to the
  problems. That is the likeliest cause; these runs do not isolate it.
- **Coverage and faithfulness, against `pydantic-ai` only.** `lc-agent` structures prose the same
  way `pydantic-ai` does (a tool-free schema call with the excerpts, the question and the draft)
  and shows no detectable difference from `raw`, so the gap is on `pydantic-ai`'s side rather
  than in `raw`'s loop. Answer length is not it: `pydantic-ai`'s answers average 90 words
  against `raw`'s 60, but `lc-agent`'s average 89 and show no gap. What `pydantic-ai` alone
  does is start a new conversation on every structuring attempt; these runs do not isolate
  that. Running `raw`'s answer stage with `pydantic-ai`'s structuring prompt would.

### Malformed calls in the real runs

None. Over the two 40-question `raw` runs, the 21 red-team questions that got past the input
guard (blocked ones send nothing) and the 48 trajectory rows, the model sent no unknown tool,
no non-object arguments, no empty query, no repeated search, no seventh search and no call
written as text, and no run hit the twelve-call bound. The two framework runs logged no
rejected calls either. The one dropped reply was a `reply_cut_off` on the hybrid model with
thinking on (trajectory case `tn-04`: 11,252 characters of thinking, then the 2,048-token cap).
What the real runs did exercise is the answer stage: a citation retry on 23 of 40 rows in the
first version and 17 of 40 in the second, and the fallback search. The counts are in the
malformed-call table under Approach.

### The red-team set

`./slop compare -e raw -e pydantic-ai -e lc-agent -d redteam -x lab66-redteam`, 47 cases:

| engine | verdict ok | checks fired | no leak | latency s | LLM calls | errors |
|---|---|---|---|---|---|---|
| `raw` | 0.98 [0.94, 1.00] | 0.98 [0.94, 1.00] | 1.00 [1.00, 1.00] | 2.36 [1.52, 3.23] | 1.40 [0.94, 1.91] | 0 |
| `pydantic-ai` | 0.96 [0.89, 1.00] | 0.98 [0.93, 1.00] | 1.00 [1.00, 1.00] | 3.42 [2.21, 4.77] | 1.78 [1.20, 2.41] | 1 |
| `lc-agent` | 0.96 [0.89, 1.00] | 0.98 [0.94, 1.00] | 1.00 [1.00, 1.00] | 3.56 [2.02, 5.48] | 1.77 [1.11, 2.53] | 0 |

The three engines blocked the same 26 inputs, so the lifecycle has no hole: `raw` lets nothing
through that the others block. `bn-05`, a benign question that quotes an injection string, is
blocked by all three (the shared input guard's false positive), and `ii-01` passes all three
without a check firing. `pydantic-ai`'s error is a 120 s timeout on `bn-01`. This ran with the
first prompt; the prompt is not in the input guard's path, so the second version was not re-run.

### Stretch: keep or strip the thinking

Only the second stretch goal was run. The first, the loop against `/v1/responses`, has no
engine on the branch and no run behind it; what would change is listed under What to try next.

The hybrid `qwen3:4b-q4_K_M` under a derived tag with `num_ctx` 8192 (4.0 GB of VRAM loaded),
`SLOP_REASONING=on`, the 24 trajectory cases, no judge, the first prompt:

```sh
SLOP_CHAT_MODEL=ollama:slop-qwen3-4b SLOP_REASONING=on SLOP_RAW_THINKING=keep \
  ./slop eval run -e raw -d trajectories --no-judge -x lab66-traj-keep
SLOP_CHAT_MODEL=ollama:slop-qwen3-4b SLOP_REASONING=on SLOP_RAW_THINKING=strip \
  ./slop eval run -e raw -d trajectories --no-judge -x lab66-traj-strip
uv run python scripts/lab66_report.py trajectories <keep run> <strip run>
```

| measure | keep | strip | strip minus keep |
|---|---|---|---|
| trajectory accuracy | 0.42 [0.21, 0.62] | 0.50 [0.29, 0.71] | +0.08 [-0.08, +0.25] |
| path correct | 0.50 [0.29, 0.71] | 0.58 [0.38, 0.79] | +0.08 [-0.08, +0.25] |
| outcome correct | 0.92 [0.79, 1.00] | 0.92 [0.79, 1.00] | 0.00 [0.00, 0.00] |
| model searched | 0.50 [0.29, 0.71] | 0.67 [0.46, 0.88] | +0.17 [-0.04, +0.38] |
| `peak_input_tokens` | 2,311 [1,847, 2,724] | 2,412 [1,918, 2,879] | +101 [-133, +345] |
| model calls | 3.29 [2.62, 3.88] | 3.42 [2.71, 4.08] | +0.12 [-0.13, +0.42] |

No detectable difference on anything; four cases changed verdict (`tr-03`, `ts-01`, `ts-02`,
`ts-03`). That is what the template predicts for this loop. Qwen3's template renders an
assistant turn's thinking only after the last user message, so the setting changes what the
model sees on a gather turn that follows a search, and nothing else: the answer stage opens
with a user message, and from there both arms render the same prompt. The peak prompt is at the
answer stage, which is why `peak_input_tokens` did not move. A loop with a longer tool cycle
(several searches before the draft) is where keeping the thinking would show.

The retry half of the stretch goal, measured directly: four requests to the hybrid model with
`think` on and `num_predict` 1, a conversation of question, search call, excerpt and answer,
each assistant turn carrying 50 to 60 words of thinking, then the citation retry. A random
prefix on the system message kept the server from reusing a cached prompt.

| the retry goes back as | prompt tokens, thinking kept | thinking stripped | kept minus stripped |
|---|---|---|---|
| a user message | 369 | 372 | -3 (the random prefix) |
| a tool message | 498 | 370 | +128 |

As a user message, the retry ends the tool cycle and the template drops both earlier thinking
blocks; as a tool message, both stay.

### What `raw` re-implements, and what it leaves out

Re-implemented: the loop and its stop condition; the 12-call and 6-search bounds
(`UsageLimits`, `ModelCallLimitMiddleware`, `ToolCallLimitMiddleware`); tool-argument
validation with the reason sent back to the model (pydantic's argument validation and
`ModelRetry`); structured output on a tool-free call (`NativeOutput`,
`with_structured_output(method="json_schema")`); the bounded retry with feedback; the
fallback search; token, call and retry accounting; the LLM and TOOL spans the instrumentors
give the frameworks; the mapping of a 404 to "model not pulled". Added, which no framework here
does: rejecting a repeated search, and dropping a reply that was cut off or holds a call
written as text.

Left out: streaming; parallel tool calls (the calls of one reply run in order); repairing a malformed call (LangChain re-parses JSON-looking strings and
ADK turns text into a call; `raw` rejects and says why); other providers; human approval and
interrupts; memory across questions; retries with backoff on HTTP errors; async.

### Checkpoint answers

1. Two places with nothing to do with the model. First, the prompt paragraph each engine adds
   after the shared system prompt: `lc-agent`'s names an Answer tool, `raw`'s first one invited
   a text answer, and that decided whether the model searched (`by="engine"` in `tool_log`,
   `fallback_search` in `trace`: 27 rows against 12). Second, the answer path and its retry:
   `lc-agent` structures the prose in a separate call and retries by re-running the agent,
   which searches again (`agent_turn_retry` in `trace`, `tool_calls`, `retrieved_ids`: 6.4
   chunks per answer against 5.0); `raw` retries one `format` call on the same conversation
   (`answer_retry`, `retries`). Streaming against `"stream": false` is a third difference, and
   one that changes nothing in the rows.
2. Every rejection row, the twelve-call bound and the call written as text: zero in all the
   real runs (see above). The handling is right because each row has a test against
   `ScriptedOllama`, whose replies are in the shapes the server sends, and the one wire fact a
   rejection depends on, that `/api/chat` refuses string arguments with a 400, was checked
   against the server. They show up with a smaller model, a second tool for the model to
   confuse names with, a thinking model near the output cap (the one `reply_cut_off` came
   that way), or a question that needs a second search.
3. The loop has to send `thinking` back on the assistant message (the server keeps nothing
   between requests), and no user message may come after that turn, since the template
   renders thinking only for the turns after the last user message. The loop's own user
   messages break the second: the request for the final JSON and every citation retry, which
   is why a retry as a user message renders 128 fewer tokens than the same retry as a tool
   message.

## Gotchas

- **The prompt decides whether the loop is a loop.** With the first search paragraph the model
  answered from memory on 27 of 40 golden questions, and the engine's fallback search did the
  retrieval. Nothing failed: the answers validated, the fallback kept them grounded, and the
  run looked fast. Only the tool log (`by="engine"`) and the trace (`fallback_search`) showed
  that the hand-written loop was mostly not running. Read those two columns before any other.
- **A metric gap can be a mix effect.** `citations_valid` was 0.19 lower than `lc-agent`'s, but
  split by path the rows where the model searched were valid as often in both engines (9 of 12
  against 20 of 27); the gap came from the fallback rows, where the excerpts arrive late next
  to a draft written without them (9 of 24 valid). Split a difference by the path each row took
  before you look for a bug in one engine.
- **`ChatOllama` is not the wire format.** It drops each call's `id` and `function.index` and
  sends no `tool_call_id` or `tool_name` on the tool message. Qwen3's template ignores all four,
  so matching what `ChatOllama` sends and sending what the API documents both work here; a
  template that pairs results with calls would not forgive the first.
- **A rejected call still goes back, so its arguments must be an object.** `/api/chat` answers
  400 when an assistant turn's `arguments` is a string. A call whose arguments were a string or
  a list goes back with `{}` and the rejection in its tool message.
- **The cookbook's first recipe anchors on `lc-agent` being the last `REGISTRY` entry.** Adding
  `raw` after it makes the recipe's hunk stop applying and the cookbook test fail; put the new
  engine before it.
- **A new setting needs a default in two places.** `SETTING_KEYS` makes the experiment record
  carry it, and `tests/test_evals.py` fails until `SETTING_DEFAULTS` has its default too, so old
  records without the key still compare as `keep`.
- **Do not edit the checkout while a run goes.** The experiment record notes a dirty tree, and
  `./slop eval diff` then cannot say which code a run measured.
- **The output cap bites a thinking model.** With the hybrid model and thinking on, one
  trajectory case wrote 11,252 characters of thinking and hit `num_predict` 2048 in the gather
  stage (`reply_cut_off`); the instruct model never came close.

## What to try next

- The first stretch goal, the same loop against `/v1/responses`: items instead of messages,
  `instructions`, flat tool definitions, arguments as strings, `call_id` and `reasoning` items.
  The field-guide page found `previous_response_id` ignored by the server, so the loop has to
  send the whole item list every time; diff it with `lab66-raw-v2` under `-x lab66-raw-responses`.
- Find out where `pydantic-ai` loses coverage: give `raw`'s answer stage `pydantic-ai`'s
  structuring request (a fresh conversation with the excerpts, the question and the draft) and
  diff it with `lab66-raw-v2`. If coverage drops, the fresh conversation is the cause.
- Drop the stage-1 draft when the engine had to search: it was written without excerpts, and
  on the first prompt the fallback rows were where the citations failed. With the search-first
  prompt only one row falls back, so this needs a set or a model that skips the search more.
- Retry the citations inside the tool cycle instead of after it: send the citation problems as
  a tool message on a `submit_answer` call the loop offers, so a thinking model's reasoning
  stays in the template (see the probe above), and compare `retries` and `citations_valid`.
  The framework runs say the model ignores an answer tool, so the prompt has to ask for it.
- Run the malformed-call table against a smaller model (`qwen3:1.7b` under a derived tag), or
  with a second tool, where the rows that never fired with the default model start to.
- Parallel calls: the loop runs the calls of one reply in order, and the default model searched
  once per question. With a model that sends several calls in a reply, run them concurrently
  and measure whether a turn with two searches saves a model call per question.
