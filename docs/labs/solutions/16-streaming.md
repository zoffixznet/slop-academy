# Lab 16 solution notes: streaming tokens and events from every framework

Open this only after attempting [the lab](../16-streaming.md).

## Approach

Each engine already had one code path, `answer()`, that ran the framework to completion and
returned a validated `EngineResult`. The lab's hint about "one code path, two views" is the
whole design: the work moves into `stream()`, a generator that yields `("step", name)` and
`("token", text)` as the framework reports them and `("result", EngineResult)` last, and
`answer()` becomes `drain(self.stream(question))`. The eval harness calls `answer()`, so it
measures the streaming path, and the "nothing changed" diff is a real test of the change
rather than of a parallel implementation.

Two things sit between the frameworks and that contract.

The first is that four of the five engines ask the model for JSON. What a reader wants to
see is the `answer` string inside it, not `{"answer": "` and a list of citations. An
`AnswerTap` takes every delta the model emits and gives back the pieces of the answer field
it completed, decoded (so `\"` and `é` and a surrogate pair split across two deltas come
out as the characters they stand for). It decides on the first non-blank character: `{`
(after an optional code fence) means JSON and only the top-level `answer` value comes out;
anything else is prose and passes through. The same tap serves the chain and langgraph
engines (a schema-constrained JSON reply), the ADK engine (JSON by instruction), the
pydantic-ai engine's `final_result` tool arguments and its `NativeOutput` structurer, and
the lc-agent engine's `Answer` tool arguments, and it lets the agents' prose drafts through
untouched.

The second is that PydanticAI and ADK stream only asynchronously, while the engines, the
eval harness and the web job thread are synchronous. `drive()` runs an async iterator in a
single task on a per-thread event loop and hands items to the caller over a one-slot queue.
Per thread and kept open, because HTTP clients pool connections per loop (a loop closed
after every answer, which is what `asyncio.run` did, leaves the next call with dead
connections); a single task, because the frameworks attach and detach OpenTelemetry context
around spans that outlive a yield, and those tokens cannot be reset from another task's
context. The first version advanced the iterator with one `run_until_complete(__anext__())`
per item and ADK logged "Failed to detach context" 296 times for one answer.

Per framework, the native API that gets tokens out:

- chain: LangChain `Runnable.stream()` on `prompt | llm.bind(format=<Answer schema>)`. Not
  on `with_structured_output(include_raw=True)`: that runnable wraps its parser in
  `with_fallbacks`, which has no streaming transform and buffers the whole model output.
  Binding the schema is exactly what `with_structured_output(method="json_schema")` binds;
  the parse (`PydanticOutputParser`) moves to after the stream, still returning a parse
  error as data for the retry loop.
- langgraph: `graph.stream(..., stream_mode=["messages", "updates"])`. `messages` carries
  every token of every node's model call (LangGraph streams them out of the nodes'
  `invoke()` through a callback, so no node changes), tagged with `langgraph_node`, and only
  the `generate` node's tokens are answer text; `updates` carries each node's state change
  as it finishes, which makes a rewrite loop or a generate retry visible live and is where
  the result is picked up.
- pydantic-ai: `agent.run_stream_events()`, which runs the graph to completion (a tool call
  after some text still executes, the output validator still gets its retries), unlike
  `run_stream`, and ends with an `AgentRunResultEvent`. Parts are routed by kind: a text part
  is the draft, a `final_result` tool call carries the Answer as JSON arguments, a search
  call is not answer text. The structurer streams the same way.
- lc-agent: `agent.stream(..., stream_mode=["messages", "values"])` on the `create_agent`
  graph; the last `values` item is what `invoke()` would have returned (`messages` and
  `structured_response`). The prose structuring call streams through the same schema-bound
  path as chain.
- adk: `Runner.run_async(..., run_config=RunConfig(streaming_mode=StreamingMode.SSE))`. The
  runner yields one partial event per model chunk, each carrying that chunk's text, then the
  whole response; function calls arrive whole.

Time-to-first-token is `Usage.first_token_s`, stamped by `RunState.token()` the first time a
token leaves, copied into the eval row, given a `first token s` column in the report and kept
out of the baseline through `COST_KEYS`. The web app's `api_ask` consumes `stream()` through
`services.answer_question(on_event=...)`, emits `token` and `step` job events on the existing
SSE channel, and checks cancellation between tokens, so a cancelled job unwinds the engine's
generator and closes the model request instead of finishing in the background. The page
renders tokens into a draft line of the progress log and starts a new one at each phase.

## The code

The diff is too large for snippets to carry whole (five engines, a new module, the web
layer, the eval report and the tests), so the branch `solutions/lab-16` is kept; what
follows is the shape of each piece, enough to rebuild it.

`src/slop_academy/engines/common.py`, on `RunState`:

```python
def step(self, name: str) -> str:
    self.trace.append(name)
    log_event(log, "engine.step", level=logging.DEBUG, engine=self.engine, step=name)
    return name  # so a stream can `yield "step", run.step(...)` in one line

def token(self, text: str) -> tuple[str, str]:
    """The ("token", text) stream event, stamping the first token's time once per run."""
    if self.usage.first_token_s is None:
        self.usage.first_token_s = round(time.perf_counter() - self.started, 3)
    return "token", text
```

`src/slop_academy/engines/base.py`: `drain()` and the span. `__init_subclass__` wraps both
`answer` and `stream` so whichever is called from outside opens the `engine.answer` span; a
context variable stops `answer()` draining `stream()` from nesting a second one.
The answer cache in front of every engine (`Runtime.answer_cache`) is wrapped the same way,
`_traced_stream(_cached_stream(stream))` next to `_traced(_cached(answer))`, with its own
context variable: whichever view is called from outside asks the cache once, a hit streams as
`("step", "cache_hit")` then the result, and a miss stores the result when the stream ends.

```python
def drain(events: Iterator[tuple[str, Any]]) -> EngineResult:
    result = None
    for event, payload in events:
        if event == "result":
            result = payload
    if result is None:
        raise RuntimeError("the engine's stream ended without a result")
    return result
```

`src/slop_academy/engines/streaming.py`: the tap is a small JSON tokenizer. Outside a
string it tracks depth and whether the next string at depth 1 is a key; inside one it
decodes escapes (holding a `\uXXXX` or a high surrogate until the rest arrives) and emits
only when the open string is the value of the top-level `answer` key; after that string
closes, `done` is set and nothing more comes out.

```python
class AnswerTap:
    def feed(self, delta: str) -> str:
        if not delta or self.done:
            return ""
        if self._mode == "prose":
            return delta
        if self._mode is None:                       # decide on the first non-blank char
            self._held += delta
            mode = _decide(self._held)               # "json" for "{", else "prose"; None: wait
            if mode is None:
                return ""
            self._mode, delta, self._held = mode, self._held, ""
            if mode == "prose":
                return delta
        return self._json(delta)                     # the tokenizer; emits answer characters
```

The structured streamer and the bridge:

```python
def stream_structured(run, runnable, input, schema):
    """Yield the answer text from a format-bound runnable; return (raw, parsed, error)."""
    raw, tap = None, AnswerTap()
    for chunk in runnable.stream(input):
        raw = chunk if raw is None else raw + chunk
        if isinstance(chunk.content, str) and (text := tap.feed(chunk.content)):
            yield run.token(text)
    if raw is None:
        return None, None, OutputParserException("the model returned nothing")
    try:
        return raw, PydanticOutputParser(pydantic_object=schema).invoke(raw), None
    except OutputParserException as exc:
        return raw, None, exc


def drive(events: AsyncIterator[T]) -> Iterator[T]:   # a generic function, T the item type
    loop = event_loop()                       # one per thread, kept open, set as current
    queue: asyncio.Queue[Any] = asyncio.Queue(maxsize=1)
    end = object()

    async def pump() -> None:
        try:
            async for item in events:
                await queue.put(item)
        except asyncio.CancelledError:
            raise
        except BaseException as exc:          # re-raised in the caller, type intact
            await queue.put(_Failure(exc))
            return
        await queue.put(end)

    task = loop.create_task(pump())
    try:
        while True:
            item = loop.run_until_complete(queue.get())
            if item is end:
                return
            if isinstance(item, _Failure):
                raise item.exc
            yield item
    finally:
        if not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                loop.run_until_complete(task)
        if (aclose := getattr(events, "aclose", None)) is not None:
            loop.run_until_complete(aclose())
```

`src/slop_academy/engines/chain.py`: the generation loop, unchanged except for how the
model is called.

```python
self.generate = prompt | llm.bind(format=Answer.model_json_schema())   # json_schema method

def stream(self, question):
    run = RunState(self.name, question, self.rt.guardrails)
    ...
    for attempt in range(self.settings.output_retries + 1):
        yield "step", run.step("generate" if attempt == 0 else "generate_retry")
        raw, parsed, err = yield from stream_structured(
            run, self.generate, {**inputs, "feedback": feedback}, Answer
        )
        run.usage.llm_calls += 1
        run.usage.add_tokens(*usage_from_langchain(raw))
        ...        # the old retry logic, each `return run.finish(...)` now a yield and a return
    yield "result", run.finish(last_valid)  # or schema_failure(problems) with nothing valid

def answer(self, question):
    return drain(self.stream(question))
```

`src/slop_academy/engines/langgraph_rag.py`: nodes untouched; `invoke` becomes `stream`.

```python
def stream(self, question):
    run, tap, result = RunState(self.name, question, self.rt.guardrails), AnswerTap(), None
    with translate_errors(self.settings):
        for mode, data in self._graph.stream(
            GraphState(), config={"recursion_limit": RECURSION_LIMIT},
            context=RunContext(run), stream_mode=["messages", "updates"],
        ):
            if mode == "messages":
                message, metadata = data
                if metadata.get("langgraph_node") != GENERATE:
                    continue                      # grade and rewrite write their own JSON
                if isinstance(message.content, str) and (text := tap.feed(message.content)):
                    yield run.token(text)
                continue
            for node, update in data.items():
                yield "step", node
                if node == GENERATE:
                    tap = AnswerTap()             # a retry writes a fresh answer
                if update and update.get("result") is not None:
                    result = update["result"]
    yield "result", result
```

`src/slop_academy/engines/pydantic_ai.py`: the run as an async generator, driven, with a
`_Parts` router keyed on the part index (a new model response starts again at 0).

```python
async def _events(agent, prompt, **kwargs):
    async with agent.run_stream_events(prompt, **kwargs) as events:
        async for event in events:
            yield event

# in stream(), where answer() called agent.run_sync(...):
parts, result = _Parts(), None
for event in drive(_events(self.agent, run.clean_question, deps=deps, usage=usage, usage_limits=limits)):
    if isinstance(event, FunctionToolCallEvent):
        yield "step", event.part.tool_name
    elif isinstance(event, AgentRunResultEvent):
        result = event.result
    elif text := parts.feed(event):                 # TextPart deltas, final_result args
        yield run.token(text)
# then the old handling of result.usage and result.output; _structure() is a generator
# that drives self.structurer the same way and yields from its NativeOutput text part
```

`src/slop_academy/engines/lc_agent.py`:

```python
taps, result = _TurnTaps(), {}                      # prose content and Answer-tool args
try:
    for mode, data in agent.stream({"messages": messages}, stream_mode=["messages", "values"]):
        if mode == "values":
            result = data
        elif text := taps.feed(data[0]):             # (message, metadata); ToolMessages skipped
            yield run.token(text)
except ModelCallLimitExceededError as exc:           # the call-limit middleware raises mid-stream
    yield "result", run.failed(f"usage limit exceeded: {exc}")
    return
```

`_TurnTaps.feed` keys fresh taps on `message.id` (every chunk of one model response shares
it), reads `tool_call_chunks` from an `AIMessageChunk` and `tool_calls` from a whole
`AIMessage` (a model that did not stream), and feeds the arguments only when the tool is
`Answer`. `_structure_prose` becomes a generator over `stream_structured(run,
self.model.bind(format=Answer.model_json_schema()), prompt, Answer)`.

`src/slop_academy/engines/adk/engine.py` and `agent.py`:

```python
async def _events(self, question):
    session = await self.session_service.create_session(app_name=APP_NAME, user_id="study")
    message = types.Content(role="user", parts=[types.Part(text=question)])
    async for event in self.runner.run_async(
        user_id="study", session_id=session.id, new_message=message,
        run_config=RunConfig(max_llm_calls=_REQUEST_LIMIT, streaming_mode=StreamingMode.SSE),
    ):
        yield event

def stream(self, question):
    self.begin(question)
    self.answering, tap = True, AnswerTap()
    try:
        with translate_errors(self.settings):
            try:
                for event in drive(self._events(checks.redact_pii(question)[0])):
                    if event.partial:
                        for part in (event.content.parts if event.content else None) or []:
                            if part.text and not part.thought and (text := tap.feed(part.text)):
                                yield self.run.token(text)
                        continue
                    tap = AnswerTap()               # a whole event ends the model turn
                    for call in event.get_function_calls():
                        yield "step", call.name or "tool"
            except LlmCallsLimitExceededError as exc:   # re-raised by drive(), type intact
                self.final = self.run.failed(f"usage limit exceeded: {exc}")
    finally:
        self.answering = False                      # also when the consumer closes early
    yield "result", self.final

# agent.py, first lines of after_model_callback: the hook fires per partial chunk in SSE mode
if llm_response.partial:
    return None
```

`src/slop_academy/services.py`: `answer_question(..., on_event=None)`; with a hook it
iterates `stream()`, calls `on_event(event, payload)` for everything but the result, and
returns `drain()` of the same events. `src/slop_academy/web/app.py`, in `api_ask`'s job:

```python
def forward(event, payload):
    job.check_cancelled()          # raising here unwinds the engine's stream
    if event == "token":
        job.emit("token", text=payload)
    elif event == "step":
        job.emit("step", step=payload)

return services.answer_question(settings, body.engine, question, body.top_k, on_event=forward)
```

`src/slop_academy/web/static/app.js`: `"token"` and `"step"` join `follow()`'s event list;
`progressView` keeps a `draft` list item that `token` events append to and that any `step`
or `engine.step` resets, so a retry's second draft gets its own line. `describe()` ignores
`step` (the log already shows `engine.step`).

`src/slop_academy/evals/runner.py` and `report.py`: `first_token_s` on the row;
`mean_first_token_s` in `aggregate()` over the cases that streamed a token (a blocked
question has none, a run from before streaming has none at all, and the column reads `-`);
`("mean_first_token_s", "first token s", "down")` in `COST_COLUMNS`, the key in `COST_KEYS`
and in `diff_results`' fixed key set.

Tests (`tests/test_streaming.py`): the tap over the same document split every 1, 2, 3, 5, 7,
11 and 1000 characters (escapes, a surrogate pair, a quote containing `"answer":`, key order,
a code fence, prose); the bridge's early close, error propagation and a `ContextVar` reset
across a yield (the regression that the one-task design fixes); each engine's stream with
its scripted fake (tokens before the result, the first token stamped, the same status,
answer, call count and trace as `answer()`, a retry streaming a second draft, the grader's
JSON never leaking); the services hook; `token` events before `status` on the SSE channel
and a cancel that stops a slow stream; the report column and the diff row. The scripted
PydanticAI `FunctionModel`s gained a `stream_function` (`fakes.streamed`) because every run
now streams, `FakeStructuredChat` a `_stream`, and `ScriptedAdkModel` a partials mode.
`tests/test_lab_hooks_27_30.py` gained a streamed cache test: a miss streams tokens and is
stored, the paraphrase streams as a hit without running the engine, and the cache sees one
lookup per question. The engine walkthroughs under `docs/field-guide/walkthroughs/` follow the
new span shapes (the parse is a sibling `PydanticOutputParser` span after the model call
rather than a `RunnableWithFallbacks` child) and the new entry points, the framework
comparison's Streaming row says what each engine now streams, and the tool-schema exercise
patch (`scripts/exercises/08-tool-schema.patch`) is regenerated against the new imports.

## Measurement

Two questions: did routing every answer through `stream()` change what the engines do (it
should not), and how early does the first answer character arrive.

The paired diffs, 20 golden cases per engine, `stream-off` recorded from the unchanged code
and `stream-on` from the branch, each pair over the same 20 case ids:

```sh
./slop eval run -e <engine> -n 20 -x lab16-<engine>-stream-off --note "answer() before streaming"
# wire stream(), make answer() drain it, then:
./slop eval run -e <engine> -n 20 -x lab16-<engine>-stream-on --note "answer() drains stream()"
./slop eval list
./slop eval diff <stream-off run> <stream-on run>
```

`B minus A` with the diff's paired 95% intervals:

| engine | coverage | faithfulness | citations_valid | mean_llm_calls | mean_latency_s |
|---|---|---|---|---|---|
| chain | -0.04 [-0.12, 0.04] | -0.04 [-0.08, 0.00] | +0.05 [-0.11, 0.21] | -0.15 [-0.30, 0.00] | **-0.61 [-1.03, -0.22]** |
| langgraph | +0.07 [-0.02, 0.18] | +0.01 [-0.05, 0.09] | +0.10 [-0.05, 0.30] | +0.20 [-0.40, 0.85] | -0.11 [-1.63, 1.46] |
| pydantic-ai | -0.03 [-0.14, 0.07] | +0.03 [-0.04, 0.09] | +0.05 [-0.25, 0.35] | 0.00 [-0.50, 0.50] | -0.57 [-1.93, 0.84] |
| adk | +0.04 [-0.05, 0.16] | -0.03 [-0.07, 0.00] | -0.05 [-0.16, 0.00] | 0.00 [-0.20, 0.20] | -0.11 [-0.46, 0.20] |
| lc-agent | +0.07 [-0.07, 0.20] | +0.07 [0.00, 0.13] | -0.20 [-0.40, 0.00] | +0.90 [-0.20, 2.00] | +4.28 [-1.01, 12.43] |

Every cell reads "no detectable difference" except chain's latency. The rows not shown
agree: `schema_valid` and `not_blocked` are 1.00 on both sides everywhere, retrieval
(`hit@5`, `recall@5`, `mrr`) is identical for the three engines that retrieve before the
model and within +0.05 [0.00, 0.15] for pydantic-ai, whose agent writes its own queries,
and `refusal_correct` moved only for lc-agent (-0.05, one case, below). `mean_retries`
follows `mean_llm_calls`.

Two rows need a closer look.

- chain, 0.61 s faster. Streaming adds no model work, and the chain makes the same request
  it made before (`with_structured_output(method="json_schema")` binds the same `format`).
  The 17 cases that made the same number of calls on both sides were 0.40 s faster on
  average, and the stream-on run produced 10% fewer output tokens in total (9,844 against
  10,960) at temperature 0.1; three cases also skipped a citation retry. Shorter answers
  explain the gap; nothing in the code does, so read it as run-to-run variation that
  happened to clear the interval, not as a speedup.
- lc-agent, the widest swings (+4.28 s latency, +0.90 calls, citations -0.20 with an upper
  bound of exactly zero, and the one `refusal_correct` flip: lg-05 refused on the stream-on
  side). To see how much of that the agent does on its own, both sides were run a second
  time (`lab16-lc-agent-stream-off-r2` from the unchanged code, `lab16-lc-agent-stream-on-r2`
  from the branch) and diffed:

  | pair | citations_valid | faithfulness | mean_llm_calls | mean_latency_s |
  |---|---|---|---|---|
  | off vs off-r2 (same code) | **-0.25 [-0.45, -0.10]** | **+0.10 [0.01, 0.20]** | **+1.60 [0.50, 2.65]** | **+3.77 [0.68, 6.70]** |
  | on vs on-r2 (same code) | +0.05 [-0.15, 0.25] | +0.04 [-0.06, 0.14] | +0.60 [-0.90, 2.15] | +1.33 [-8.39, 8.48] |
  | off-r2 vs on-r2 | +0.10 [-0.15, 0.35] | 0.00 [-0.12, 0.13] | -0.10 [-1.55, 1.45] | +1.84 [-2.40, 6.63] |

  The same code against itself "got worse" on four metrics, by more than the stream-off to
  stream-on diff did; the first stream-off run was simply a good one (fewer agent turns,
  fewer citation retries). lg-05 answered on the stream-on rerun. The second pair reads
  "no detectable difference" everywhere. So the lc-agent row is the agent's own
  turn-to-turn variation, and a paired interval over 20 cases from one run per side
  understates it: the interval covers which cases were drawn, not how the next run of the
  same cases will go. For an agent that decides how many turns to take, compare against a
  second baseline run before believing a difference. The rerun's first token was 0.99 s
  against 0.81 s (+0.17 [0.08, 0.28]), the same kind of drift, on the same code.

Time to first token, from the stream-on reports (the diff's `mean_first_token_s` row reads
"not comparable (no shared cases)", which is correct: the stream-off rows have no first
token). Means over the 20 cases with the 95% intervals the stream-on reports record
(`mean_first_token_s` and `mean_latency_s` in each run's `report.json`); "head start" is
latency minus first token per case, the time a reader is already reading, with its own
percentile-bootstrap interval:

| engine | first token s | latency s | head start s | median first token / latency |
|---|---|---|---|---|
| chain | 1.14 [0.91, 1.39] | 4.79 [3.93, 5.68] | 3.65 [2.75, 4.56] | 0.26 |
| langgraph | 7.04 [5.34, 8.77] | 9.54 [7.80, 11.40] | 2.50 [2.01, 3.04] | 0.72 |
| pydantic-ai | 0.72 [0.56, 0.85] | 9.02 [7.41, 10.74] | 8.30 [6.72, 10.04] | 0.08 |
| adk | 0.69 [0.67, 0.71] | 3.17 [2.66, 3.65] | 2.48 [1.98, 2.99] | 0.23 |
| lc-agent | 0.81 [0.66, 0.95] | 11.25 [6.37, 19.28] | 10.44 [5.70, 18.56] | 0.10 |

What the first token measures differs by engine, and that is the finding.

- chain: prompt processing. The first answer character cannot leave before the model has
  read the excerpts; the rest is generation. The chain averages about two calls because the
  first draft's citations often fail the check, so the first token shows the first draft
  under a second and a half in and the answer that counts arrives with the retry.
- langgraph: the grading call runs first and its JSON is filtered out, so the first answer
  token arrives three quarters of the way through. Streaming helps this engine least; the
  `updates` steps (`grade`, `rewrite`, `generate`) are what fill those seven seconds.
- pydantic-ai and lc-agent: the agents show their drafts within a second (the model writes
  prose before or instead of its first search) and then spend most of their latency on the
  search round trip and the structuring call, whose JSON streams as a second draft. A
  reader has something for over eight seconds before the validated answer lands.
- adk: the tightest interval, because its run state starts at the workflow's first node,
  after the runner's own setup, and its first node is the generation.

The browser half of the criterion is covered by the web tests (`token` events reach
`sse_events()` before `status`, a cancel stops a slow stream) and by asking a question in
`./slop serve`: the draft line fills token by token in the progress view and the final
answer replaces it.

## Gotchas

- `with_structured_output(include_raw=True)` does not stream. Its parser is a
  `RunnablePassthrough.assign(...).with_fallbacks(...)`, and `RunnableWithFallbacks` has
  `stream` but no `transform`, so the default transform collects every input chunk before
  calling it. `.stream()` on the chain's old runnable returned the whole output in one
  piece. Bind the schema (`llm.bind(format=...)`) and parse afterwards.
- Driving an async generator from sync code one `__anext__()` at a time breaks tracing.
  Each `run_until_complete` wraps the coroutine in a new task with its own context copy;
  ADK opens a `call_llm` span before yielding and ends it after, and the OpenTelemetry
  token from the first task cannot be reset in the second ("was created in a different
  Context", logged as "Failed to detach context", 296 times for one answer). One pump task
  and a queue fixes it; the regression test resets a `ContextVar` across a yield.
- Keep the event loop. `asyncio.run` per answer closes the loop; pooled HTTP connections
  belong to the loop that opened them. One loop per thread, installed as the current loop,
  is also what PydanticAI's `run_sync` would pick up, so nothing ends up with two.
- ADK's `after_model_callback` fires for every partial chunk in SSE mode. Without the
  `partial` check it counted a hundred LLM calls per answer and ran the canary check on
  one-word fragments.
- `FunctionModel` refuses streamed requests without a `stream_function`, and once an event
  handler is attached PydanticAI streams every model request, so every scripted model in
  the tests needed one. The adapter replays the scripted parts as deltas, splitting tool
  arguments in two, which is also what caught the part router treating a delta's
  `tool_name_delta` as a whole name.
- The agents' prose is streamed before the citation check and the output guard run. That is
  what streaming means: the draft can be refused or refined later, and the page replaces
  it with the final answer, but a reader watching the draft sees text the guards have not
  passed. The final `("result", ...)` is the only thing to trust.
- LangGraph's `messages` mode streams every node's model call, so the grader's
  `{"relevant_ids": [...]}` and the rewrite query arrive as tokens too; filter on
  `metadata["langgraph_node"]`.
- A wrapper around `answer()` is no longer the one place every run passes through. The answer
  cache was installed on `answer()` only, so the web app, which now calls `stream()`, would
  have skipped it silently; the eval harness, which calls `answer()`, would have hidden that.
  Anything that has to see every run (span, cache, rate limit) goes on both views, with a
  guard so `answer()` draining `stream()` does not apply it twice.
- The job queue's `_short()` cuts strings at 160 characters; tokens are short, but emit a
  whole draft once and it is silently truncated. Emit tokens.
- Ollama streams a tool call as one chunk at the end of the response, so for the agents'
  `final_result` / `Answer` tool path the first token arrives when the call is complete; the
  prose path is where streaming shows.

## What to try next

- Stream the `langgraph` grader's verdicts too (`custom` mode with `get_stream_writer`,
  "kept 3 of 5") and show the rewrite loop as it happens, the lab's stretch goal; the
  `updates` half is already on the connection.
- A streaming flag on `./slop ask` over the same `stream()`, printing tokens and steps to the
  terminal, so the CLI and the web app share one streaming path.
- Measure the draft's fate: how often the agents' streamed prose differs materially from
  the structured answer that replaces it, which is the honest cost of showing a draft early.
- Token-level cancellation for the eval harness (a per-case timeout that closes the stream
  instead of waiting for the model to finish), now that every engine can be unwound.

## Changelog

- 2026-10-22: the first-token and latency intervals in the time-to-first-token table are the
  ones the stream-on runs' reports record (`mean_first_token_s`, `mean_latency_s`); they had
  been bootstrapped separately and differed from the reports in the second decimal. The
  means were already the reports'.
