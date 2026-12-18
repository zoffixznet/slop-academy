# Lab 18 solution notes: async, rate limits, retries, timeouts and cost

Open this only after attempting [the lab](../18-production-concerns.md).

## Approach

The lab names five concerns; four of them are one change in one place. Every model object
is built by the three factories in `src/slop_academy/llm.py`, and two of the three
frameworks let you hand their HTTP client a transport. So the retry policy and the rate
limiter live in an `httpx` transport (`src/slop_academy/resilience.py`) that the factories
install: LangChain's `ChatOllama` gets one for its sync client and one for its async client,
PydanticAI's OpenAI-compatible client gets the async one, and because the judge is built by
the same `pydantic_ai_model()` factory it is covered without a line of judge code changing.
LiteLLM (the ADK path) keeps a cache of its own clients, so it gets the same retry count the
way it wants it, as `num_retries`.

What is retried is deliberately narrow: a connection failure, a connect timeout, a connection
dropped before any response line arrived, and HTTP 429 or 5xx. Each of those means the server
never processed the request, so a second try is safe. A read timeout is not retried: the
server took the request and is slow, and another attempt only multiplies the wait that
`llm_timeout_s` already bounds. No other 4xx is retried, and nothing above the transport is:
a validation failure stays the engines' own `output_retries`. Attempts are bounded
(`SLOP_LLM_RETRIES`, default 3) and the waits are short (0.5 s doubling, halved at random,
capped at 8 s), so a dead server costs under four seconds of waiting before the same
one-line `OllamaUnavailable` the user saw before. A server that answers 503 on every attempt
ends in a new `LLMServerError` ("the model server answered HTTP 503 on every one of 4
attempts"), exit code 6, one line.

The rate limiter is a token bucket per `provider:model` in the same transport, keyed by the
spec string so every client of one model in the process shares it. Its capacity is one
token: with `SLOP_LLM_RPM=15` requests go out evenly four seconds apart, which is what a
provider measuring a sliding minute actually accepts; a bucket that allowed a burst of 15 and
then refilled would be over the limit by the second minute. It is off by default (0), because
against a local server it is only a concurrency guard; the run that needs it is lab 17's cloud
run, where the 429s are.

Counting the retries on `Usage` needs the transport to find the run it is working for. A
`contextvars.ContextVar` does that: the engine wrapper in `engines/base.py` starts a counter
before `answer()` runs, the transport bumps whatever counter is current, and the wrapper
copies the total onto `usage.transport_retries` after. Context variables are copied into
worker threads (`asyncio.to_thread`, LangChain's executor) and into the task that
`asyncio.run()` creates, so the count lands on the right run from every framework's call
path.

Cost is `tokens x price`. `SLOP_LLM_PRICES` is a JSON object of dollars per million input and
output tokens keyed by `provider:model`, with `provider:*` as a fallback so one line covers
every Ollama tag. `usage.cost_usd` is computed by the same engine wrapper, and it is `None`
(rendered `-`) whenever either token count is missing: an engine that does not report tokens
has an unknown cost, not a free one. The default table prices `ollama:*` at zero, which is
what the meter says; the measurement below uses an electricity estimate instead, to see the
column do something. The eval report gains a `cost $` column with its interval, a
`Total cost` line, and `mean_transport_retries`; both join the diff and the web usage panel.

The current code has a committed price table to read instead of a setting:
`evals/prices.yaml`, loaded by `load_prices()` in `src/slop_academy/evals/prices.py`, whose
`PriceTable.price_for()` has the same `provider:*` fallback and returns `None` for a model it
does not know. Price runs from that table and keep `SLOP_LLM_PRICES` as an override (the
electricity estimate below is one).

Async is the one concern that is not a transport change. `Engine.aanswer()` is new: the base
class runs `answer()` on a worker thread, so a caller with an event loop is never blocked and
every engine has an async path for free. Two engines do better. The `chain` engine's run is
written once as a generator that yields each runnable with its inputs and receives the output,
so `answer()` drives it with `invoke` and `aanswer()` with `ainvoke` from one body. The ADK
engine's `aanswer()` awaits the runner directly, which is the lab's point: `asyncio.run()`
raises inside a running loop, so the sync `answer()` that wraps it cannot be called from one
(the test proves it). The web app's single worker stays as it is: it exists for the VRAM
budget, and `aanswer()` does not change how many models are resident.

Timeouts needed no new code. `llm_timeout_s` still reaches every framework through the
factories; the only decision was the one above, that a read timeout is not retried.

## The code

`src/slop_academy/resilience.py`, the policy and the transport (the async class is the same
with `await`):

```python
RETRY_STATUSES = frozenset({429, 500, 502, 503, 504})
RETRY_EXCEPTIONS = (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout,
                    httpx.RemoteProtocolError, httpx.ReadError, httpx.WriteError)

@dataclass(frozen=True)
class RetryPolicy:
    retries: int = 3
    backoff_s: float = 0.5
    max_backoff_s: float = 8.0
    jitter: bool = True

    def delay(self, retry, retry_after=None):
        wait = min(self.backoff_s * 2**retry, self.max_backoff_s)
        if self.jitter:
            wait = random.uniform(wait / 2, wait)
        if retry_after:
            with contextlib.suppress(ValueError):
                wait = min(max(float(retry_after), wait), self.max_backoff_s)
        return wait


class RetryingTransport(httpx.BaseTransport):
    def __init__(self, policy, bucket=None, inner=None, sleep=time.sleep):
        self.policy, self.bucket, self.sleep = policy, bucket, sleep
        self.inner = inner or httpx.HTTPTransport()  # tests pass an httpx.MockTransport

    def handle_request(self, request):
        for retry in range(self.policy.retries + 1):
            if self.bucket is not None:
                wait = self.bucket.reserve()
                if wait > 0:
                    self.sleep(wait)
            try:
                response = self.inner.handle_request(request)
            except RETRY_EXCEPTIONS as exc:
                plan = _retry_wait(self.policy, retry, exc, None)
                if plan is None:
                    raise
            else:
                plan = _retry_wait(self.policy, retry, None, response)
                if plan is None:
                    return response  # success, a 4xx, or the last attempt's 5xx
                response.close()
            wait, reason = plan
            note_retry(reason, wait, retry + 1, self.policy.retries)  # bumps the run's counter
            self.sleep(wait)
```

The bucket, and the registry that makes it one per model:

```python
class TokenBucket:
    def __init__(self, rpm, capacity=1, clock=time.monotonic):
        self.rpm, self.rate, self.capacity = rpm, rpm / 60.0, capacity
        self.tokens, self.clock, self.updated = float(capacity), clock, clock()
        self._lock = threading.Lock()

    def reserve(self):
        """Take a token; return how long to wait before using it (callers sleep outside the
        lock, so under contention they queue in order)."""
        with self._lock:
            now = self.clock()
            self.tokens = min(self.capacity, self.tokens + (now - self.updated) * self.rate)
            self.updated = now
            self.tokens -= 1
            return 0.0 if self.tokens >= 0 else -self.tokens / self.rate

def bucket_for(key, rpm):
    if rpm <= 0:
        return None
    with _buckets_lock:
        bucket = _buckets.get(key)
        if bucket is None or bucket.rpm != rpm:
            bucket = _buckets[key] = TokenBucket(rpm)
        return bucket
```

The counter is two functions around a `ContextVar[list[int] | None]`: `count_retries()`
sets a fresh `[0]` and returns it, `note_retry()` increments whatever is current and logs an
`llm.retry` event with the reason, the wait and the attempt number.

`src/slop_academy/llm.py`, the three factories:

```python
# LangChain: ChatOllama builds an ollama.Client and an ollama.AsyncClient; each takes
# httpx kwargs, and the transports differ, so they go in the per-client dicts.
return ChatOllama(..., client_kwargs={"timeout": settings.llm_timeout_s},
    sync_client_kwargs={"transport": retrying_transport(settings, str(spec))},
    async_client_kwargs={"transport": retrying_async_transport(settings, str(spec))})

# PydanticAI: the OpenAI client takes an httpx.AsyncClient. pydantic_ai_model() already sets
# the SDK's max_retries to 0 (its default is 2); keep it at 0, or the two layers multiply.
http_client = httpx.AsyncClient(transport=retrying_async_transport(settings, str(spec)),
                                timeout=settings.llm_timeout_s)
provider = OllamaProvider(openai_client=AsyncOpenAI(
    base_url=settings.ollama_base_url.rstrip("/") + "/v1",
    api_key=os.environ.get("OLLAMA_API_KEY") or "api-key-not-set",
    http_client=http_client, max_retries=0))

# ADK: LiteLlm forwards unknown kwargs to litellm.acompletion, which has its own retry loop.
return LiteLlm(model=f"ollama_chat/{tag}", ..., num_retries=settings.llm_retries)
```

and in `classify_error()`, after the existing timeout, missing-model and connection checks:

```python
code = getattr(e, "status_code", None)  # ollama.ResponseError, openai.APIStatusError, litellm
if isinstance(code, int) and code in RETRY_STATUSES:
    tries = settings.llm_retries
    return LLMServerError(f"the model server answered HTTP {code}"
                          + (f" on every one of {tries + 1} attempts" if tries else ""),
                          hint=None if tries else "set SLOP_LLM_RETRIES to retry transient failures")
```

`src/slop_academy/config.py`, four settings (all added to `SETTING_KEYS` in
`src/slop_academy/evals/experiments.py`, so `./slop eval diff` lists them when they differ):

```python
llm_retries: int = 3
llm_retry_backoff_s: float = 0.5
llm_rpm: float = 0.0  # requests per minute per provider:model; 0 is off
llm_prices: dict[str, tuple[float, float]] = Field(default_factory=lambda: {"ollama:*": (0.0, 0.0)})
```

One consequence for `effective_settings()`: a tuple comes back from `experiment.json` as a
list, so the function now round-trips its values through `json` before returning them, and a
fresh record compares equal to a stored one.

`src/slop_academy/cost.py` and the two fields on `Usage`:

```python
def price_for(model, prices):
    entry = prices.get(model) or prices.get(f"{model.split(':', 1)[0]}:*")
    return (float(entry[0]), float(entry[1])) if entry and len(entry) == 2 else None

def token_cost(input_tokens, output_tokens, price):
    if price is None or input_tokens is None or output_tokens is None:
        return None
    return round((input_tokens * price[0] + output_tokens * price[1]) / 1_000_000, 8)

class Usage(BaseModel):
    ...
    transport_retries: int = 0
    cost_usd: float | None = None
```

`src/slop_academy/engines/base.py`, the wrapper every engine's `answer()` (and now
`aanswer()`) already ran through for tracing:

```python
def _traced(answer):
    @functools.wraps(answer)
    def wrapper(self, question):
        with _span(self, question) as span:
            trace_id = tracing.current_trace_id()
            retries = count_retries()
            return _finish(self, span, trace_id, answer(self, question), retries)
    return wrapper

def _finish(engine, span, trace_id, result, retries):
    result.usage.transport_retries = retries[0]
    result.usage.cost_usd = run_cost(result.usage, engine.settings)
    tracing.set_attributes(span, ..., transport_retries=..., cost_usd=...)
    ...

class Engine(ABC):
    async def aanswer(self, question):
        return await asyncio.to_thread(self.answer, question)  # the default: never block the loop
```

The current `_traced` also records `result.model` (the model that answered) and runs inside
`_cached`, the answer-cache wrapper. A cache hit comes back with a fresh `Usage`, so it carries
no retries and no cost, which is right: nothing was sent.

`src/slop_academy/engines/chain.py`, one body for both call styles:

```python
def answer(self, question):
    steps = self._steps(question)
    with translate_errors(self.settings):
        try:
            runnable, inputs, config = next(steps)
            while True:
                runnable, inputs, config = steps.send(runnable.invoke(inputs, config))
        except StopIteration as done:
            return done.value

async def aanswer(self, question):
    ...  # identical, with `await runnable.ainvoke(inputs, config)`

def _steps(self, question):
    run = RunState(self.name, question, self.rt.guardrails)
    ...
    # the run rides in the config, so tracers record the question, not the whole RunState
    prepared = yield self.prepare, {"question": run.clean_question}, {"configurable": {"run": run}}
    ...
    for attempt in range(self.settings.output_retries + 1):
        out = yield self.generate, {**inputs, "feedback": feedback}, None
        ...  # the old loop body, unchanged
```

`src/slop_academy/engines/adk/engine.py`:

```python
def answer(self, question):
    self._start(question)
    with translate_errors(self.settings):
        asyncio.run(self._drive(question))
    return self._finished()

async def aanswer(self, question):
    self._start(question)
    with translate_errors(self.settings):
        await self._drive(question)  # awaited, not wrapped
    return self._finished()
```

The eval side: `_summary_row()` copies `transport_retries` and `cost_usd` onto each case
row; `aggregate()` adds `mean_transport_retries`, a `mean_cost_usd` over the cases that
have a cost (absent, not zero, when none do) and `total_cost_usd`; `COST_COLUMNS` in
`report.py` gains `("mean_cost_usd", "cost $", "down")`, both keys join `COST_KEYS` (kept
out of the baseline, like latency) and the diff's metric list, and cost cells print with six
decimals because a cheap model's per-question cost is a fraction of a cent. The `usage`
macro in `web/templates/macros.html` shows both.

`scripts/flaky_proxy.py` is the failure injector: a threaded `http.server` that forwards
each request to Ollama with `httpx` and re-chunks the streamed body back, and on a seeded coin
flip answers a model call (`/api/chat`, `/api/generate`, `/v1/chat/completions`) with a 503
instead (`--mode drop` closes the connection without a response; `--delay S` sleeps before
forwarding, which past `SLOP_LLM_TIMEOUT_S` is the timeout path). Embeddings and health checks
pass through unless `--all-paths`. It prints what it forwarded and what it failed on exit.

Tests: `tests/test_resilience.py` drives the sync and async transports with an
`httpx.MockTransport` that scripts status codes and exceptions (5xx retried with the expected
waits and counted; `ConnectError` gives up after the last attempt and the final 503 is handed
back; 400 and `ReadTimeout` are never retried; `Retry-After` honoured up to the cap), checks
the bucket's spacing with a fake clock and that it is shared per model, asserts the factories
install the transports with the OpenAI client's own retries off and that a 503 maps to one
line, prices a run from the table and leaves it unknown without tokens, and runs the chain
engine with a fake that reports a retry to see it on `usage`. `test_engine_chain.py` and
`test_engine_adk.py` await `aanswer()` with the same fakes `answer()` uses, and the ADK test
shows `answer()` raising inside a running loop. `test_evals.py` covers the new aggregate
keys, the report columns and the diff rows.

## Measurement

Both arms run through the proxy, so the only difference between them is the setting the
diff lists at the end (`llm_retries: 0 -> 3`). The price table is an electricity estimate
rather than the default zero, so the cost column has something to show: a 300 W card
generating about 150 tokens a second spends about 0.55 kWh per million output tokens, a dime
at household rates, and processes prompts some forty times faster, so about $0.003 per
million input tokens.

```sh
python scripts/flaky_proxy.py --port 11435 --fail-rate 0.25 --seed 18    # in another shell
export SLOP_OLLAMA_BASE_URL=http://127.0.0.1:11435
export SLOP_LLM_PRICES='{"ollama:*": [0.003, 0.10]}'
SLOP_LLM_RETRIES=0 ./slop eval run -e chain -n 20 -x lab18-flaky-before --note "no transport retries"
./slop eval run -e chain -n 20 -x lab18-flaky-after --note "3 retries with backoff, cost column"
./slop eval diff <flaky-before run> <flaky-after run>
```

The proxy served 172 requests over the two runs and failed 30 of the roughly 130 model
calls among them (23%; the 40 embedding calls pass through). `chain` on the first 20 golden
cases, B minus A, paired over the cases both runs scored (10 or 11 of the 20 for the quality
rows, since nine of A's cases never produced an answer):

| metric | retries 0 | retries 3 | difference |
|---|---|---|---|
| errored | 9 | 0 | |
| judge errors | 3 | 1 | |
| schema ok | 0.55 | 1.00 | +0.45 [+0.25, +0.65], B better |
| citations ok | 0.70 | 0.60 | -0.10 [-0.30, +0.00], no detectable difference |
| faithful | 0.67 | 0.67 | +0.00 [+0.00, +0.00], no detectable difference |
| coverage | 0.49 | 0.43 | -0.06 [-0.17, +0.00], no detectable difference |
| hit@5 | 0.55 | 0.55 | +0.00 [+0.00, +0.00], no detectable difference |
| MRR | 0.44 | 0.44 | +0.00 [+0.00, +0.00], no detectable difference |
| latency s | 4.34 | 5.12 | +0.77 [+0.16, +1.55], B worse |
| LLM calls | 1.64 | 1.82 | +0.18 [+0.00, +0.55], no detectable difference |
| transport retries | 0.00 | 0.45 | +0.45 [+0.09, +0.91] |

This is the diff the lab asks for. `errored` goes from 9 to 0; the "Status changes" table
lists the nine cases that were `crashed` in A (`lc-01`, `lc-02`, `lc-07`, `lc-08`, `lg-02`,
`lg-04`, `lg-08`, `pai-03`, `pai-04`), each with A's one-line error ("the model server
answered HTTP 503 (set SLOP_LLM_RETRIES to retry transient failures)"), as `answered` in B;
the `schema ok` row is the same nine cases, because a crashed case counts as a failed schema
check rather than dropping out of the mean. Every quality row over the shared cases reads "no
detectable difference" (one citation check flipped against B on `lc-06` and one coverage
score dropped on `pai-02`, which is the generation varying between two runs). The latency row
is the price: B is 0.77 s a question slower, and the nine retries account for it. Each waited
between 0.25 and 2 s (0.5 s doubling, halved at random) and then repeated the request, spread
over 20 cases that is 0.3 to 0.9 s a question from the waits alone, and the retried calls
also re-sent their prompts. Seven cases retried once or twice (`lg-04` and `pai-01` twice);
every retry succeeded. The one judge error left in B was a judge call that met four 503s in
a row, which at a 25% failure rate happens on 0.4% of calls: the bound did its job and the
case is scored by the other evaluators.

The control is the same 20 cases without a proxy: lab 16's `chain` run on the first 20
golden cases (`20261021-191931-chain-golden`, experiment `lab16-chain-stream-off`;
`./slop eval diff <that run> <flaky-after run>`), which pairs on all 20:

| metric | no proxy | proxy, retries 3 | difference |
|---|---|---|---|
| citations ok | 0.53 | 0.42 | -0.11 [-0.26, +0.00], no detectable difference |
| coverage | 0.58 | 0.60 | +0.02 [-0.12, +0.17], no detectable difference |
| faithful | 0.78 | 0.74 | -0.04 [-0.08, +0.00], no detectable difference |
| hit@5 | 0.65 | 0.65 | +0.00 [+0.00, +0.00], no detectable difference |
| MRR | 0.42 | 0.42 | +0.00 [+0.00, +0.00], no detectable difference |
| latency s | 5.40 | 5.66 | +0.27 [-0.50, +1.17], no detectable difference |
| LLM calls | 2.10 | 2.20 | +0.10 [-0.10, +0.30], no detectable difference |

Under a server failing a quarter of its calls, the retried run is not distinguishable from a
run with no failures at all, on quality or on time.

The cost column: the after run reported tokens on every case (75,278 in, 11,724 out), so
every row has a cost, $0.000070 a question [0.000054, 0.000087] and $0.0014 for the run at the
electricity estimate. The before run spent $0.0006, because nine of its cases consumed
nothing. The same tokens at a cloud model's price class ($0.30 and $2.50 per million) would
be $0.052 for the run, which is the number to put next to a quality gain from lab 17. The
diff's cost row says "B worse by 0.00", which is true and useless: `verdict()` prints two
decimals, and a difference of two hundred-thousandths of a dollar needs more.

Two smaller measurements. A dead server, with the real `langchain_chat_model` pointed at a
refused port: 0.00 s to the one-line `OllamaUnavailable` with retries off, 2.74 s with
three (the log shows the three waits, 0.49, 0.70 and 1.55 s), the same message both times.
And `tests/test_resilience.py` with the proxy gone: the timeouts and refused connections still
end in `LLMTimeout` and `OllamaUnavailable` with the right exit codes, and the new 503 case
ends in `LLMServerError` with exit code 6.

What the async path did not get is a number. `aanswer()` is proved by the unit tests (the
chain and ADK engines produce the same results awaited as called, and the ADK engine's
`answer()` raises inside a running loop), not by an eval: the eval runner still calls
`answer()` on a worker thread, one case at a time, and the single-worker web queue stays, so
there is no caller yet for which the async path changes a measurement.

## Gotchas

- Retry layers multiply. The OpenAI client that PydanticAI's Ollama provider builds retries
  connection errors, 408, 409, 429 and 5xx twice on its own by default. Put a transport with
  three retries under it and a dead server gets twelve attempts and every backoff twice over;
  the corpus page `pydantic-ai/docs/retries.md` warns about exactly this. The factory passes
  `max_retries=0` so there is one layer, and the transport's count is the count. (The current
  `pydantic_ai_model()` already sets `provider.client.max_retries = 0`, so on the Ollama path
  nothing retries at the transport level until this layer is added.) Check the
  same thing for any client you wrap: LiteLLM has `num_retries`, `httpx` itself has
  `HTTPTransport(retries=...)` (connect errors only), and ADK has its own
  `HttpRetryOptions`.
- The transport only sees the status line. Ollama streams its answer as chunked NDJSON, so a
  connection that drops mid-body surfaces as a read error inside the framework, after the
  response was accepted, and is not retried. That is correct (half an answer was already
  consumed) but it means `--mode drop` and `--mode 503` are the failures a transport can fix
  and a mid-stream cut is not; the engine's error is what the user sees for those.
- Do not retry read timeouts. With `llm_timeout_s` at 120 s, three retries of a slow server
  turn one two-minute wait into eight minutes before the same `LLMTimeout`. The policy
  retries `ConnectTimeout` (the server never picked up) and leaves `ReadTimeout` alone.
- A counter the transport can find. Threading a `RunState` down to an `httpx` transport is
  impossible without touching every framework; a context variable is the only channel that
  crosses `asyncio.run()` (the task copies the context) and worker threads
  (`asyncio.to_thread` and LangChain's executor copy it too). It must be set per run, which is
  why the engine wrapper in `base.py` does it and not `RunState`.
- `asyncio.run()` inside a running loop is a `RuntimeError`, which is why the ADK engine's
  `answer()` cannot be the implementation of `aanswer()`; the awaited runner has to be the
  shared piece. The same applies to the base class default: it runs `answer()` on a thread
  rather than calling it, so an engine that wraps `asyncio.run()` still works under a loop.
- Precision. Costs were first rounded to six decimals, which turned an electricity-priced
  local run into a column of zeros; a 4B model at the estimate below costs a few millionths
  of a dollar a question. Cost is rounded to eight decimals and printed with six.
- A dict setting in `SETTING_KEYS` comes back from `experiment.json` as lists where the
  `Settings` object holds tuples, and `read_record(out) == record` stops being true. The
  record now stores JSON-normalised values.
- Both arms through the proxy means the judge goes through the proxy too (it is built by the
  same factory). In the before arm that shows up as `judge_error` rows, which drop those cases
  from `faithful` and `coverage`; the paired diff only compares cases both runs scored, so
  the quality rows stay honest, but the judge-error count is part of what retries fixed.
- `LLMServerError` reads the `status_code` attribute that `ollama.ResponseError`,
  `openai.APIStatusError` and LiteLLM's exceptions all carry; the message says how many
  attempts were made so the user knows the retries ran. Without it, a 503 from Ollama was
  an unmapped `ResponseError` and the CLI printed a traceback.
- The embedder does not go through the transport. `OllamaClient` (health checks and
  `/api/embed`) calls `httpx.request` directly and maps errors itself, so a 503 on an embed
  call still fails the case. The proxy fails model calls only for that reason; see below.

## What to try next

- Retries for `OllamaClient` too: build it on `retrying_transport()` and run the proxy with
  `--all-paths`, so an embedding call that fails is retried like a chat call.
- The stretch goal: a fallback model when the primary fails after its retries (PydanticAI's
  `FallbackModel`, or a second `provider:model` tried in `llm.py`), with the result naming
  which one answered (`EngineResult.model` already does, and eval summaries count cases per
  model), diffed against the retry-only run under the same proxy; then a `--budget` on
  `./slop eval run` that stops the run when `total_cost_usd` crosses it (lab 32's budget guard).
- The other two proxy arms: `--mode drop` (a `RemoteProtocolError` instead of a 503, the
  other transient class) and `--delay 130` with `SLOP_LLM_TIMEOUT_S=120` (every call times
  out; the run should finish in 20 x 120 s, not longer, which proves read timeouts are not
  retried).
- The rate limiter's real test: lab 17's cloud run with `SLOP_LLM_RPM` set to the provider's
  free-tier limit, counting 429s in the proxy-free logs with and without it.
- A circuit breaker. Under a server that is down rather than flaky, three retries per call is
  20 x 2.7 s of waiting per eval run that could be one failure and nineteen fast ones.

## Changelog

- 2026-10-22: the code moved under this note in three places. `pydantic_ai_model()` now turns
  the OpenAI SDK's own retries off on the Ollama path, a committed price table
  (`evals/prices.yaml`) exists to price runs from, and every result records the model that
  answered. The snippets and the next steps say so. Named the control run and added the link
  to the lab.
- 2026-10-22: cited the module under `src/slop_academy/evals/` by its full path; a bare
  `evals/` is the datasets directory at the top of the repository.
- 2026-10-23: the chain snippet passes the run through the runnable config, so tracers record
  the question rather than the whole `RunState`.
