# Lab 09 solution notes: token streaming, a token budget and an OpenAI-compatible endpoint

Open this only after attempting [the lab](../09-fastapi-streaming.md).

## Approach

Three changes, in the order the lab lists them, with one decision under all of them: the
streamed text is a draft, and the checks run on the complete answer exactly as they did
before. `answer()` stays all-or-nothing; `stream()` is a view of the same run.

**Streaming.** The `chain` engine's generation is one schema-constrained call.
`with_structured_output(Answer, method="json_schema")` is nothing more than
`llm.bind(format=Answer.model_json_schema())` plus a parser, and Ollama's grammar writes the
object's properties in schema order, so the `answer` field (the first one in `Answer`) is
complete before a single citation is written. That makes the second option in the hints the
cheap one: stream the raw JSON and read the `answer` string out of it as it grows. No second
structuring call, the same number of LLM calls (one per attempt, as before), and the eval path
is literally the same code: `answer()` consumes the generator `stream()` returns and keeps only
the result. The page shows the text under a "draft" label and swaps in the server-rendered
result when the job's `status` event arrives, which is the moment the citation checks and the
output guard have had the whole answer.

A draft is not the same as unguarded, though. The first version streamed every character the
moment it was decoded, which meant a system-prompt canary the model leaked was on the
client's screen before the output guard ever ran. So the checks that work on a prefix (the
canary, and a new configurable denylist) run on the text as it grows, the client is kept one
character short of the longest phrase they look for, and a hit closes the model stream and
ends the run as `blocked`. The checks that need the whole answer (citations, support, PII
redaction) still run once at the end.

**The budget.** A `SessionLedger` outside the engines. At submit time it refuses a session
over its jobs-per-minute limit (HTTP 429 with `Retry-After`) or over its output-token budget,
and holds a reserved estimate per engine run against the budget, so a burst of submissions
counts before any of them finishes. When the job ends, however it ends, it gives the
reservation back and charges what was actually used. "What was actually used" comes from a
small `metering` module rather than from the result: every `RunState` registers its `Usage`
with the meter of the job it runs in, and the screener (which keeps no `Usage`) reports each
call directly, so a run that raised after three model calls still pays for three. The session
is a cookie for the browser. An OpenAI client never sends a cookie, but it always sends an
API key, so the bearer token is its session: `api_key="any-string"` is the budget's name for
that client.

**The endpoint.** `POST /v1/chat/completions` submits the same `ask` job the Study screen
does, so the queue and the ledger apply unchanged, then either waits for the job or
translates its events into `chat.completion.chunk` SSE. Citations have no slot in the format,
so every completion and the closing chunk of a stream carry a `slop` object next to the
standard fields: the validated answer, the citations with their locators, the guard verdicts,
the steps, and, for a stream, whether the text the client saw was superseded. Forwarding the
draft tokens to API clients is opt-in (`SLOP_WEB_API_STREAMING=true`): a page can clear a
rejected draft, a stream protocol cannot take text back, and an API client has no "draft"
label. With it off, `stream: true` still gets SSE chunks, but the checked answer arrives in one
delta at the end.

## The code

The diff is about 1850 lines over 30 files (about 1100 of them in `src/` and the script, the
rest tests and docs). The fiddly parts (the JavaScript draft view, the SSE translation, the
tests driven by the official `openai` client, the job hook that settles a cancelled job) are
too long to carry in snippets, so the complete change is kept on the branch
`solutions/lab-09`. The snippets below are the load-bearing pieces.

`src/slop_academy/text.py`: the answer text out of a JSON object that is still being written.
A naive `buffer.split('"')` shows a backslash and then eats it; this holds back an escape cut
off by the chunk boundary and decodes the rest with `json.loads`.

```python
_STRING_TOKEN = re.compile(r'[^"\\]+|\\u[0-9a-fA-F]{4}|\\[^u]|"')

def json_string_prefix(buffer: str, key: str) -> tuple[str, bool]:
    start = re.search(rf'"{re.escape(key)}"\s*:\s*"', buffer)
    if not start:
        return "", False
    body = buffer[start.end():]
    pos, complete = 0, False
    while pos < len(body):
        m = _STRING_TOKEN.match(body, pos)
        if m is None:          # `\` or `\u12` at the very end: wait for the rest
            break
        if m.group(0) == '"':  # the unescaped closing quote
            complete = True
            break
        pos = m.end()
    try:
        return json.loads(f'"{body[:pos]}"', strict=False), complete
    except ValueError:
        return body[:pos], complete
```

`src/slop_academy/guardrails/policy.py`: the output checks that work on a prefix, and how much
of the text to keep from the client. `check_denylist()` in `checks.py` is a case-insensitive
substring check over `SLOP_GUARD_DENYLIST` (comma-separated); `check_output()` runs it on the
complete answer and its quotes too, so a non-streaming engine is held to the same list.

```python
@property
def holdback(self) -> int:
    # A phrase is only found once it is complete, so showing the text one character short
    # of the longest phrase guarantees none of it is out when the check fires.
    longest = max((len(p) for p in (self.canary, *self.denylist)), default=0)
    return max(longest - 1, 0)

def check_partial(self, text: str) -> GuardVerdict | None:
    for v in (checks.check_canary(text, self.canary), checks.check_denylist(text, self.denylist)):
        if v.status == "block":
            self._log([v])
            return v
    return None
```

`src/slop_academy/engines/common.py`: a run stopped part way still ends in the refusal the
complete-answer guard gives the same leak, and every run hands its `Usage` to whoever is
metering.

```python
def __post_init__(self) -> None:
    metering.track(self.usage)

def halt(self, verdict: GuardVerdict) -> EngineResult:
    self.step("output_guard")
    self.verdicts.append(verdict)
    return self._result("blocked", Answer(answer=REFUSAL_BLOCKED, citations=[], refused=True))
```

`src/slop_academy/engines/chain.py`: the generation step streamed. `answer()` and `stream()`
both run `_run()`; the test in `tests/test_extension_points.py` that subclasses the engine
with its own `stream()` calling `self.answer()` is why `answer()` must not call `stream()`.
Only `json_schema` streams: the lab-21 `structured_method` hook can pick `function_calling`
or `json_mode`, where there is no `answer` text to read until the call returns, so those go
through `with_structured_output` and yield the answer as one token after the same partial
checks. `self.generate` stays that structured runnable in every case, because the lab-38
`revise()` hook is promised it; the streamed attempts use a second runnable over the same
prompt.

```python
self.generate = prompt | llm.with_structured_output(
    Answer, method=self.structured_method, include_raw=True)
self.streams = self.structured_method == "json_schema"
self.generate_stream = prompt | llm.bind(format=Answer.model_json_schema())

def answer(self, question):
    for event, payload in self._run(question):
        if event == "result":
            return payload

def stream(self, question):
    return self._run(question)

def _run(self, question):
    ...  # input guard, retrieve, context guard: unchanged
    last_valid = None   # the last schema-valid answer, kept if a later retry is malformed
    for attempt in range(self.settings.output_retries + 1):
        run.step("generate" if attempt == 0 else "generate_retry")
        attempt_run = self._stream_once if self.streams else self._invoke_once
        message, parsed, error, halted = yield from attempt_run(run, {**inputs, "feedback": feedback})
        if halted is not None:
            yield "result", run.halt(halted)
            return
        if parsed is None:
            problems = [f"output did not match the Answer schema ({error[:300]})"]
        else:
            last_valid = parsed
            problems = citation_problems(parsed, run.retrieved)
            if not problems:
                yield "result", run.finish(self.revise(run, inputs, parsed))
                return
        feedback = [*feedback, message, HumanMessage(content=retry_feedback(problems))]
    yield "result", run.finish(last_valid) if last_valid is not None else run.schema_failure(problems)

def _stream_once(self, run, payload):
    guard = self.rt.guardrails
    raw, shown, chunks, halted = None, "", 0, None
    stream = self.generate_stream.stream(payload)
    try:
        for chunk in stream:
            chunks += 1
            raw = chunk if raw is None else raw + chunk
            text, complete = json_string_prefix(str(raw.text), "answer")
            halted = guard.check_partial(text)
            if halted is not None:
                break
            visible = len(text) if complete else len(text) - guard.holdback
            if visible > len(shown):
                yield "token", text[len(shown):visible]
                shown = text[:visible]
    finally:
        stream.close()                 # a halted generation stops at the server
        run.usage.llm_calls += 1       # counted whether it completed, halted or raised
        inp, out = usage_from_langchain(raw)
        run.usage.add_tokens(inp, chunks if out is None else out)  # cut short: no counts sent
    content = str(raw.text) if raw is not None else ""
    if halted is not None:
        return AIMessage(content=content), None, "", halted
    try:
        return AIMessage(content=content), Answer.model_validate_json(content), "", None
    except ValidationError as exc:
        return AIMessage(content=content), None, str(exc), None
```

`src/slop_academy/engines/base.py` wraps an overridden `stream()` the way it already wraps
`answer()`: in the same `engine.answer` span (a generator-aware twin of `_traced`), so a
streamed run still gets a trace id and the inspector's Phoenix link, and behind the same
answer cache (the lab-27 hook), so the page and the eval share hits.

```python
if "stream" in cls.__dict__:
    stream = _cached_stream(cls.__dict__["stream"])
    cls.stream = _traced_stream(stream)

def _cached_stream(stream):
    @functools.wraps(stream)
    def wrapper(self, question):
        cache = getattr(self.rt, "answer_cache", None)
        if cache is None:
            yield from stream(self, question)
            return
        hit = _cache_hit(self, question)   # the hit dressed as a fresh run, shared with _cached
        if hit is not None:
            yield "result", hit            # no draft tokens: the checked answer, whole
            return
        for event, payload in stream(self, question):
            if event == "result":
                cache.store(self.name, question, payload)
            yield event, payload
    return wrapper
```

`src/slop_academy/services.py`: the one function the web app calls.

```python
def stream_answer(settings, engine, question, on_token, top_k=None) -> EngineResult:
    with build_runtime(settings) as rt:
        rt.store.require()
        for event, payload in build_engine(engine, rt).stream(question):
            if event == "token":
                on_token(payload)
            elif event == "result":
                return payload
```

`src/slop_academy/metering.py`: a context-variable meter, so the web layer can count a job's
tokens without the engines knowing about sessions.

```python
class Meter:
    def __init__(self):
        self._direct = Usage()
        self._usages = [self._direct]
    def track(self, usage): self._usages.append(usage)        # a RunState's Usage, live
    def record(self, inp, out):                               # a call with no Usage to live on
        self._direct.llm_calls += 1
        self._direct.add_tokens(inp, out)
    @property
    def output_tokens(self): return sum(u.output_tokens or 0 for u in self._usages)

_current: ContextVar[Meter | None] = ContextVar("slop_meter", default=None)

@contextmanager
def meter(existing=None):
    m = existing or Meter()
    token = _current.set(m)
    try:
        yield m
    finally:
        _current.reset(token)

def track(usage):
    if (m := _current.get()) is not None:
        m.track(usage)

def record(inp, out):
    if (m := _current.get()) is not None:
        m.record(inp, out)
```

The screener's graph calls `metering.record(*usage_from_langchain(raw))` after each of its
model calls.

`src/slop_academy/web/budget.py`: the ledger.

```python
def admit(self, session_id, runs=1) -> int:
    reserve = self.reserve * runs
    with self._lock:
        s = self._sessions.setdefault(session_id, _Session())
        now = self._clock()
        if self.token_budget and s.output_tokens + s.reserved >= self.token_budget:
            raise OverBudget(f"this session has used its budget of {self.token_budget} output tokens ...")
        if self.jobs_per_minute:
            while s.submitted and now - s.submitted[0] >= 60.0:
                s.submitted.popleft()
            if len(s.submitted) >= self.jobs_per_minute:
                wait = 60.0 - (now - s.submitted[0])
                raise OverBudget(f"rate limit: ... try again in {max(wait, 1):.0f} s",
                                 retry_after_s=max(wait, 1.0))
            s.submitted.append(now)
        s.reserved += reserve
        return reserve

def settle(self, session_id, reserved, output_tokens):
    with self._lock:
        s = self._sessions.setdefault(session_id, _Session())
        s.reserved = max(s.reserved - reserved, 0)
        s.output_tokens += output_tokens or 0
```

`src/slop_academy/web/app.py`: every submission goes through the ledger, the session is a
cookie or the bearer token, and `/api/ask` emits tokens into the job. `Job.on_end` (new in
`jobs.py`) runs once after the work returned or raised, or straight away for a job cancelled
while queued, so a reservation is never leaked.

```python
def session_of(request) -> tuple[str, bool]:
    sid = request.cookies.get(SESSION_COOKIE)
    if sid:
        return sid, False
    auth = request.headers.get("authorization", "")
    if auth.lower().startswith("bearer ") and auth[7:].strip():
        return "key:" + auth[7:].strip(), False
    return uuid.uuid4().hex, True          # set the cookie on the response

def submit(sid, kind, label, fn, runs=1) -> Job:
    reserved = ledger.admit(sid, runs)     # OverBudget -> 429 with the reason
    used = metering.Meter()
    def run(job):
        with metering.meter(used):
            return fn(job)
    def settle(job):
        ledger.settle(sid, reserved, used.output_tokens)
    return jobs.submit(kind, label, run, on_end=settle)

def ask_job(sid, engine, question, top_k=None) -> Job:
    def run(job):
        preflight(job, settings)
        return services.stream_answer(settings, engine, question,
                                      lambda t: job.emit("token", text=t), top_k)
    return submit(sid, "ask", f"{engine}: {question[:60]}", run)
```

A comparison submits with `runs=len(engines)`. `src/slop_academy/web/openai_compat.py`
shapes the responses (`completion()`, `chunk()`, `error()`, `models()`,
`question_from_messages()` for the last user message, string or parts). The streaming
translation in `app.py` is a second consumer of the job's events:

```python
async def _openai_stream(job, model, created, request, jobs, include_usage, live):
    seq, streamed = 0, []
    yield _sse(oai.chunk(job.id, model, created, delta={"role": "assistant", "content": ""}))
    while True:
        if await request.is_disconnected():
            jobs.cancel(job.id)
            return
        events = await asyncio.to_thread(job.events_after, seq, 5.0)
        if not events:
            yield ": keep-alive\n\n"
            continue
        for e in events:
            seq = e["seq"]
            if e["type"] == "token":
                if not live:                     # SLOP_WEB_API_STREAMING off: no drafts
                    continue
                streamed.append(e["data"]["text"])
                yield _sse(oai.chunk(job.id, model, created, delta={"content": e["data"]["text"]}))
            elif e["type"] == "status":
                if job.status == "done" and job.result is not None:
                    result, text = job.result, "".join(streamed)
                    final = result.answer.answer if result.answer else ""
                    if not streamed and final:   # the checked answer, whole
                        yield _sse(oai.chunk(job.id, model, created, delta={"content": final}))
                        text = final
                    fields = {"slop": oai.extra(result, job.id, text)}   # superseded = text != final
                    if include_usage:
                        fields["usage"] = oai.usage(result)
                    yield _sse(oai.chunk(job.id, model, created, finish=oai.finish_reason(result), **fields))
                else:
                    yield _sse(oai.error(job.error or job.status, code=job.status))
                yield "data: [DONE]\n\n"
                return
```

`finish_reason` is `content_filter` when the input guard blocked the question or the output
guard rejected the answer, `stop` otherwise. A job that failed (Ollama down, store not built)
is an OpenAI error object with the fix command in the message and a 503.

`src/slop_academy/web/static/app.js`: the draft view is the existing `progressView()` with a
`token` branch and a reset on `generate_retry`.

```js
if (e.type === "token") {
  draft.hidden = note.hidden = false;      // "Draft: the citation and guard checks run once it is complete"
  draft.textContent += e.data.text;
  state.textContent = "writing";
  return;
}
if (e.type === "progress" && e.data.event === "engine.step" && e.data.step === "generate_retry") {
  draft.textContent = "";                  // the draft failed its checks; the engine starts over
  draft.hidden = note.hidden = true;
  state.textContent = "retrying";
}
```

Settings: `SLOP_WEB_TOKEN_BUDGET` (100000) and `SLOP_WEB_RATE_LIMIT` (20), both per session,
0 to switch one off; `SLOP_WEB_TOKEN_RESERVE` (1000 per engine run); `SLOP_WEB_API_STREAMING`
(false); `SLOP_GUARD_DENYLIST` (empty). Tests: the streamed engine against a fake that replays
a scripted message seven characters at a time (`FakeTokenChat`), a leaked canary and a
denylisted phrase that must not reach the client, the ledger with a fake clock (reservations,
settling a job that raised, a cancelled job), the meter across threads, the token events over
SSE, both 429s, and the whole `/v1` surface driven by the official `openai` client pointed at
FastAPI's `TestClient` (it is an `httpx.Client`, so
`OpenAI(http_client=client, base_url="http://testserver/v1")` needs no socket).
`scripts/streaming_latency.py` measures first token against the finished answer through the
running server.

## Measurement

Two questions: did streaming change the answers (it must not, since `answer()` now consumes
the same generator), and what does a reader of the page gain.

**The answers.** `./slop eval run -e chain -n 40 --experiment lab09-chain-stream`, then
`./slop eval diff` against the 40-case `chain` baseline on the same case ids (B minus A,
paired, A and B are means over the 40 shared cases):

| metric | baseline | streamed | difference |
|---|---|---|---|
| schema ok | 1.00 | 1.00 | +0.00 [+0.00, +0.00], no detectable difference |
| citations ok | 0.74 | 0.74 | +0.00 [-0.15, +0.15], no detectable difference |
| refusal ok | 0.93 | 0.95 | +0.03 [+0.00, +0.07], no detectable difference |
| hit@5 | 0.75 | 0.75 | +0.00 [+0.00, +0.00], no detectable difference |
| MRR | 0.52 | 0.52 | +0.00 [+0.00, +0.00], no detectable difference |
| faithful | 0.73 | 0.74 | +0.01 [+0.00, +0.02], no detectable difference |
| coverage | 0.58 | 0.59 | +0.00 [-0.06, +0.06], no detectable difference |
| latency s | 3.91 | 3.99 | +0.08 [-0.43, +0.61], no detectable difference |
| LLM calls | 1.62 | 1.57 | -0.05 [-0.25, +0.17], no detectable difference |

No detectable difference anywhere, which is the result wanted. Six citation checks flipped,
three each way, and one question the baseline refused was answered. That is ordinary
run-to-run churn: two runs of the unchanged engine on the same 40 cases flip nine citation
checks and the same refusal. Retrieval is identical case for case, and the LLM-call count did not move: one
call per attempt, as before. Streaming costs nothing measurable in end-to-end latency either:
the grammar-constrained call takes as long whether the client reads it in pieces or whole.

**The wait.** Not an eval metric, so `scripts/streaming_latency.py` measures it through the
running server (`SLOP_WEB_API_STREAMING=true ./slop serve`, then `--n 10`): the first 10 golden
questions through the Study screen's job API and again through `/v1/chat/completions` with
`stream: true`, one at a time, bootstrap 95% intervals:

| seconds, mean [95% interval] | job API (page) | OpenAI endpoint |
|---|---|---|
| first token | 1.76 [1.49, 2.08] | 1.73 [1.45, 2.08] |
| checked answer done | 5.60 [3.93, 7.57] | 5.11 [3.79, 6.51] |
| engine latency (result) | 4.91 [3.25, 6.84] | |
| output tokens | 506 [310, 738] | |

Paired per question on the job API, the first token arrives 3.84 s [2.02, 5.80] before the
checked answer: text is on the screen at about a third of the wait. The 1.7 s before it is
retrieval, the prompt, and the guard holdback (the longest phrase checked, minus one
character). The server adds 0.69 s [0.59, 0.86] on top of the engine's own latency (job
queue, runtime build, event polling); that was already there before streaming.

The number that matters more than either: five of the ten questions used both citation
retries (three generations), and on every one of those the draft the reader had been
watching was thrown away and rewritten; the OpenAI side reported `superseded` on five of ten
as well. On this model, half the drafts a user reads are not the answer they get. That is the
argument for the "draft" label, for clearing the draft on `generate_retry`, and for keeping the
API stream opt-in.

`make test` and `make lint` are green with the new tests; `make e2e` (headless Chromium
against the real model) passes; its ask and injection tests now go through the
streamed path.

## Gotchas

- Field order is the whole trick. Pydantic's `model_json_schema()` lists properties in
  declaration order and Ollama's grammar follows it. `Answer` happens to declare `answer`
  first; had `refused` or `citations` come first, nothing would stream until the end. The
  order is now load-bearing and deserves the comment it got.
- Streaming moved the output guard behind the client. The output guard used to see every
  character before anyone else did; the first streaming version sent a leaked canary to the
  page token by token and only then refused. "It is labelled a draft" is not a security
  boundary. The partial checks plus the holdback put the boundary back for the checks that
  can run on a prefix; the ones that need the whole answer (PII redaction among them) cannot,
  which is one more reason the API stream is opt-in.
- The first ledger failed open twice. It charged `result.usage.output_tokens` when a job
  returned a result, so a job that raised (a timeout on the third retry) cost nothing, and the
  screener, which has no `EngineResult`, was charged zero for every question it generated and
  graded. It also checked the budget only against settled jobs, so ten submissions in a burst
  were all admitted before the first one finished. The meter, the reservation and `on_end`
  are the fix; the tests that pin it are the ones a reviewer would ask for first.
- Count the call even when the stream is cut short. Ollama sends the token counts on the last
  chunk, so a halted stream has none; the engine falls back to the number of chunks read
  (close to one token each) rather than recording zero.
- An escape split by a chunk boundary (`\` at the end of one chunk, `n` at the start of the
  next, or half of a `é`) must be held back, not shown and then deleted. The
  seven-character fake in the tests cuts escapes at every possible place.
- `tidy_fences()` strips the final text, so "was the streamed text superseded" must compare
  stripped strings, or every answer looks superseded.
- A retry throws away the draft the user was reading. The page can clear it; a stream
  protocol cannot take text back, which is why the OpenAI closing chunk says `superseded`
  and the validated answer travels in the `slop` field for a client that needs the truth.
- Two existing tests had the old shape baked in: the one pinning the default `stream()`
  used `chain` as its sample engine (it now streams for real; the test builds an engine that
  keeps the default), and the failure test monkeypatched `services.answer_question`, which
  `/api/ask` no longer calls.
- `self.generate` is a contract, not a private detail. The first version replaced it with the
  `format=`-bound runnable, which broke the lab-21 test (it expects `with_structured_output`
  to be called with `json_schema`) and, once lab 38's `revise()` hook landed, would have
  handed a reviser a runnable that returns a bare message instead of `{"raw", "parsed",
  "parsing_error"}`. Keeping both runnables costs nothing: neither calls the model until it
  is invoked.
- `revise()` runs after the draft has streamed, so an engine that revises always supersedes
  the text the reader watched. The page swaps it for the checked answer and the OpenAI stream
  reports `superseded`, the same as after a retry; a reviser that wants the reader to see its
  revision live would have to stream its own call.
- Overriding `stream()` routes around everything wrapped around `answer()`. The tracing span
  was the first casualty; the answer cache (lab 27's hook) was the second: without its own
  wrapper the page runs the model for a question the cache has already answered. A wrapper on
  one method is a wrapper on one path.
- A solution that changes code shifts the context of the debugging-exercise patches.
  `tests/test_exercises.py` applies each one to the checkout, and exercise 02 (it swaps
  `check_canary`'s arguments and updates the output guard's call) stopped applying once
  `check_output` gained the denylist. The branch carries the patch regenerated against its
  code, with `check_partial`'s call updated as well, so the exercise still breaks only the
  agent hooks it is about.
- Setting a cookie on a `202` JSON response needs a `response: Response` parameter; a
  `StreamingResponse` returned directly needs the cookie set on that object.
- One SSE event per token is a few hundred events per answer. Fine on localhost; batch them
  into frames before putting a network between the server and the page.

## What to try next

- The other four engines (lab 16): each framework has its own token stream, and the
  `stream()` contract plus the job's `token` event are the only two things they need to feed.
- Show the budget in the rail (`/api/status` already returns the session's tokens, reserved
  tokens and jobs) and make it a sliding window with a reset time instead of a lifetime total.
- Batch tokens into 50 ms frames in the job before they become events.
- A streaming PII check: redact on a prefix with a holdback as long as the longest pattern
  the redactor can match, so the API stream could be on by default.
- The stretch goal: `langgraph` node transitions and tokens from its `generate` node on the
  same connection, with a rewrite loop visible as a cleared draft.
