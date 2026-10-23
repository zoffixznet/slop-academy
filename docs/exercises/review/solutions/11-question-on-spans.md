# Review 11 solution: Show the question and the answer on the engine span

Diff: [`scripts/exercises/review/11-question-on-spans.diff`](../../../../scripts/exercises/review/11-question-on-spans.diff).
Line numbers are lines of that file ("diff line 23").

Readable trace roots are a fair want, and the `answer` attribute is harmless: by the time the
engine returns, the output guard has already redacted it. The `question` attribute is
recorded too early, the test that would have said so was switched off in a way that makes it
check nothing, and the off switch does not do what its documentation says.

## Planted problems

### 1. The question goes on the span before the input guard has redacted it

Kind: security.

`engine.answer` opens in `_traced` (`engines/base.py`), around the whole engine run, and the
new attribute records the question exactly as the caller passed it (diff line 23). The input
guard runs inside the engine, later: `Guardrails.check_input` redacts emails, phone numbers,
card numbers and API-key shapes and hands the engine the redacted text, which is why the
framework spans below it only see the redacted version (the existing PII test checks that for
the chain, lc-agent, adk and pydantic-ai engines). The new attribute puts the raw value back
into every trace, for every engine, on the span people open first.

Where it ends up: with `SLOP_TRACING=phoenix`, in Phoenix's database (under the data dir, or
the `phoenix-data` volume in the compose stack), kept until someone deletes it; with `otlp`,
on whatever collector the endpoint names, which may be shared. The description's "traces stay
on your machine" is true for the default only. The setting defaults to on (diff line 11), so
everyone gets this without choosing it.

Fix: record `decision.text`, the guarded question, not the raw one. The span that knows it is
`guard.input` (in `guardrails/policy.py`), or the engine can set the attribute after its input
step. And leave the protection test as it was (problem 2), so it can say whether the fix works.

### 2. The PII test was switched off in a way that checks nothing

Kind: missing test.

`test_raw_pii_in_the_question_never_reaches_a_span` existed to guarantee that raw PII in a
question never reaches any span. The diff makes it reconfigure tracing with the setting off
(diff lines 95-96) and reuses the fixture's exporter. `configure_tracing` starts by shutting
the previous provider down, and shutting down a `SimpleSpanProcessor` shuts down its
exporter: an `InMemorySpanExporter` that has been shut down drops everything it is given. The
engine then runs, no spans are recorded, and the loop over `get_finished_spans()` checks an
empty list. The test passes for every engine whatever the code does.

The author's own new test (diff lines 104-113) creates a fresh exporter after reconfiguring,
which is how they found out that the shared one stops working, and the fix was not carried
back to the test it was supposed to keep honest. Even done right, the edit would only test the
non-default mode: the protection the test pinned (raw PII never reaches a span, with default
settings) is gone, and the suite no longer says so.

Fix: leave the PII test unchanged and fix the code until it passes (problem 1). When a test
has to be reconfigured, give it a fresh exporter and assert that spans were recorded at all
before asserting what they do not contain.

### 3. With the setting off, the question and answer are still in the trace

Kind: docs claim the code does not keep.

The new module docstring (diff lines 43-45), the comment on the setting (diff lines 9-11) and
the description all say that with `SLOP_TRACE_TEXT=false` "no question or answer text leaves
the app". The setting only controls the two new attributes. The framework instrumentation the
app installs records prompts and outputs on its own spans regardless: with the setting off, a
chain run still has the question in `input.value` on `RunnableSequence`, `ChatPromptTemplate`
and the retriever steps, in `llm.input_messages` on the model span, and the answer in
`output.value`. The other engines' instrumentors (PydanticAI, ADK, LiteLLM) do the same. A user
who turns the setting off before pointing `SLOP_OTEL_ENDPOINT` at a shared collector is sending
exactly what they meant to keep back.

Hiding inputs and outputs is possible: OpenInference instrumentors accept a `TraceConfig`
(and read `OPENINFERENCE_HIDE_INPUTS` and `OPENINFERENCE_HIDE_OUTPUTS` from the environment),
and PydanticAI's instrumentation settings have their own switch for content. Wiring the setting
to those is the change that would make the sentence true.

Fix: either wire the setting into every instrumentor's content controls and test that the
question text appears in no span's attributes when it is off, or describe the setting as what
it is ("adds the question and answer to `engine.answer`").

## Fine as it is

- `record_text()` is false whenever tracing is off, so the attributes cost nothing then.
- The answer comes from the result, after the output guard, so it is the redacted answer.

## A review comment that would do the job

> Requesting changes. (1) `engine.answer` records the question before the input guard runs,
> so the raw email or key the guard redacts everywhere else lands in Phoenix or on the OTLP
> collector, by default. Please record the guarded text. (2) The PII test now reconfigures
> tracing onto an exporter that `configure_tracing` has just shut down, so it records no
> spans and checks nothing; please revert that edit and let it fail until (1) is fixed. (3)
> With the setting off, the framework spans still carry the question and the answer, so "no
> question or answer text leaves the app" is not true; wire it to the instrumentors' hide
> options or reword it.
