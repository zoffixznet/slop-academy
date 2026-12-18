# Seeing inside a run: traces and spans

*Level 2, about 25 minutes. Read it after [Tools and agents: letting the model decide what to
do next](13-tool-calling-and-the-agent-loop.md): it assumes you know what a tool call and an agent loop are.* No snippet here calls a
model. Each model call is a stand-in that sleeps for a moment and returns fixed text, so
everything runs offline in about a second. Save the snippets in one new folder under the names
in their first lines. `rag.py` and `hidden.py` need only Python: run them with `python3`.
`otel_rag.py` uses the OpenTelemetry SDK, which the course installs: run it with
`uv run --project PATH python otel_rag.py`, where PATH is your checkout of the course.

## Why this matters

A study assistant takes 6.8 seconds to answer "What is reciprocal rank fusion?". The code that
answers looks like this:

```python
agent = Agent(model, tools=[search_docs])
reply = agent.run(question)
```

Your logs for that question say:

```text
12:00:01.020 INFO  question received
12:00:07.860 INFO  answer sent  latency=6.84s
```

Three questions follow, and the logs answer none of them:

- **Where did the 6.8 seconds go?** The model, the search, or something else?
- **How many times was the model called?** Your code calls `agent.run` once. The agent may
  call the model, run a tool, then call the model again. The library may also retry.
- **What did the model actually see?** The prompt was built at run time from a template, the
  search results and the conversation so far. That text existed for a moment and is gone.

A **trace** answers all three. It is a record of one request, broken into timed, named steps
that nest inside each other. By the end of this guide you can read one like the picture below,
build one by hand, and name the parts of the standard toolchain that records them for you.

```text
answer                 |████████████████████████████████████████| 6.84 s
  agent run            |████████████████████████████████████████| 6.81 s
    chat small-model   |███████                                 | 1.21 s
    tool search_docs   |       ████████████████████             | 3.42 s
    chat small-model   |                           █████████████| 2.15 s
```

## Why LLM programs need this more than most

Tracing is older than language models. Google described its tracing system, Dapper, in 2010,
for web searches that fan out to thousands of machines. The paper's motivating sentence fits an
LLM program well: "An engineer looking only at the overall latency may know there is a problem,
but may not be able to guess which service is at fault, nor why it is behaving poorly." Swap
"service" for "step" and you have the situation above. Four things make it worse with models:

- **Calls you did not write.** Libraries call the model on your behalf: to rewrite a question,
  to retry an answer that failed validation (see
  [structured output](07-structured-output.md)), to summarise old messages. In 2024 Hamel
  Husain intercepted the traffic of popular libraries: one "hello world" made two model calls,
  an experimental LangChain chain made four, and DSPy's minimal example made hundreds.
- **Prompts assembled at run time.** The text the model receives is a template, filled with
  search results and history, sometimes trimmed to fit, sometimes extended by the library's own
  instructions. You never wrote that text down, so you cannot read it in your code.
- **Loops decided by the model.** An agent goes round until the model stops asking for tools.
  The number of turns differs per question, and every turn re-sends the whole conversation
  (see [tokens and context](02-tokens-context-and-chat.md)). Cost hides in the loop.
- **Slow, expensive steps.** A database query takes milliseconds. A model call takes seconds
  and is billed by the token. Each step is worth seeing on its own.

## A span: one timed, named step

The smallest piece of a trace is a **span**: one step of work, with a name, a start time, an
end time and a pointer to the step it is part of. Spans are easiest to understand by building
them. Here is a complete tracer in about forty lines:

```python
# toytrace.py: a tracer small enough to read in one sitting
import itertools
import time
from contextlib import contextmanager

finished = []  # every span, added when it ends
_open = []  # the spans running right now, innermost last
_trace_ids = itertools.count(1)
_span_ids = itertools.count(1)


@contextmanager
def span(name, **attributes):
    parent = _open[-1] if _open else None
    s = {
        "name": name,
        "trace_id": parent["trace_id"] if parent else f"T{next(_trace_ids)}",
        "span_id": f"S{next(_span_ids)}",
        "parent_id": parent["span_id"] if parent else None,
        "start": time.perf_counter(),
        "attributes": attributes,
    }
    _open.append(s)
    try:
        yield s
    finally:
        s["end"] = time.perf_counter()
        _open.pop()
        finished.append(s)


def waterfall(spans, width=40):
    t0 = min(s["start"] for s in spans)
    total = max(s["end"] for s in spans) - t0
    depth = {None: -1}
    for s in sorted(spans, key=lambda s: s["start"]):
        depth[s["span_id"]] = depth[s["parent_id"]] + 1
        left = round((s["start"] - t0) / total * width)
        bar = min(width - left, max(1, round((s["end"] - s["start"]) / total * width)))
        label = "  " * depth[s["span_id"]] + s["name"]
        ms = (s["end"] - s["start"]) * 1000
        print(f"{label:12} |{' ' * left}{'█' * bar}{' ' * (width - left - bar)}| {ms:4.0f} ms")
```

`span()` is a `with` block. On the way in it notes the time and looks at which span is already
open: that one becomes the parent. On the way out it notes the time again and files the span.
Now use it on a small [RAG](03-what-rag-is.md) program: embed the question, search for
matching text, and have the model answer from what the search found. Stand-ins play the
embedding model, the vector search and the chat model:

```python
# rag.py: a small RAG program with three hand-made spans
import time

from toytrace import finished, span, waterfall


def embed(text):  # stand-ins: each sleep plays the part of real work
    time.sleep(0.05)
    return [0.12, -0.40, 0.33]


def search(vector, k):
    time.sleep(0.02)
    return ["RRF gives each document the sum of 1/(60 + rank) over the rankings."]


def generate(prompt):
    time.sleep(0.60)
    return "It merges rankings: each document scores the sum of 1/(60 + rank)."


def answer(question):
    with span("answer", question=question):
        with span("embed"):
            vector = embed(question)
        with span("search", k=3) as s:
            chunks = search(vector, k=3)
            s["attributes"]["hits"] = len(chunks)
        with span("generate", model="small-model") as s:
            prompt = "Context:\n" + "\n".join(chunks) + f"\n\nQuestion: {question}"
            s["attributes"]["prompt"] = prompt
            return generate(prompt)


answer("What is reciprocal rank fusion?")
for s in finished:
    print(s["name"], s["trace_id"], s["span_id"], "parent:", s["parent_id"])
print()
waterfall(finished)
```

Run it with `python3 rag.py`. Your milliseconds may differ by one or two:

```text
embed T1 S2 parent: S1
search T1 S3 parent: S1
generate T1 S4 parent: S1
answer T1 S1 parent: None

answer       |████████████████████████████████████████|  670 ms
  embed      |███                                     |   50 ms
  search     |   █                                    |   20 ms
  generate   |    ████████████████████████████████████|  600 ms
```

Read the first four lines. Every span carries the same **trace id**, `T1`: that is what makes
them one request. Each has its own **span id**. Three name `S1` as their **parent**, and `S1`
has none, which makes it the **root span**: the whole request. The spans finished inner first,
because a `with` block cannot close before the blocks inside it. The extra values (`k=3`,
`hits`, the model name, the prompt) are **attributes**: key/value pairs you attach to a span
to say what it worked on.

The general rule: **a span is a named, timed step with a parent; a trace is every span that
shares one trace id, and the parent pointers turn them into a tree.** Real tracers use random
ids (32 hex digits for a trace, 16 for a span) so that ids from many machines never collide,
and they keep the "currently open span" in a variable that follows each thread or async task,
which is what `_open` does here for one thread. When a request crosses into another process,
the trace id and the parent's span id travel with it in an HTTP header called `traceparent`,
so the other side's spans join the same tree.

## The waterfall: reading a trace at a glance

The bars above are a **waterfall view**, the picture every tracing tool draws. One row per
span. Children are indented under their parent. A bar starts where the span started and is as
long as it lasted, all on one shared clock.

It works like an itemised phone bill. The total says how much; the lines say where it went;
and here a line can contain lines of its own. The analogy breaks in two places. Children can
run at the same time, so their bars overlap and add up to more than the parent. And a bill has
no unlisted spending, while a trace does: time the parent spent that no child covers.

That uncovered time is worth a name. A span's **self time** is its duration minus the time its
children cover. Here `answer` lasted 670 ms and its children 670 ms between them, so it has
almost no self time. If the root had lasted 2 seconds, 1.3 seconds would have gone to code no
span describes: formatting, parsing, waiting on something you never instrumented. A gap in a
waterfall is a question, not an empty space.

## What an LLM span records

A span for a model call is the most useful span in an LLM trace, because it records what logs
usually do not. A typical one holds:

| What | Example | Why you want it |
|---|---|---|
| Model and settings | `small-model`, temperature 0 | Which model actually answered, after any fallback |
| The exact input messages | the system prompt, the filled template, the history | What the model saw, after every bit of code that changed it |
| The output | the text, or the tool calls it asked for | What it said before your code parsed or acted on it |
| Token counts | 1,210 prompt, 85 completion | What the call cost, and how the prompt grows turn by turn |
| Duration and status | 1.21 s, OK or error | Where the time went, and which call failed |

Other steps get their own kinds of span. A **tool span** records the tool's name, arguments
and result. A **retriever span** records the query and the documents that came back, with
their ids and scores. An **agent span** wraps a whole loop. An **embedding span** records an
embedding call.

One caution. LLM spans hold whatever your users typed and whatever your documents say. A
trace store is a copy of that data, with the same privacy duties as the database it came from.
Tools let you hide inputs and outputs from spans and keep only timings and counts.

## The moving parts and their names

Nobody writes `toytrace.py` for real. The same ideas come as a standard toolchain with five
parts, and the vocabulary is most of the learning:

```mermaid
flowchart LR
    subgraph proc["Your program"]
        code["Your code<br/>spans you open yourself"]
        inst["Instrumentors<br/>spans for the libraries you use"]
        sdk["OpenTelemetry SDK<br/>collects finished spans,<br/>exports them"]
        code --> sdk
        inst --> sdk
    end
    sdk -- "OTLP: spans over the network" --> back["Backend such as Phoenix<br/>stores spans, draws waterfalls"]
```

- **Instrumentation** is any code that creates spans. **Manual instrumentation** is what you
  did above: you wrap your own steps. An **instrumentor** (also called auto-instrumentation)
  is a package that wraps another library's functions from the outside, so that every chat
  call or tool call in LangChain, LiteLLM or the OpenAI client opens a span without you
  editing that library. Some libraries need no wrapper: PydanticAI creates spans itself once
  you switch that on.
- **OpenTelemetry** (OTel) is the open standard for producing this data. It defines the API
  your code calls, an SDK that collects finished spans and hands them to an **exporter**, and
  a wire format, **OTLP**, for sending them elsewhere over HTTP or gRPC. Because it is a
  standard, the same spans can go to any backend that speaks OTLP.
- A **backend** stores spans and gives you a UI: a list of traces, a waterfall for each, and
  the attributes of any span you click. Arize **Phoenix** is the one the course runs locally.
  Langfuse, LangSmith, Jaeger and Honeycomb are others.
- **Semantic conventions** are agreed attribute names. A backend can show "the prompt" and
  "the token count" in their own columns only if it knows which attribute holds them.
  **OpenInference** is a set of conventions for LLM programs, built on OpenTelemetry: an
  `openinference.span.kind` attribute says whether a span is an `LLM`, `TOOL`, `RETRIEVER`,
  `AGENT`, `EMBEDDING` or `CHAIN` step (a `CHAIN` is glue: a step that only calls other
  steps), and names such as `llm.input_messages` and `llm.token_count.prompt` hold the
  details. Phoenix reads it. OpenTelemetry also has its own conventions for model calls, with
  names such as `gen_ai.usage.input_tokens`; they are still marked as in development. The two
  sets do not mix on their own: a library that writes one set shows up with empty prompt and
  token columns in a backend that reads only the other, until something translates.

Here is `rag.py` again, with the real SDK in place of the toy. The spans are the same; only
the machinery changed:

```python
# otel_rag.py: the same spans, made with the OpenTelemetry SDK
import time

from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

exporter = InMemorySpanExporter()  # keeps finished spans in a list
provider = TracerProvider()
provider.add_span_processor(SimpleSpanProcessor(exporter))
tracer = provider.get_tracer("rag-demo")


def answer(question):
    with tracer.start_as_current_span("answer") as root:
        root.set_attribute("input.value", question)
        with tracer.start_as_current_span("embed"):
            time.sleep(0.05)
        with tracer.start_as_current_span("search") as s:
            time.sleep(0.02)
            s.set_attribute("hits", 1)
        with tracer.start_as_current_span("generate") as s:
            s.set_attribute("openinference.span.kind", "LLM")
            s.set_attribute("llm.model_name", "small-model")
            s.set_attribute("llm.input_messages.0.message.role", "user")
            s.set_attribute("llm.input_messages.0.message.content", f"Context: ...\n{question}")
            time.sleep(0.60)
            s.set_attribute("llm.token_count.prompt", 412)
            s.set_attribute("llm.token_count.completion", 23)


answer("What is reciprocal rank fusion?")
for s in exporter.get_finished_spans():
    trace_id = f"{s.context.trace_id:032x}"
    parent = f"{s.parent.span_id:016x}" if s.parent else None
    ms = (s.end_time - s.start_time) / 1e6
    print(f"{s.name:8} trace={trace_id[:8]}... span={s.context.span_id:016x} "
          f"parent={parent} {ms:3.0f} ms")
```

```text
embed    trace=ec3726a0... span=21ab0f946472c413 parent=e5af5703deafefa9  50 ms
search   trace=ec3726a0... span=f33893000dfeebb5 parent=e5af5703deafefa9  20 ms
generate trace=ec3726a0... span=74793a06255a61d9 parent=e5af5703deafefa9 600 ms
answer   trace=ec3726a0... span=e5af5703deafefa9 parent=None 671 ms
```

Your ids will differ: they are random. To see this trace in Phoenix instead of a list, you
change only the exporter: an `OTLPSpanExporter` pointed at Phoenix's address, behind a
`BatchSpanProcessor` that sends spans in the background. The `with` blocks stay as they are.
In a real program you would rarely set the `llm.*` attributes yourself: the instrumentor for
your model library does it on every call.

## Three questions a trace answers

### Where did the time go?

Here is the trace from the start of the guide with its children opened. Before reading on,
find the slow step and guess its cause:

```text
answer                     |████████████████████████████████████████| 6.84 s
  agent run                |████████████████████████████████████████| 6.81 s
    chat small-model       |███████                                 | 1.21 s  prompt 1,210 tokens
    tool search_docs       |       ████████████████████             | 3.42 s
      embed                |       ███████████████████              | 3.34 s
      vector search        |                          ▏             | 0.03 s
    chat small-model       |                           █████████████| 2.15 s  prompt 2,960 tokens
```

<details><summary>Answer</summary>

The `embed` span: 3.34 seconds to turn a one-line question into numbers, a job that takes tens
of milliseconds once the embedding model is loaded. The likely cause is a cold start. A local
model server such as Ollama keeps a model in memory for five minutes after its last use by
default, then unloads it, and the next call pays to load it again. Run the question twice: if
`embed` drops to milliseconds, warm the model at startup or keep it loaded longer. The chat
model, the usual suspect, is not the biggest step: neither chat call took as long as `embed`.

</details>

The method is the same every time. Start at the root. At each level, follow the widest bar
down. Compare each parent with the sum of its children, to spot self time. Look for repeats:
the same step twice in a row is often a retry. And judge each bar against what that kind of
step should cost, not only against its neighbours. A chat call that writes a paragraph takes
a second or two however well things are going; an embedding of one sentence that takes a
second is a fault even when a chat call next to it is wider.

### How many model calls really happened?

Count the LLM spans. Here is why that beats counting in your own code:

```python
# hidden.py: one call in your code, three calls to the model
import json
import time

from toytrace import finished, span, waterfall

replies = iter([
    "reciprocal rank fusion definition",  # 1: the rewritten question
    "Sure! Here it is: {answer: RRF merges rankings}",  # 2: not valid JSON
    '{"answer": "RRF merges rankings."}',  # 3: the retry
])


def chat(prompt):  # an instrumentor would wrap the library's chat function like this
    with span("chat", kind="LLM", prompt=prompt):
        time.sleep(0.3)
        return next(replies)


def ask(question):  # imagine this lives inside a library you installed
    query = chat(f"Rewrite as a search query: {question}")
    prompt = f"Context: ...results for {query!r}...\nQuestion: {question}\nReply in JSON."
    reply = chat(prompt)
    try:
        return json.loads(reply)
    except json.JSONDecodeError:
        return json.loads(chat(prompt + "\nThat was not valid JSON. Reply with JSON only."))


calls = 0
with span("request"):
    calls += 1
    result = ask("what's RRF?")

print("my counter:", calls)
print("LLM spans: ", sum(s["attributes"].get("kind") == "LLM" for s in finished))
waterfall(finished)
```

```text
my counter: 1
LLM spans:  3
request      |████████████████████████████████████████|  901 ms
  chat       |█████████████                           |  300 ms
  chat       |             █████████████              |  300 ms
  chat       |                           █████████████|  300 ms
```

Your code made one call and paid for three. Real libraries do exactly this. Asked for a typed
answer, PydanticAI sends the reply back to the model when it fails validation: one
`agent.run_sync()` in your code, two `chat` spans in the trace. The span inside `chat()` is the
point of instrumentors: they put spans inside code you cannot edit, which is where the
surprises live.

Token counts tell the same story about cost. In the first trace the second chat's prompt is
2,960 tokens against 1,210 for the first: the search results joined the conversation, and the
whole conversation was sent again. That question cost 4,170 prompt tokens, not 2,960. An agent
that goes round four times pays for the early messages four times.

### What did the model actually see?

A user asks "What is reciprocal rank fusion?" and the assistant replies "I don't know". The
logs say `search hits=5`, so retrieval worked. Open two spans of that trace side by side. The
retriever span's output lists five documents, and the one about RRF is fourth. The LLM span's
input shows the prompt as sent:

```text
system: Answer only from the context. If the answer is not there, say "I don't know".
user:   Context:
        [1] Hybrid search runs a keyword search and an embedding search...
        [2] BM25 scores a document by the question words it contains...
        [3] Embeddings place texts with similar meaning close together...

        Question: What is reciprocal rank fusion?
```

Three chunks, not five. Between the search and the model, code that keeps the prompt under a
token budget cut the last two. The model followed its instructions: the answer was not in
what it saw. No log line was wrong, and none showed the cut. The rule: when an answer is
strange, read the LLM span's input before you change the prompt. The bug is often in the
gap between what was retrieved and what was sent.

## Common misconceptions

- **"Logs are enough."** A log line says that something happened. To answer the three
  questions above from logs, you would add a request id to every line so that lines from
  concurrent users can be told apart, then a parent id, then start and end times, then the
  full prompt. At that point you have rebuilt spans by hand. The OpenTelemetry docs describe a
  trace as "a collection of structured logs with context, correlation, hierarchy, and more
  baked in". Keep your logs; put the trace id on them so each line leads to its trace.
- **"Tracing is a production concern."** It is the main debugging tool while you build. In an
  LLM program the model decides the control flow, so a debugger's breakpoint shows you one
  step of a path you cannot predict. A trace shows the whole path after the fact, with the
  prompts, and you can compare the trace of a good answer with the trace of a bad one. A local
  backend is one container.
- **"The framework's own counters are the truth."** Every counter counts what its author chose
  to count, at one layer. Your `calls += 1` counted calls to a helper. A framework's usage
  report counts the requests that framework made, and misses calls made outside it, such as
  embeddings, a guard model or a grading model. Below it, the OpenAI Python client retries rate
  limits and server errors twice by default, so one counted call can be three attempts and a
  long wait. A trace puts the layers in one tree, which is where you reconcile them.
- **"The trace records everything automatically."** Instrumentors see only the libraries they
  wrap. Your retrieval code, your cache and your checks are invisible until you open spans
  for them, and they show up as self time in their parent. The opposite also happens: when two
  instrumentors wrap two layers of the same call, it appears as two nested LLM spans, and a
  backend that sums tokens counts it twice. Count model calls at one layer.

## Check yourself

1. A root span lasts 8.0 s. Its children ran one after another and took 0.3 s, 2.1 s and
   2.4 s. Where are the other 3.2 seconds, and what do you do about them?

   <details><summary>Answer</summary>

   They are the root's self time: work that no child span covers, such as your own code, a
   library with no instrumentor, or waiting. Open spans around the steps you suspect and run
   it again.

   </details>

2. A parent span lasts 1.1 s and its two `search` children last 0.9 s and 1.0 s. How can the
   children add up to more than the parent?

   <details><summary>Answer</summary>

   They ran at the same time. Their bars overlap in the waterfall. Durations of children only
   add up to the parent when the children run one after another.

   </details>

3. Your code calls the model library once per question, but the bill is three times your
   estimate. What do you count in a trace, and what might the extra calls be?

   <details><summary>Answer</summary>

   Count the LLM spans in one trace. The extra ones are often calls a library makes for you:
   a validation retry, a question rewrite, a summary of old messages, another turn of an
   agent loop. Their input messages say why each one was made.

   </details>

4. The model says "I don't know", yet the right document was retrieved. Which two spans do
   you compare, and what are you looking for?

   <details><summary>Answer</summary>

   The retriever span's output and the LLM span's input. You are looking for the document in
   the first and missing from the second: cut by a token budget, a filter, a check or a
   template that did not include it.

   </details>

5. The LLM spans of one agent run show prompts of 1,100, 2,600, 4,300 and 6,100 tokens. What
   is happening, and how many prompt tokens did the question cost?

   <details><summary>Answer</summary>

   Each turn sends the whole conversation again, plus the newest tool result. The question
   cost 14,100 prompt tokens, more than twice the largest single prompt.

   </details>

6. You have spans going to the in-memory exporter and want them in Phoenix. What changes in
   your code?

   <details><summary>Answer</summary>

   Only the setup: an OTLP exporter pointed at Phoenix in place of the in-memory one. The
   code that opens spans stays the same. That is what the standard buys you.

   </details>

7. In a backend, every model call shows as two LLM spans, one inside the other, and the
   trace's token total is twice what the provider billed. What happened?

   <details><summary>Answer</summary>

   Two instrumentors recorded the same call at two layers, for example an agent framework and
   the client library underneath it, and the backend summed both. Count, or keep token
   attributes on, one layer only.

   </details>

## Go deeper

- [Traces](https://opentelemetry.io/docs/concepts/signals/traces/), OpenTelemetry. The
  official vocabulary on one page: span context, attributes, events, links, status. Read it
  next.
- [Instrumentation for Python](https://opentelemetry.io/docs/languages/python/instrumentation/),
  OpenTelemetry. Creating spans, nesting them, events, errors and exporters in Python; the
  step after `otel_rag.py`.
- [Dapper, a Large-Scale Distributed Systems Tracing Infrastructure](https://research.google/pubs/dapper-a-large-scale-distributed-systems-tracing-infrastructure/),
  Sigelman et al., Google, 2010. Where trace trees and spans come from. Sections 1 and 2 are
  readable without a systems background.
- [OpenInference specification](https://openinf.dev/spec/), Arize. The span kinds and the
  attribute names for prompts, outputs, tools, documents and tokens.
- [GenAI semantic conventions](https://github.com/open-telemetry/semantic-conventions-genai),
  OpenTelemetry. The standard's own names for model, agent and tool spans; for anyone choosing
  between the two conventions.
- [Tracing in Phoenix](https://arize.com/docs/phoenix/tracing/llm-traces), Arize. What the
  course's backend shows for a trace and how to send it one from each framework.
- [Show me the prompt](https://hamel.dev/blog/posts/prompt/), Hamel Husain, 2024. Intercepts
  what five popular libraries really send to the model, call by call. Convincing if you still
  trust the abstractions.
- [A Field Guide to Rapidly Improving AI Products](https://hamel.dev/blog/posts/field-guide/),
  Hamel Husain, 2025. Why reading what the system actually did is the core of improving it,
  and what a good viewer looks like.
- [Data model](https://langfuse.com/docs/observability/data-model), Langfuse. Another
  backend's names for the same ideas (observations, generations, sessions), useful when you
  meet a tool that does not say "span".

## Try it here

- `uv run python scripts/capture_trace.py chain "What is reciprocal rank fusion?"` prints the
  span tree of one real answer with durations, no backend needed. It needs the index
  (`./slop ingest`) and Ollama.
- `make phoenix-up` starts Phoenix at `http://localhost:6006`. With `SLOP_TRACING=phoenix` set,
  every `./slop ask` sends its trace there. Find the slowest span and count the LLM spans.
- [Tracing with OpenTelemetry](../field-guide/tracing.md) in the field guide shows the spans
  the course's engines produce; its "How to read a trace" and "Debugging a bad answer"
  sections apply this guide to them.
- [Lab 08](../labs/08-opentelemetry-tracing.md) has you use traces to find a real
  inefficiency in one engine, fix it, and prove the gain.
