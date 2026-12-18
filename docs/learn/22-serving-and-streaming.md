# From one prompt to many users: latency, streaming and serving

*Level 2, about 35 minutes. It builds on [Tokens, the context window and what a chat really
is](02-tokens-context-and-chat.md), which showed that reading a prompt (**prefill**) is fast and
writing the answer (**decode**) is slow, and on [Running a model on your own
GPU](12-running-models-locally.md), which showed where a loaded model's memory goes.* Snippets
marked "offline" call no model. The others call Ollama with the course's chat model,
`slop-qwen3-4b-instruct`. Save them in a new folder and run them with
`uv run --project PATH python NAME.py`, where PATH is your checkout of the course, so that they
find the `openai` and `pydantic` packages the course installs.

## Why this matters

You build a small assistant on a local model and try it. The answer starts to appear a seventh
of a second after you press Enter and is finished in a second and a half. Then eight colleagues
try it at the same moment. Here is what each of them saw, measured on a laptop graphics card
with the course's chat model and Ollama's default settings, in the order they were served:

```text
first text after  0.19 s, done after  1.52 s
first text after  1.54 s, done after  2.88 s
first text after  2.90 s, done after  4.27 s
first text after  4.29 s, done after  5.63 s
first text after  5.65 s, done after  7.00 s
first text after  7.02 s, done after  8.38 s
first text after  8.40 s, done after  9.74 s
first text after  9.76 s, done after 11.11 s
```

The eighth person looked at an empty screen for almost ten seconds. Nothing was broken: the
server works on one request at a time unless told otherwise, and the other seven waited in line.
On the same card, with the server allowed to work on all eight together, every one of them saw
text within a quarter of a second and all eight were finished after 3.8 seconds.

Serving is the part of the job that turns "it answers" into "it answers for everyone, quickly
enough, and keeps working when the model server is slow or gone". This guide follows one request
through a model server, then many at once, and ends with thinking models and the habits that
belong around every model call in production.

## Where the time goes in one request

Ollama reports how long each phase of a request took. This snippet unloads the chat model, asks
one question and prints the server's own timings:

```python
# anatomy.py: where the time of one request goes, as the server reports it
import json
import time
import urllib.request

MODEL = "slop-qwen3-4b-instruct"


def chat(content, **extra):
    body = {"model": MODEL, "stream": False, "messages": [{"role": "user", "content": content}]}
    request = urllib.request.Request(
        "http://localhost:11434/api/chat",
        data=json.dumps(body | extra).encode(),
        headers={"Content-Type": "application/json"},
    )
    start = time.perf_counter()
    with urllib.request.urlopen(request) as response:
        reply = json.load(response)
    return reply, time.perf_counter() - start


chat("Hi", keep_alive=0)  # unload the model, so the next call has to load it
reply, seconds = chat("Explain what a hash table is in about 150 words.")

ms = 1e6  # the server reports nanoseconds
print(f"loading the model     {reply['load_duration'] / ms:7.0f} ms")
print(f"reading the prompt    {reply['prompt_eval_duration'] / ms:7.0f} ms"
      f"  ({reply['prompt_eval_count']} tokens)")
print(f"writing the answer    {reply['eval_duration'] / ms:7.0f} ms"
      f"  ({reply['eval_count']} tokens,"
      f" {reply['eval_duration'] / ms / reply['eval_count']:.1f} ms each)")
print(f"server total          {reply['total_duration'] / ms:7.0f} ms")
print(f"what the client saw   {seconds * 1000:7.0f} ms")
```

```text
loading the model        2073 ms
reading the prompt         47 ms  (23 tokens)
writing the answer       1141 ms  (174 tokens, 6.6 ms each)
server total             3266 ms
what the client saw      3267 ms
```

From the top:

- **Loading**: copying the weights onto the graphics card, 2.1 seconds. It happens only when the
  model is not loaded yet; [guide 12](12-running-models-locally.md#loading-keeping-and-juggling-models)
  covers when servers load and unload models. Ask again straight away and this line drops to
  almost nothing.
- **Reading the prompt** (prefill): all 23 prompt tokens in one parallel pass, 47 ms.
- **Writing the answer** (decode): one token at a time, 6.6 ms each, 174 of them.
- The client saw the same total as the server because both ran on one computer and nobody else
  was using it.

Two more phases appear as soon as a request crosses a network or meets other requests: **network
time**, getting the request there and the answer back, and **waiting in line** (the **queue**)
while the server is busy with someone else. In time order:

```text
request sent                                                         last token arrives
|-- network --|-- queue --|-- loading --|-- prefill --|-- decode, one token per step --|
                                                      ^
                                                      first token arrives
```

Three numbers describe a request's **latency** (how long it takes), and every serving tool uses
them:

- **Time to first token (TTFT)**: from sending the request to receiving the first token of the
  answer. It is everything before decode: network, queue, loading and prefill.
- **Time per output token (TPOT)**, also called **inter-token latency**: the gap between tokens
  while the answer is written, 6.6 ms above. Its inverse is the familiar **tokens per second**:
  1 ÷ 0.0066 s is about 150.
- **End-to-end latency**: from sending to the last token, roughly TTFT plus the number of output
  tokens times TPOT.

The split matters because different things move each number. This offline snippet estimates
both for five shapes of request, from the writing speed measured above, the reading speed for
long prompts (guide 2 measured about 6,500 tokens per second; 6,000 here, to stay on the safe
side) and 0.1 s for HTTP and getting started:

```python
# latency.py: rough timings for different shapes of request
PREFILL_PER_S = 6000  # prompt tokens read per second
DECODE_PER_S = 150  # answer tokens written per second
LOAD_S = 2.0  # copying the model onto the card, when it is not loaded
FIXED_S = 0.1  # HTTP, preparing the prompt, the first step


def timings(prompt, answer, waiting=0.0, loaded=True):
    first = waiting + (0 if loaded else LOAD_S) + FIXED_S + prompt / PREFILL_PER_S
    return first, first + answer / DECODE_PER_S


shapes = {
    "chat reply": dict(prompt=25, answer=175),
    "answer from 4,000 tokens of documents": dict(prompt=4000, answer=150),
    "yes/no classifier": dict(prompt=1000, answer=2),
    "chat reply, model not loaded": dict(prompt=25, answer=175, loaded=False),
    "chat reply, 3 requests ahead": dict(prompt=25, answer=175, waiting=3 * 1.3),
}
for name, shape in shapes.items():
    first, total = timings(**shape)
    print(f"{name:38} first token {first:4.2f} s, total {total:4.2f} s")
```

```text
chat reply                             first token 0.10 s, total 1.27 s
answer from 4,000 tokens of documents  first token 0.77 s, total 1.77 s
yes/no classifier                      first token 0.27 s, total 0.28 s
chat reply, model not loaded           first token 2.10 s, total 3.27 s
chat reply, 3 requests ahead           first token 4.00 s, total 5.17 s
```

The rule: **time to first token is set by what happens before the answer (the line, loading and
the prompt's length); the total is set mostly by the answer's length.** A classifier that reads
1,000 tokens and says "yes" is done in a quarter of a second. A chat reply spends over 90% of
its time writing. A model that has to load first, or three requests ahead in line, add seconds
before anything happens, however short the answer.

Measure latency at the client, as the user feels it. Server timings can hide the line: in a test
with three requests sent together to a server that works on one at a time, Ollama reported a
total of 4.25 s for the last one, of which loading, prefill and decode were 1.5 s. The other
2.7 s was the wait, and no field names it. The client also sees the network and anything in
front of the model server, such as your own web app.

## Streaming: the same work, a different wait

Here is the same question sent twice through Ollama's OpenAI-compatible endpoint (a later section
explains the name): once as a normal request, once with `stream=True`.

```python
# stream_timing.py: the same request with and without streaming
import time

from openai import OpenAI

client = OpenAI(base_url="http://localhost:11434/v1", api_key="unused")
MODEL = "slop-qwen3-4b-instruct"
question = [{"role": "user", "content": "Explain what a hash table is in about 150 words."}]
client.chat.completions.create(model=MODEL, messages=question, max_tokens=1)  # load the model

start = time.perf_counter()
reply = client.chat.completions.create(model=MODEL, messages=question, seed=1)
done = time.perf_counter() - start
print(f"not streamed: first text {done:.2f} s, done {done:.2f} s,"
      f" {reply.usage.completion_tokens} tokens")

start = time.perf_counter()
first = None
stream = client.chat.completions.create(
    model=MODEL, messages=question, seed=1, stream=True, stream_options={"include_usage": True}
)
for chunk in stream:
    if first is None and chunk.choices and chunk.choices[0].delta.content:
        first = time.perf_counter() - start
    if chunk.usage:
        tokens = chunk.usage.completion_tokens
done = time.perf_counter() - start
print(f"streamed:     first text {first:.2f} s, done {done:.2f} s, {tokens} tokens")
```

```text
not streamed: first text 1.34 s, done 1.34 s, 177 tokens
streamed:     first text 0.14 s, done 1.30 s, 177 tokens
```

Both took about 1.3 seconds to write the same 177 tokens. **Streaming** means the server sends
each piece of the answer as soon as it is written, instead of holding everything until the last
token. The model produced its tokens one at a time in both runs. Without streaming, the first
token sat on the server for over a second, waiting for the rest.

An analogy: watching a video online instead of downloading it first. You start watching after a
moment instead of after the whole file has arrived, and the file is no smaller. Where it breaks
down is useful. The video already exists; the answer does not. It is written while you watch, so
if you stop halfway, the server can stop writing and the rest never costs anything. Streaming is
where a stop button comes from.

What streaming buys:

- **Something to read at once.** People judge speed by when something appears, and a model
  writes far faster than anyone reads, so after the first words the reader never waits.
- **Stopping early.** A user can cancel a wrong answer after one sentence.
- **Signs of life during long work.** An agent that runs tools for twenty seconds can report
  each step as it happens.

What it does not buy: the work takes as long as before. If a request is slow because its answer
is long, streaming hides the wait but does not shorten it.

### What a stream looks like on the wire

Most model servers stream with **server-sent events (SSE)**: an ordinary HTTP response, with the
content type `text/event-stream`, that stays open while the server writes to it. Each event is
one or more lines of the form `field: value`, ended by a blank line. Here is a raw stream from
Ollama, read with curl (`-N` makes curl print each piece as it arrives instead of collecting
them first):

```bash
curl -N http://localhost:11434/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "slop-qwen3-4b-instruct", "stream": true,
       "stream_options": {"include_usage": true},
       "messages": [{"role": "user", "content": "Name three primary colours."}]}'
```

```text
data: {"id":"chatcmpl-940","object":"chat.completion.chunk",...,"choices":[{"index":0,"delta":{"role":"assistant","content":"The"},"finish_reason":null}]}

data: {"id":"chatcmpl-940","object":"chat.completion.chunk",...,"choices":[{"index":0,"delta":{"content":" three"},"finish_reason":null}]}

(130 more chunks like these)

data: {"id":"chatcmpl-940","object":"chat.completion.chunk",...,"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}

data: {"id":"chatcmpl-940","object":"chat.completion.chunk",...,"choices":[],"usage":{"prompt_tokens":13,"completion_tokens":133,"total_tokens":146}}

data: [DONE]
```

Reading it:

- Each `data:` line is one **chunk**, a small JSON object. `delta.content` holds the new text,
  usually one token: a word, part of a word or a punctuation mark.
- `finish_reason` stays `null` until the model stops, then says why: `stop` when it finished,
  `length` when it hit the token limit you set, `tool_calls` when it wants a tool run.
- The chunk with `usage` (the token counts) comes only because the request asked for it with
  `stream_options`. Without it, a streamed reply tells you nothing about cost.
- `data: [DONE]` closes the stream.

SSE flows one way, from server to client, which is all an answer needs. Browsers have a built-in
SSE client, `EventSource`, but it can only send GET requests, so chat front ends usually send a
POST with `fetch` and parse the same format from the response body. WebSockets, the other common
choice, carry messages both ways and are worth their extra machinery only when the client must
keep talking while the answer streams. Ollama's own API, `/api/chat`, streams in a third and
simpler format, one JSON object per line, called newline-delimited JSON; the snippet in "Many
requests at once" reads it.

### Not only text: tool calls and events

When a model calls a tool ([guide 13](13-tool-calling-and-the-agent-loop.md)), the call
streams too. Asked "What is the weather in Paris?" with a `get_weather` tool available, Ollama
sent the whole call in one chunk, then a chunk with `finish_reason` set:

```text
data: {...,"choices":[{"index":0,"delta":{"role":"assistant","content":"","tool_calls":[{"id":"2msgoxTuh6jG5ok8NOIQoaWlyVJwluRp","index":0,"type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Paris\"}"}}]},"finish_reason":null}]}

data: {...,"choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}

data: [DONE]
```

Other servers send the arguments in pieces. OpenAI's documentation shows them arriving as
fragments such as `{"`, then `location`, then `":"`, which the client joins until a final event
says the call is complete. Either way, a program cannot run a tool on half its arguments: it
collects the pieces and acts at the end.

For an agent, the most useful stream is often not tokens but **events**: "searching the
documents", "the search returned five passages", "writing the answer". An agent spends much of
its time between tokens, running tools, and events are how the user sees that it is working. The
newer provider APIs are built around this. OpenAI's Responses API and Anthropic's Messages API
stream typed events, each with a `type` field that says whether it starts a message, adds text,
adds a piece of a tool call or ends a block, instead of bare text chunks.

### Why structured output streams badly

[Guide 7](07-structured-output.md) asked the model for JSON and validated it. Streamed, a JSON
answer is a string that is not valid until its last character. This offline snippet cuts one
answer at four points and tries the standard parser and a forgiving one from pydantic:

```python
# partial_json.py: what a program can do with part of a JSON answer
import json

from pydantic_core import from_json

answer = '{"city": "Paris", "temperature_c": 21, "summary": "Sunny, light wind"}'
for cut in (12, 36, 60, len(answer)):
    piece = answer[:cut]
    try:
        json.loads(piece)
        strict = "parses"
    except json.JSONDecodeError:
        strict = "error"
    guess = from_json(piece, allow_partial="trailing-strings")
    print(piece)
    print(f"    json.loads: {strict}; best guess: {guess}")
```

```text
{"city": "Pa
    json.loads: error; best guess: {'city': 'Pa'}
{"city": "Paris", "temperature_c": 2
    json.loads: error; best guess: {'city': 'Paris', 'temperature_c': 2}
{"city": "Paris", "temperature_c": 21, "summary": "Sunny, li
    json.loads: error; best guess: {'city': 'Paris', 'temperature_c': 21, 'summary': 'Sunny, li'}
{"city": "Paris", "temperature_c": 21, "summary": "Sunny, light wind"}
    json.loads: parses; best guess: {'city': 'Paris', 'temperature_c': 21, 'summary': 'Sunny, light wind'}
```

`json.loads` fails on every piece but the last. The forgiving parser gives a best guess, and the
second piece shows the catch: the temperature reads 2 until the next token makes it 21. A partial
value is not just incomplete, it can be wrong. So show partial structured output as progress if
a person is watching, but validate it and act on it only once it is complete. If a program is
the only reader, do not stream it at all.

The same holds for any check that needs the whole answer. A guard on the model's output
([guide 11](11-prompt-injection-and-guardrails.md#guardrails-checks-around-the-model)) can only
judge what has arrived, and by the time it sees the whole answer, the user has already read it.
OpenAI's streaming guide notes that streaming "makes it more difficult to moderate the content
of the completions". The choices are to check as you go (a sentence at a time), to hold back the
last sentence or two until it passes, or not to stream answers that must be checked first.

### What streaming changes about errors

A normal request that fails returns an HTTP error status. A streamed request sent `200 OK` with
its first chunk, so a failure halfway cannot change the status. It arrives as an error event
inside the stream, or as a stream that simply stops. Anthropic's API documentation says so
directly: when streaming, "an error can occur after the API returns a 200 response". A streaming
client therefore has three endings to handle, not one: a clean finish (a `finish_reason`, then
`[DONE]`), an error event, and a stream that stops with neither. The last one must not be shown
as a complete answer.

A proxy between the client and the server can also collect the whole stream and pass it on at
the end, which looks exactly like no streaming. nginx, a common one, does this unless the
response carries the header `X-Accel-Buffering: no` or buffering is switched off in its
configuration.

## One request shape everywhere: the OpenAI-compatible API

`stream_timing.py` used the `openai` Python package, written for OpenAI's own service, to talk
to Ollama on your computer. One line made that work:

```python
client = OpenAI(base_url="http://localhost:11434/v1", api_key="unused")
```

Change only `base_url` and the same code talks to vLLM (`http://localhost:8000/v1` by default),
llama.cpp's server (`http://localhost:8080/v1`), many hosted providers, and **gateways** such as
LiteLLM: services or libraries that accept this one format and forward each request to whichever
provider or model you configure.

The format is OpenAI's **Chat Completions** API: a POST to `/v1/chat/completions` with a model
name, the list of role-tagged messages from
[guide 2](02-tokens-context-and-chat.md#a-chat-is-a-list-you-send-again-every-time), and
optional settings such as `max_tokens`, `temperature`, `tools` and `stream`. The reply carries
`choices[0].message`, a `finish_reason` and `usage`. It became the standard for a practical
reason: it was the first such API that a very large number of developers used, so client
libraries, frameworks, evaluation tools and chat front ends were written against it. A new
server that speaks it works with all of them on its first day.

"Compatible" means the shared core, not everything:

- **Each server implements a subset.** Ollama's documentation lists what it supports on this
  endpoint; for example, it ignores the API key, and it ignores `n`, the setting that asks for
  several answers to one request: ask for two and one comes back, with no error. The lists also
  go out of date. The same page marks log probabilities
  ([guide 10](10-sampling-and-logprobs.md)) as unsupported, and current versions return them.
  Test the feature you depend on against the server you will use.
- **What differs between servers lives outside the shared shape**: thinking controls, prompt
  caching, and a server's own settings such as Ollama's context window size (`num_ctx`). That is
  why the snippet in the next section uses Ollama's own API instead.
- **Providers have newer APIs of their own.** OpenAI recommends its Responses API, Anthropic has
  its Messages API, and both stream typed events. Chat Completions is the format that nearly
  everyone accepts, not the newest one.

In practice: write against the common shape, and keep provider-specific features behind one
function of your own, so that changing provider means changing one place.

## Many requests at once

Back to the eight colleagues. This snippet sends eight requests one after another, then all
eight at once, and prints when each saw its first text and when it finished. Every request asks
for exactly 200 tokens so that the runs compare fairly:

```python
# eight_at_once.py: eight requests one after another, then all eight at once
import json
import os
import threading
import time
import urllib.request

URL = os.environ.get("OLLAMA_URL", "http://localhost:11434") + "/api/chat"
TOPICS = ["bicycles", "tea", "maps", "clocks", "paper", "glass", "bridges", "salt"]


def ask(topic, results):
    body = {
        "model": "slop-qwen3-4b-instruct",
        "messages": [{"role": "user", "content": f"Write 300 words on the history of {topic}."}],
        "options": {"num_predict": 200, "num_ctx": 1024, "seed": 1},
    }
    request = urllib.request.Request(
        URL, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
    )
    start, first = time.perf_counter(), None
    with urllib.request.urlopen(request) as response:
        for line in response:  # Ollama's own API streams one JSON object per line
            chunk = json.loads(line)
            if first is None and chunk["message"]["content"]:
                first = time.perf_counter() - start
    results[topic] = (first, time.perf_counter() - start, chunk["eval_count"])


def run(label, at_once):
    results, start = {}, time.perf_counter()
    threads = [threading.Thread(target=ask, args=(topic, results)) for topic in TOPICS]
    for thread in threads:
        thread.start()
        if not at_once:
            thread.join()
    for thread in threads:
        thread.join()
    wall = time.perf_counter() - start
    tokens = sum(r[2] for r in results.values())
    print(f"{label}: all done after {wall:.1f} s, {tokens / wall:.0f} tokens/s in total")
    for topic in sorted(results, key=lambda t: results[t][1]):  # in the order they finished
        first, done, _ = results[topic]
        print(f"  {topic:9} first text after {first:5.2f} s, done after {done:5.2f} s")


ask("warm-up", {})  # load the model before timing anything
run("one after another", at_once=False)
run("all at once", at_once=True)
```

On a server with Ollama's default settings:

```text
one after another: all done after 11.8 s, 136 tokens/s in total
  clocks    first text after  0.14 s, done after  1.46 s
  tea       first text after  0.15 s, done after  1.47 s
  (six more, each done after 1.47 to 1.48 s)
all at once: all done after 11.1 s, 144 tokens/s in total
  clocks    first text after  0.19 s, done after  1.52 s
  salt      first text after  1.54 s, done after  2.88 s
  tea       first text after  2.90 s, done after  4.27 s
  bridges   first text after  4.29 s, done after  5.63 s
  bicycles  first text after  5.65 s, done after  7.00 s
  maps      first text after  7.02 s, done after  8.38 s
  paper     first text after  8.40 s, done after  9.74 s
  glass     first text after  9.76 s, done after 11.11 s
```

Sending them together changed nothing about the total: the server took them one at a time.
Ollama's documentation says so: the setting for how many requests one model works on at the same
time, `OLLAMA_NUM_PARALLEL`, defaults to 1 on most hardware. Extra requests wait in a queue of up
to 512, and past that Ollama answers with a `503` error.

Here are the same eight requests sent all at once to the same card with that setting at 4 and at
8. Each place a server keeps for one request in progress is called a **slot**:

| Slots | Last request's first text | All done | Each request's writing speed | Tokens per second, all requests | Memory on the card |
|---|---|---|---|---|---|
| 1 (the default) | 9.76 s | 11.1 s | 150 tokens/s | 144 | 2.72 GB |
| 4 | 2.45 s | 4.6 s | 93 tokens/s | 348 | 3.18 GB |
| 8 | 0.24 s | 3.8 s | 56 tokens/s | 424 | 3.86 GB |

Three things happened at once. The eighth person's wait for first text fell from almost ten
seconds to a quarter of a second. The card produced three times as many tokens per second in
total. And each request was written more slowly: 56 tokens per second instead of 150. The rest
of this section explains all three, and the memory column.

To try the larger settings yourself, set `OLLAMA_NUM_PARALLEL` for the Ollama server and restart
it; [Ollama's FAQ](https://docs.ollama.com/faq) shows how on each system. Keep `num_ctx` at
1,024 in the snippet, for a reason the memory column explains. Run the snippet twice and read
the second run: the first after a restart can include one-off setup.

### Why running requests together is nearly free

[Guide 12](12-running-models-locally.md#the-gpu-the-cpu-and-the-model-that-half-fits) showed
that each decode step reads every weight of the model from the card's memory, and that this
reading, not the arithmetic, sets the speed. For the course's model that is about 2.5 GB per
step, for a single token.

A server that works on eight requests at once runs them through the same step together. This is
called **batching**, and the requests in one step are a **batch**. The weights are read once per
step, and each weight is used for eight tokens' arithmetic instead of one. The card had
arithmetic to spare, so the step got only somewhat slower. From the table: alone, a step took
about 6.7 ms and made one token; with eight requests, a step took about 18 ms and made eight
tokens. Each request's steps were slower, and the card's output was about three times higher.

An analogy: a bus against taxis. The bus drives the route once for everyone on board, so the
road carries far more people, and each passenger arrives a little later than a taxi would have
taken them because the bus stops for others. It breaks down at the edges. Every step also reads
each request's own KV cache (the stored keys and values from guide 12), which grows with that
request's length, and at large batches the arithmetic itself becomes the limit. So the gain
shrinks as the batch grows. Batching also changes the order of the arithmetic slightly, which
is one reason a busy server does not return identical answers for identical requests
([guide 10](10-sampling-and-logprobs.md)).

### Static and continuous batching

Real requests have different lengths. The first servers batched them the simple way: start a
batch together and finish it together. That is **static batching**. Each letter below is one
request, each column one decode step:

```text
Static batching: a batch starts together and ends with its longest request
step     1 2 3 4 5 6 7 8 9 10 11 12
slot 1   A A A A A A A A . .  .  .     A needs 8 tokens
slot 2   B B B . . . . . . .  .  .     B is done after 3; its slot idles
slot 3   C C C C C . . . . .  .  .
slot 4   D D D D D D D D D D  .  .     everyone waits for D
         E, F and G wait for the next batch, which starts at step 11

Continuous batching: a finished request's slot is refilled at the next step
step     1 2 3 4 5 6 7 8 9 10 11 12
slot 1   A A A A A A A A G G  G  G
slot 2   B B B E E E E E E .  .  .
slot 3   C C C C C F F F F F  F  .
slot 4   D D D D D D D D D D  .  .
```

**Continuous batching** decides the batch again at every step: a finished request leaves at
once, and a waiting one takes its slot at the next step. Nobody waits for the longest request in
someone else's batch, and the slots stay busy. The idea, under the name iteration-level
scheduling, comes from a 2022 paper on a serving system called Orca. When Anyscale measured it
in 2023, continuous batching alone gave 8 times the throughput of simple static batching on the
same GPU, and up to 23 times with the memory management described next. Today it is the default
in llama.cpp's server, vLLM and the other servers built for many users.

```mermaid
flowchart LR
    R1["Request"] --> Q["Queue: waiting<br>for a free slot"]
    R2["Request"] --> Q
    R3["Request"] --> Q
    Q --> S["Scheduler, before every step:<br>finished requests leave,<br>waiting ones take their slots"]
    S --> G["One decode step on the GPU<br>for every request in the batch;<br>weights read once"]
    G -- "one new token<br>per request" --> S
    G --> O["Each token streamed<br>to its own client"]
```

### Memory is what limits the batch

Every request in progress needs its own KV cache. Guide 12 worked out the size for the course's
model: 147,456 bytes per token. The memory column of the table follows from that:

- One slot of 1,024 tokens: 2.72 GB on the card.
- Each further 1,024-token slot: 147,456 × 1,024 bytes, about 0.15 GB. Four slots were 0.46 GB
  more than one, against 0.45 GB for three more caches. Eight slots were 1.14 GB more, against
  1.06 GB for seven more caches: the server's working space grows a little too.
- Eight slots of 1,024 tokens took 3.86 GB, the same as one request with an 8,192-token window
  (3.87 GB in guide 12).

Ollama's FAQ puts it this way: parallel requests increase "the context size by the number of
parallel requests". That is why the snippet keeps `num_ctx` at 1,024. With the model's usual
window of 8,192 tokens, eight slots would want 64 times 147,456 × 1,024 bytes, about 9.7 GB, for
the cache alone. The trade is plain: **for the same memory, you choose between long windows for a
few requests and short windows for many.**

Reserving a full window for every slot wastes memory, because most requests are much shorter
than the window. vLLM's answer, called **PagedAttention**, borrows the way operating systems
handle memory: the cache is handed out in small fixed-size blocks as each request grows, so a
request holds only what it has used. Its authors measured that earlier systems wasted 60% to 80%
of their KV cache memory, against under 4% with blocks. Less waste means more requests per batch
and more throughput: 2 to 4 times that of earlier servers at the same latency, in their 2023
paper.

### Latency and throughput pull in different directions

**Throughput** is how much work the server finishes per second, counted in tokens or requests
across everyone. **Latency** is how long one request takes. The table shows the tension: going
from one slot to eight multiplied throughput by three, and slowed each request's writing from
150 to 56 tokens per second. NVIDIA's benchmarking guide describes the general shape: as more
requests run at once, total throughput rises while each user's speed falls; once the server's
batch is full, throughput stops rising and latency keeps growing, because new requests queue.

Which one to favour depends on who waits:

- **A chat window** needs a short time to first token and a writing speed above reading speed.
  56 tokens per second is still faster than anyone reads; a first word after ten seconds is not.
- **A batch job**, such as scoring a model on 500 test questions overnight, needs throughput.
  Nobody watches any single answer.

So state a latency target first (for example, first text within a second, and at least 20 tokens
per second for each user), then push throughput as high as it goes without breaking it. Serving
engineers call the requests per second that meet the target **goodput**.

### Ollama, llama.cpp and vLLM: what each is for

All three load a model and serve it over HTTP with an OpenAI-compatible endpoint. They are built
for different situations:

| | Ollama | llama.cpp's `llama-server` | vLLM |
|---|---|---|---|
| Built for | one person's computer, many models, easy downloads | one model, served lean, on modest hardware | many users on data-centre GPUs |
| Requests at once | 1 per model by default (`OLLAMA_NUM_PARALLEL`); a queue of 512, then `503` | a fixed number of slots (`--parallel`); continuous batching on by default | continuous batching with PagedAttention; as many as memory allows |
| Memory | loads and unloads models on demand, several at once if they fit | a context size set at start, shared among the slots | takes 90% of the card's memory at start by default, for weights and cache |
| Model files | GGUF, from its own library or Hugging Face | GGUF | mainly safetensors files from Hugging Face |

Ollama started as a friendly layer over llama.cpp and still runs it underneath for many models,
so the difference between the first two is mostly what is chosen for you. A rough rule:
**Ollama while you build and for one user; `llama-server` when a few people share one model on
modest hardware; vLLM (or a peer such as SGLang) when real traffic meets a server GPU.** Whatever
you run, test it with as many requests at once as you expect before you share it: one at a time
it will always look fine.

## Thinking models: paying in tokens for accuracy

A **thinking model** (or **reasoning model**) is trained to write out its working before the
answer, and that working is made of ordinary output tokens. Here is a hybrid build of Qwen3 4B
(`qwen3:4b-q4_K_M` in Ollama's library), which thinks or not on request (`"think": true` or
`false` in Ollama's API), asked two questions three times each on the same card:

| Question | Thinking | Tokens written | Seconds | Answers |
|---|---|---|---|---|
| "What is the capital of Australia? Answer in one word." | off | 3 to 4 | 0.1 to 0.2 | Canberra, all three |
| | on | 125 to 155 | 0.9 to 1.3 | Canberra, all three |
| "How many times does the letter r appear in the word 'strawberry'? Give just the number." | off | 2 to 26 | 0.2 to 0.3 | 4, 2, 2: wrong every time |
| | on | 372 to 724 | 2.8 to 5.3 | 3, all three |

On the first question, thinking bought nothing for about 40 times the tokens. On the second, it
turned three wrong answers into three right ones. The model reads "strawberry" as a few tokens,
not as letters ([guide 2](02-tokens-context-and-chat.md#tokens-the-pieces-the-model-reads)), and
in its working it spelled the word out and counted.

These two rows are the extremes, chosen to show both ends. Four other questions were tried the
same way, and on none of them did thinking turn a wrong answer into a right one, because the
answers were already right without it. Two were word problems with several steps, each ending
"give just the number" (or the name). With thinking off, the model ignored that instruction,
wrote its working into the answer itself, and was right all six times in 75 to 140 tokens. With
thinking on, it returned the bare answer, also right all six times, after 320 to 1,400 tokens
of working. A model does not need a thinking mode to reason step by step: any model reasons by
writing, and one that is allowed to show its steps in the answer gets much of the benefit. What
thinking mode adds is working that is longer, kept out of the answer, and done whether or not
the question calls for it.

What this means for serving:

- **Thinking tokens are output tokens.** They take decode time at the usual rate, they are billed
  as output (OpenAI's guide: they "are billed as output tokens"), and they fill the context
  window. Hosted APIs often hide them or show a summary, but you pay for all of them.
- **The visible answer starts late.** Thinking is written before the answer. With streaming, the
  working arrives in a field of its own (Ollama calls it `thinking`), and the time to the first
  word of the actual answer includes all of it: up to five seconds instead of a quarter of one,
  above.
- **Token limits must leave room.** A limit on output tokens counts the thinking too, and OpenAI
  warns that a request can run out "before any visible output tokens are produced". Its advice
  is to reserve at least 25,000 tokens while you experiment.
- **Controls differ by provider.** Some models switch thinking on or off, others take an effort
  level (low, medium, high) or a token budget. None of it is part of the shared Chat Completions
  shape.

Thinking pays on problems with several steps that can each go wrong: arithmetic, logic puzzles,
planning, tricky code. It is wasted on lookups, extraction, classification and small talk. Which
side a kind of request falls on is something to measure, as above, not to assume. Like the
choice of model (the last part of the next section), it is a decision to make per kind of
request, not once for the whole application.

## The habits around every model call

A model call is a slow, expensive network request to a service that is sometimes overloaded.
Treat it like any such dependency. (Retrying because the *output* was wrong is a different
matter, covered in [guide 7](07-structured-output.md#validate-then-retry-with-the-error).)

### Set a timeout, and size it

Without a timeout, a hung server hangs your program. Python's `urllib` waits forever by default,
and the `openai` package waits up to 10 minutes per attempt. Size the timeout from the latency
arithmetic: the longest time to first token you expect, plus the largest answer you allow divided
by the slowest writing speed you expect. A limit of 1,000 tokens on a server that slows to 30
tokens per second under load needs over 33 seconds. A 10-second timeout would cut off healthy
answers, and the retry would pay for them again.

Streaming helps here as well. Most HTTP clients have a **read timeout**: the longest wait for the
next piece of data. Without streaming, the server sends nothing until it is done, so the read
timeout has to cover the whole answer. With streaming, pieces arrive every few milliseconds, so a
read timeout of ten seconds fires only when the server has actually gone quiet. Streaming lets
you tell a long answer from a dead server.

### Retry with backoff and jitter, in one place

Some failures are worth a second attempt: `429` (too many requests), `503` and `529` (the server
is overloaded) and dropped connections. The standard pattern is **exponential backoff**: wait,
then double the wait after each failure, up to a cap. Add **jitter**, a random part of the wait,
so that a thousand clients that failed at the same moment do not all return at the same moment.
An offline sketch:

```python
# backoff.py: retry with exponential backoff and jitter, against a fake busy server
import random
import time


class Busy(Exception):
    """Stands for a 429 or 503: try again later."""


def flaky_call(attempt):
    if attempt < 3:  # busy for the first three attempts
        raise Busy
    return "answer"


def call_with_retries(call, max_attempts=5, base=0.5, cap=8.0):
    waited = 0.0
    for attempt in range(max_attempts):
        try:
            result = call(attempt)
            print(f"attempt {attempt + 1}: ok after {waited:.2f} s of waiting")
            return result
        except Busy:
            if attempt == max_attempts - 1:
                raise
            ceiling = min(cap, base * 2**attempt)  # 0.5, 1, 2, 4, 8, 8, ...
            delay = random.uniform(0, ceiling)  # anywhere below it: "full jitter"
            print(f"attempt {attempt + 1}: busy, waiting {delay:.2f} s (at most {ceiling:.1f})")
            time.sleep(delay)
            waited += delay


random.seed(4)
call_with_retries(flaky_call)
```

```text
attempt 1: busy, waiting 0.12 s (at most 0.5)
attempt 2: busy, waiting 0.10 s (at most 1.0)
attempt 3: busy, waiting 0.79 s (at most 2.0)
attempt 4: ok after 1.01 s of waiting
```

The ceiling doubles; the actual wait is anywhere below it. When the server sends a `Retry-After`
header, which says how long to wait, use that instead.

You rarely need to write this loop. The `openai` package already retries twice by default, on
`408`, `409`, `429`, every `5xx` status, dropped connections and timeouts, waiting about half a
second, then a second, with up to 25% jitter, and following `Retry-After`. Anthropic's SDK
documents the same list. Because timeouts are retried, a 60-second timeout can mean over three
minutes before your code hears about the failure. So retry in one layer only: a loop of three
around a client that already retries twice sends up to nine requests for one question, at
exactly the moment the provider is overloaded.

### When a retry is not safe

- **The call already did something.** In an agent, the model asked for a tool and your code sent
  an email; then the next model call failed. Retrying the whole step sends the email again.
  Retry the model call, not the action, and record which actions ran. An **idempotency key**, a
  unique id sent with a request so that the receiver can recognise a repeat and not act twice,
  is the usual tool for actions on other systems.
- **A timeout does not mean the work stopped.** The server may still be writing the answer, and
  a hosted API may bill you for it. The retry pays again and adds load.
- **Under overload, retries are more load.** Amazon's guide to retries puts it plainly: "When
  failures are caused by overload, retries that increase load can make matters significantly
  worse." Cap the attempts and back off.
- **Some errors never clear.** A `400` (a malformed request, or a prompt longer than the window)
  fails the same way every time. Anthropic's documentation adds that a `429` caused by a spent
  budget "keeps failing until access resumes".
- **A retry is a new sample.** It gives a different answer ([guide 10](10-sampling-and-logprobs.md)).
  If half of a streamed answer was already on screen, a retry starts over in different words, so
  clear the old text and say that the answer restarted.

### Limit how much you send at once

Hosted providers limit requests per minute and tokens per minute, per account, and answer a
`429` when you go over. A local server queues and then refuses. In both cases the fix on your
side is the same: a fixed number of requests in flight, not one per item in a list. This snippet
asks twenty questions with at most four out at any time, a timeout per attempt, and retries left
to the client:

```python
# many_questions.py: twenty questions, at most four in flight, each with a timeout
import asyncio
import time

from openai import AsyncOpenAI

client = AsyncOpenAI(base_url="http://localhost:11434/v1", api_key="unused", max_retries=2)
in_flight = asyncio.Semaphore(4)


async def ask(question):
    async with in_flight:  # waits here while four requests are already out
        reply = await client.chat.completions.create(
            model="slop-qwen3-4b-instruct",
            messages=[{"role": "user", "content": question}],
            max_tokens=60,
            timeout=60,  # seconds for each attempt; the client retries twice on its own
        )
        return reply.choices[0].message.content


async def main():
    questions = [f"In one short sentence: what is {n} squared?" for n in range(1, 21)]
    start = time.perf_counter()
    answers = await asyncio.gather(*(ask(q) for q in questions))
    print(f"{len(answers)} answers in {time.perf_counter() - start:.1f} s. The last: {answers[-1]}")


asyncio.run(main())
```

```text
20 answers in 1.5 s. The last: 20 squared is 400.
```

On a server with several slots, a handful of requests in flight gets most of the throughput the
table above showed, without flooding the queue or tripping a rate limit.

### Cancel what nobody will read

When a user presses stop or closes the page, close the connection to the model server too. Most
servers stop writing when their client disconnects, which frees the slot, but check yours. With
a one-slot Ollama server: a short request sent while a long answer was being written got its
first text after 3.89 s. When the client of the long answer closed its connection after one
second, the short request got its first text after 0.14 s. In a web app this takes one extra
step: your server must notice that its own client left and close the model connection in turn,
or the model keeps writing for nobody.

### Know what a request costs

Hosted APIs bill per token, input and output priced separately (guide 2 compared the two). With
round numbers for the arithmetic, $1 per million input tokens and $5 per million output tokens
(check your provider's current price list):

```text
answer from documents   3,000 in × $1/M + 300 out × $5/M    = $0.0030 + $0.0015 = $0.0045
with 1,000 thinking     3,000 in × $1/M + 1,300 out × $5/M  = $0.0030 + $0.0065 = $0.0095
at 20,000 requests a day: $90 a day without thinking, $190 with it
```

Count tokens per request in your logs (the `usage` field), multiply by the price, and multiply
by traffic. Retries, agent steps and thinking each multiply the count without adding a line to
your code.

### Send easy requests to a small model

Most applications get a mix of easy and hard requests, and a small model handles the easy ones
as well as a large one, faster and cheaper. **Routing** means choosing the model per request,
with rules or a small classifier. The RouteLLM project from LMSYS reported cost reductions of
over 85% on one benchmark against sending everything to GPT-4, "while still achieving 95% of
GPT-4's performance". Switching thinking on only for questions that need it, as in the table
above, is the same idea within one model.

## Common misconceptions

**"Streaming makes responses faster."** It makes the first words arrive sooner. The answer took
1.34 s without streaming and 1.30 s with it, and the first text came after 0.14 s instead of
1.34 s. If answers are slow because they are long, ask for shorter answers or use a faster
model; streaming only hides the wait.

**"Throughput and latency are the same goal."** Going from one slot to eight tripled the tokens
the card produced per second and cut each request's writing speed from 150 to 56 tokens per
second. A batch job wants the first; a chat window cares about the wait for the first word and
whether the text keeps up with reading. Pick a latency target, then push throughput as far as it
allows.

**"A local server that works for me will work for ten users."** Ollama works on one request per
model at a time unless configured otherwise, so the eighth of eight users waited almost ten
seconds for a first word. Allowing more at once costs memory, one context window per slot. Test
with the number of requests at once you expect before you share it.

**"Retrying a failed model call is always safe."** It can repeat an action an agent already
took, pay twice for an answer that was still being written, add load to a server that failed
because of load, and give a different answer from the first attempt. Retry only failures that
can clear (`429`, `503`, dropped connections), with backoff, in one layer, and never repeat an
action that has side effects without a way to recognise the repeat.

**"Thinking makes a model better, so switch it on everywhere."** On the capital of Australia it
cost 40 times the tokens for the same one-word answer, and of six questions tried it corrected
the answer to one. It pays on some problems with several steps, and costs time and money
everywhere else.

## Check yourself

1. Users say your document-answering endpoint "takes ages to start". Each request sends 6,000
   tokens of documents and gets about 100 tokens back. Which latency number is the problem, and
   what are the three places to look?

   <details><summary>Answer</summary>

   Time to first token. It is made of the queue, loading and prefill (plus the network). Check
   whether requests wait behind others, whether the model gets unloaded between requests (a cold
   start adds seconds), and the prompt: at a few thousand tokens per second, 6,000 tokens of
   documents take a second or more to read. Sending fewer, better documents shortens it.
   Streaming does little here, because the answer itself is short.

   </details>

2. A colleague measured that streaming did not reduce the total time and wants to remove it.
   What would the users lose?

   <details><summary>Answer</summary>

   The first words after a fraction of a second instead of after the whole answer, the ability
   to stop a wrong answer early (which also frees the server), and progress updates during long
   agent runs. The total was never supposed to change.

   </details>

3. Your client receives `200 OK`, then 40 chunks, then the connection closes without a
   `finish_reason` or `[DONE]`. What happened, and what should the client do?

   <details><summary>Answer</summary>

   The request failed partway. Once a stream has started, the status cannot change, so a
   failure arrives as an error event or a stream that stops. The client must treat the text as
   incomplete: not show or store it as a finished answer, tell the user, and retry from the
   start if retrying is safe, knowing that the retry will be worded differently.

   </details>

4. You set Ollama to eight requests at once and the card runs out of memory, though one request
   at a time fitted easily. Why, and what can you change?

   <details><summary>Answer</summary>

   Every slot gets its own KV cache for a full context window, so eight slots need eight
   windows' worth of cache. Fixes: a smaller window per request (`num_ctx`), fewer slots, or a
   smaller cache per token, for example the 8-bit KV cache from guide 12.

   </details>

5. With eight slots, each request was written at 56 tokens per second instead of 150, but the
   card's total rose from 144 to 424. Is the change an improvement for a chat assistant? For an
   overnight evaluation of 500 questions?

   <details><summary>Answer</summary>

   For the evaluation, clearly: it finishes in about a third of the time. For the chat
   assistant, usually yes: 56 tokens per second is still faster than people read, and nobody
   waits ten seconds in line for a first word. If each user needed a faster writing speed than
   that, you would cap the slots lower and accept more queueing under load.

   </details>

6. An agent's step asks the model for a tool call, runs it (the tool charges a customer's card),
   and then the next model call times out. Your wrapper retries the whole step. What goes wrong,
   and what should it do instead?

   <details><summary>Answer</summary>

   The step runs again and may charge the card a second time. Retry only the model call that
   failed, keep a record of which tool calls have run, and send an idempotency key with the
   charge so that the payment system can recognise a repeat.

   </details>

7. You wrap your model calls in a loop that retries three times. The provider has an outage.
   How many requests can each user question send, and what should you change?

   <details><summary>Answer</summary>

   Up to nine: the `openai` and Anthropic packages already retry twice on their own, so three
   outer attempts times three inner ones. Retry in one layer only, with backoff and jitter, and
   cap the attempts.

   </details>

8. Which of these deserve thinking switched on: pulling the invoice date out of an email,
   scheduling six meetings around everyone's constraints, replying to "thanks!"?

   <details><summary>Answer</summary>

   Only the scheduling problem: it has several steps that can each go wrong, so it is the one
   worth testing with thinking on and off. Extracting a date and replying to thanks gain
   nothing, and thinking would multiply their tokens and delay the first visible word.

   </details>

## Go deeper

- [LLM Inference Benchmarking: Fundamental Concepts](https://developer.nvidia.com/blog/llm-benchmarking-fundamental-concepts/),
  NVIDIA. Precise definitions of time to first token, inter-token latency and throughput, and
  how each moves as requests are added. Read it before you benchmark anything.
- [LLM Inference Handbook](https://handbook.modular.com/), Modular. A free online book on
  serving: the metrics, batching, and planning and running a deployment, in plain language. The
  best next step after this guide.
- [How continuous batching enables 23x throughput in LLM inference](https://www.anyscale.com/blog/continuous-batching-llm-inference),
  Anyscale, 2023. Static and continuous batching with clear pictures, and the measurements
  behind the numbers above.
- [vLLM: Easy, Fast, and Cheap LLM Serving with PagedAttention](https://vllm.ai/blog/2023-06-20-vllm),
  the vLLM team, 2023. PagedAttention explained with animations, in a blog post rather than a
  paper.
- [Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180),
  Kwon and others, SOSP 2023. The paper itself; sections 2 and 3 explain the memory problem
  readably. For anyone heading to Level 3's serving lab.
- [Orca: A Distributed Serving System for Transformer-Based Generative Models](https://www.usenix.org/conference/osdi22/presentation/yu),
  Yu and others, OSDI 2022. Where iteration-level scheduling (continuous batching) comes from;
  the introduction explains the problem without assuming a systems background.
- [Using server-sent events](https://developer.mozilla.org/en-US/docs/Web/API/Server-sent_events/Using_server-sent_events),
  MDN. The SSE format line by line and the browser side, for anyone building a streaming front
  end.
- [OpenAI compatibility](https://docs.ollama.com/api/openai-compatibility), Ollama. What
  Ollama's `/v1` endpoints support and what they leave out: the "compatible" caveat in detail.
- [Timeouts, retries, and backoff with jitter](https://builder.aws.com/content/3EumjoZascWd1oZiEgL8ORlv3qE/timeouts-retries-and-backoff-with-jitter),
  Marc Brooker, Amazon Builders' Library. The standard reference on choosing timeouts, when
  retries help and when they cause outages. Not about models, and all of it applies.
- [Reasoning models](https://developers.openai.com/api/docs/guides/reasoning), OpenAI. How
  reasoning tokens are counted, billed and limited, and the effort setting; useful whichever
  provider you use.

## Try it here

- [Lab 16](../labs/16-streaming.md) streams tokens and events from each framework and measures
  time to first token, the subject of the first half of this guide.
- [Lab 09](../labs/09-fastapi-streaming.md) streams an answer into the web app token by token,
  adds a token budget per session, and puts an OpenAI-compatible endpoint in front of an engine.
- [Lab 18](../labs/18-production-concerns.md) adds timeouts, retries, rate limits and a cost
  report, and [lab 34](../labs/34-model-routing.md) routes easy questions to a smaller model.
- `./slop vram` estimates each configured model's memory, cache included, and compares it with
  what is loaded and the budget: the room you have before giving each slot its own window.
- In Level 3, [lab 50](../labs/50-inference-serving.md) puts vLLM or `llama-server` against
  Ollama under load, and [lab 61](../labs/61-reasoning-mode-control.md) measures where thinking
  pays on a small model. The field guide's [Streaming](../field-guide/streaming.md),
  [Inference serving](../field-guide/inference-serving.md) and
  [Reasoning models](../field-guide/reasoning-models.md) pages are the reference for both.
