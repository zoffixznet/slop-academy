# Tools and agents: letting the model decide what to do next

*Level 2, about 30 minutes. It builds on [Tokens, the context window and what a chat really
is](02-tokens-context-and-chat.md) (a chat is a list of messages your code sends again on every
call) and [Getting data, not prose](07-structured-output.md) (JSON Schema, and why a schema
checks shape but not meaning).* The snippets need Ollama running with the course's chat model,
`slop-qwen3-4b-instruct` ("4B" below), and Python's standard library: run them with `uv run
python` from the checkout. The raw requests also use `curl` and `jq`. One table adds a smaller
model of the same family, `qwen3:1.7b` ("1.7B"; `ollama pull qwen3:1.7b`, about 1.4 GB).

## Why this matters

Ask the course's model something it cannot know from its training:

```text
[user]  Is it warmer in Lisbon or Oslo right now?
```

It answers honestly: "I can't provide real-time data on current temperatures for cities like
Lisbon or Oslo", and then describes the usual climate. No prompt can fix that. The model has
no way to look anything up.

Now send the same question with one extra field in the request: a short description of a
function called `get_weather`. The reply has no text at all. It holds two requests instead:
`get_weather(city="Lisbon")` and `get_weather(city="Oslo")`. Your code runs them and sends
back 19 and 4. The model then answers: "Lisbon is warmer than Oslo right now. The current
temperature in Lisbon is 19°C, while in Oslo it is 4°C."

That exchange is called **tool calling**. Put it in a loop and you have an **agent**. When the
course says its agent engines "call a `search_docs` tool", or a usage line reports
`2 tool call(s)`, this is what happened. It is also where a lot of confusion lives: who runs
the function, what the model can reach, why agents cost more, and why they sometimes do not
stop.

After this guide you can:

- say exactly what travels between your code and the model in a tool call, and who does what;
- write an agent loop with no framework in about thirty lines, with the limits it needs;
- choose between a fixed pipeline and an agent, knowing what each costs in calls, tokens and
  time;
- recognise how tool calling fails, especially on small models, and what helps.

## A tool is a function plus a description

Here is the `get_weather` tool from the example, exactly as the request carried it:

```json
{"type": "function", "function": {
  "name": "get_weather",
  "description": "Get the current temperature in a city, in degrees Celsius.",
  "parameters": {"type": "object", "required": ["city"],
                 "properties": {"city": {"type": "string", "description": "e.g. Paris"}}}}}
```

It has three parts: a name, a sentence on what the tool does, and a JSON Schema for its
arguments, the same kind of schema the structured-output guide built from a Python class. That
is everything the model ever learns about the tool. The function itself stays in your program:

```python
def get_weather(city):
    return {"Lisbon": 19, "Oslo": 4, "Cairo": 27}.get(city, f"no data for {city}")
```

A real one would call a weather service. A dictionary does the same job here and works offline.

So a **tool** is two things kept apart: a **definition** that the model reads, and an
**implementation** that your code runs. The model never sees the implementation, and it never
runs anything. What it can do is write a **tool call**: a structured request that names a tool
and gives its arguments, kept separate from the reply's text. Your code decides whether to run
it, runs it, and sends back the **tool result** as one more message. Anthropic's documentation
puts the contract in three sentences: "The model never runs anything on its own. It emits a
structured request, your code (or Anthropic's servers) runs the operation, and the result flows
back into the conversation."

An analogy: the model is a consultant on the phone who cannot touch your computer. They can
say "please look up the temperature in Lisbon and read it to me". You can do it or refuse, and
you read back whatever you choose. The analogy breaks in two places. A consultant remembers the
call, but the model remembers nothing between requests, so "reading it back" means sending the
whole conversation again with the result added. And a consultant might notice a wrong number;
the model takes whatever you send back as the truth. Send back 30 for Oslo instead of 4, and it
replies: "Oslo is warmer than Lisbon right now, with a temperature of 30°C compared to Lisbon's
19°C."

Three things follow:

- **The model's reach is exactly what your tools do.** If `get_weather` reads a dictionary, the
  model can read that dictionary and nothing else, whatever it asks for.
- **The definition is part of the prompt.** The name and the descriptions are all the model has
  to decide when to call a tool and what to pass. Anthropic's advice: "Tool definitions and
  specifications should be given just as much prompt engineering attention as your overall
  prompts."
- **Libraries write the definition for you.** PydanticAI, LangChain and Ollama's own Python
  client build it from a typed Python function and its docstring, the way Pydantic builds a
  schema from a class. Underneath, it is this JSON.

## One round trip on the wire

Here is the opening example as real requests to Ollama. The first sends the question and the
tool definition. Save the request as `request.json`:

```json
{
  "model": "slop-qwen3-4b-instruct", "stream": false,
  "messages": [{"role": "user", "content": "Is it warmer in Lisbon or Oslo right now?"}],
  "tools": [{"type": "function", "function": {
    "name": "get_weather",
    "description": "Get the current temperature in a city, in degrees Celsius.",
    "parameters": {"type": "object", "required": ["city"],
                   "properties": {"city": {"type": "string", "description": "e.g. Paris"}}}}}]
}
```

Then send it (`jq` only picks fields out of the response):

```sh
curl -s http://localhost:11434/api/chat -d @request.json | jq '{message, done_reason, tokens_in: .prompt_eval_count}'
```

```json
{
  "message": {
    "role": "assistant",
    "content": "",
    "tool_calls": [
      {"id": "KOI4JM2N...", "function": {"index": 0, "name": "get_weather", "arguments": {"city": "Lisbon"}}},
      {"id": "802EznFv...", "function": {"index": 1, "name": "get_weather", "arguments": {"city": "Oslo"}}}
    ]
  },
  "done_reason": "stop",
  "tokens_in": 170
}
```

Read it field by field:

- `content` is empty. The model wrote no answer, only requests.
- `tool_calls` holds two of them in one reply. Several calls in one turn are called **parallel
  tool calls**: the model needs both temperatures and neither depends on the other. Each call
  has an `id`. OpenAI and Anthropic make you quote it in the result, to match a result to its
  call; Ollama goes by the tool's name and the order of the results.
- `done_reason` is `"stop"`, the same as for a finished answer. On Ollama, the way to know the
  model wants a tool is that `tool_calls` is there.
- `tokens_in` is 170. The same question without the tool is 18. The definition, plus the
  instructions the server wraps around it, cost 152 tokens, and they are sent on every call.

Nothing has run yet. Your code now runs `get_weather` twice and sends a second request. It
holds the whole conversation so far: the question, the model's reply with its calls, and one
message with the `tool` role per result:

```json
"messages": [
  {"role": "user", "content": "Is it warmer in Lisbon or Oslo right now?"},
  {"role": "assistant", "content": "", "tool_calls": [
    {"function": {"name": "get_weather", "arguments": {"city": "Lisbon"}}},
    {"function": {"name": "get_weather", "arguments": {"city": "Oslo"}}}]},
  {"role": "tool", "tool_name": "get_weather", "content": "{\"city\": \"Lisbon\", \"temp_c\": 19}"},
  {"role": "tool", "tool_name": "get_weather", "content": "{\"city\": \"Oslo\", \"temp_c\": 4}"}
]
```

With the same `tools` field, the reply is the answer from the opening, 259 tokens in. The
results went back as text: whatever your function returns, you turn into a string.

```mermaid
sequenceDiagram
    participant C as Your code
    participant M as Model server
    C->>M: question + tool definitions
    M-->>C: tool calls: get_weather(Lisbon), get_weather(Oslo)
    Note over C: run get_weather twice: 19 and 4
    C->>M: question + the model's calls + two tool results + tool definitions
    M-->>C: "Lisbon is warmer than Oslo right now..."
```

### What the model saw, and what it wrote

The chat guide showed that the server pastes the message list into one long string before the
model reads it. Tools go into that string too. Here is the start of what the model read for
the first request, the system turn this model's chat template builds when tools are offered:

```text
<|im_start|>system
# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
{"type": "function", "function": {"name": "get_weather", "description": "Get the current [...]
</tools>

For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:
<tool_call>
{"name": <function-name>, "arguments": <args-json-object>}
</tool_call><|im_end|>
```

And here is what the model wrote, before the server turned it into `tool_calls`:

```text
<tool_call>
{"name": "get_weather", "arguments": {"city": "Lisbon"}}
</tool_call>
<tool_call>
{"name": "get_weather", "arguments": {"city": "Oslo"}}
</tool_call>
```

That is the whole trick. The model writes text in a format it was trained on, and the server
recognises the tags, parses the JSON inside and hands it to you as structured data. Tool
calling is text generation plus a parser. It works as well as the model's training on that
format, which is why some models are good at it, some are poor, and some cannot do it at all.

<details><summary>How to see both strings yourself</summary>

Adding `"_debug_render_only": true` to `request.json` makes Ollama return the string the model
would read instead of a reply (a debugging switch, so it may change between Ollama versions).
Sending that string to `/api/generate` with `"raw": true` skips both the chat template and the
tool-call parser, so you see the model's own text:

```sh
RENDERED=$(jq '. + {_debug_render_only: true}' request.json \
  | curl -s http://localhost:11434/api/chat -d @- | jq -r ._debug_info.rendered_template)
echo "$RENDERED"
jq -n --arg p "$RENDERED" '{model: "slop-qwen3-4b-instruct", prompt: ($p + "\n"), raw: true, stream: false}' \
  | curl -s http://localhost:11434/api/generate -d @- | jq -r .response
```

</details>

### The same round trip on other APIs

Every provider has the same three moves: definitions in the request, calls in the reply,
results in the next request. The field names differ:

| | Ollama `/api/chat` | OpenAI Chat Completions | Anthropic Messages |
|---|---|---|---|
| A tool | `{"type": "function", "function": {name, description, parameters}}` | the same | `{name, description, input_schema}` |
| A call | in `message.tool_calls`; arguments as a JSON object | in `message.tool_calls`; arguments as a JSON *string* | a `tool_use` block in `content`, with `id`, `name` and `input` |
| How you know | `tool_calls` is present | `finish_reason` is `"tool_calls"` | `stop_reason` is `"tool_use"` |
| A result | a message with role `tool` and `tool_name` | a message with role `tool` and `tool_call_id` | a `tool_result` block with `tool_use_id`, inside a `user` message |

Hosted providers also offer **server tools**, such as web search, that run on their side within
the same request. The exchange is the same; it just happens where you cannot see it.

## The agent loop in thirty lines

The opening question needed one round of calls. Here is one that needs a chain: "Is it warmer
where Ada lives or where Tom lives, and by how much?" The model cannot ask for any temperature
until it knows the cities, and it cannot know the cities until a second tool, `find_person`,
has answered. So the code has to go round more than once, and each time the model decides what
to do next from what it has just learned. That is an agent.

The loop, with no framework. Save it as `agent.py`:

```python
import json
import urllib.request

MODEL = "slop-qwen3-4b-instruct"
USAGE = {"model calls": 0, "tool calls": 0, "tokens in": 0, "tokens out": 0}  # running totals


def chat(messages, tools=None):
    """One call to the model. The server keeps nothing: the whole list goes every time."""
    body = {"model": MODEL, "messages": messages, "tools": tools or [], "stream": False,
            "think": False,  # some models write out their reasoning first unless told not to
            "options": {"num_predict": 500}}  # a length limit for each reply
    request = urllib.request.Request("http://localhost:11434/api/chat",
                                     data=json.dumps(body).encode())
    with urllib.request.urlopen(request) as response:
        data = json.load(response)
    USAGE["model calls"] += 1
    USAGE["tokens in"] += data["prompt_eval_count"]
    USAGE["tokens out"] += data["eval_count"]
    return data


def run_agent(messages, tools, functions, max_steps=6, verbose=True):
    """The agent loop: call the model, run the tools it asks for, repeat until it answers."""
    for step in range(1, max_steps + 1):
        data = chat(messages, tools)
        reply = data["message"]
        messages.append(reply)  # the model's turn, tool calls included, joins the history
        if verbose:
            print(f"model call {step}: {data['prompt_eval_count']} tokens in")
        calls = reply.get("tool_calls") or []
        if not calls:  # no tool call: this is the answer
            return reply["content"]
        for call in calls:
            name, args = call["function"]["name"], call["function"]["arguments"]
            USAGE["tool calls"] += 1
            try:
                result = functions[name](**args)  # YOUR code runs the tool, not the model
            except Exception as error:  # unknown tool or bad arguments: say so
                result = f"error: {error!r}"
            if verbose:
                print(f"  {name}({args}) -> {result}")
            messages.append({"role": "tool", "tool_name": name, "content": json.dumps(result)})
    return None  # out of steps: the caller decides what happens now
```

And the tools, in `weather.py` beside it:

```python
from agent import run_agent


# The tools are ordinary functions. Real ones would query a database and a weather service.
def find_person(name):
    return {"Ada": {"city": "Oslo"}, "Tom": {"city": "Lisbon"}}.get(name, f"no person {name}")


def get_weather(city):
    return {"Lisbon": 19, "Oslo": 4, "Cairo": 27}.get(city, f"no data for {city}")


FUNCTIONS = {"find_person": find_person, "get_weather": get_weather}
TOOLS = [
    {"type": "function", "function": {
        "name": "find_person",
        "description": "Look up a person in the address book. Returns the city they live in.",
        "parameters": {"type": "object", "required": ["name"],
                       "properties": {"name": {"type": "string", "description": "First name"}}}}},
    {"type": "function", "function": {
        "name": "get_weather",
        "description": "Get the current temperature in a city, in degrees Celsius.",
        "parameters": {"type": "object", "required": ["city"],
                       "properties": {"city": {"type": "string", "description": "e.g. Paris"}}}}},
]

if __name__ == "__main__":
    question = "Is it warmer where Ada lives or where Tom lives, and by how much?"
    answer = run_agent([{"role": "user", "content": question}], TOOLS, FUNCTIONS)
    print("answer:", answer if answer is not None else "(none: the step limit was reached)")
```

```text
model call 1: 248 tokens in
  find_person({'name': 'Ada'}) -> {'city': 'Oslo'}
  find_person({'name': 'Tom'}) -> {'city': 'Lisbon'}
model call 2: 319 tokens in
  get_weather({'city': 'Oslo'}) -> 4
  get_weather({'city': 'Lisbon'}) -> 19
model call 3: 383 tokens in
answer: Lisbon is warmer than Oslo. The temperature in Lisbon is 19°C, while in Oslo it is 4°C. The difference is 15°C.
```

Your wording will differ a little from run to run, because the model picks each token partly
at random; the numbers in the answer came out right in every run made for this guide.

Three model calls and four tool calls. Nobody wrote "look up the people, then the weather"
anywhere: the model chose each step from what the step before returned. And watch the input
grow, 248, 319, 383 tokens, because every call sends the whole history again, as the chat guide
showed. Over ten steps that adds up fast.

```mermaid
flowchart TD
    A["Send the messages and<br>the tool definitions"] --> B{"Does the reply<br>have tool calls?"}
    B -- no --> C["It is the answer: stop"]
    B -- yes --> D["Run each tool.<br>Append the reply and<br>one result per call"]
    D --> E{"Steps left?"}
    E -- yes --> A
    E -- no --> F["Stop without an answer:<br>report it, fall back or<br>hand it to a person"]
```

That is the general rule: **an agent is an ordinary chat model plus a loop in your code. Call
the model, run the tools it asks for, append the results, and repeat until it answers or a
limit stops it.** Simon Willison's one-line definition: "An LLM agent runs tools in a loop to
achieve a goal." Anthropic's description of the agents it sees in production: "They are
typically just LLMs using tools based on environmental feedback in a loop." Agent frameworks
run this same loop and add conveniences: definitions built from typed functions, argument
checks, retries, limits and tracing.

Three lines in the loop deserve a second look.

- **`except Exception`.** A bad call, such as a tool name that does not exist or a missing
  argument, becomes a tool result that says what went wrong, not a crash. The model reads it
  and can try again: the repair idea from the structured-output guide, inside the loop.
- **The line that calls `functions[name]`.** It runs whatever the model asked for, with the
  arguments it wrote, and those are only the model's attempt at your schema. The documentation
  in OpenAI's Python library says it directly: "the model does not always generate valid JSON, and
  may hallucinate parameters not defined by your function schema. Validate the arguments in your
  code before calling your function." For a tool that changes things (sends an email, deletes a
  record, spends money), check the arguments against your own rules first, or ask a person. A
  tool result can also carry text written by someone else, a web page or a document, that tries
  to steer the next call; [Prompt injection and
  guardrails](11-prompt-injection-and-guardrails.md) covers why that works.
- **`return None`.** Running out of steps is an outcome, not an answer. The caller has to decide
  what happens then. The next section shows why the limit has to be there at all.

## Stop conditions are not optional

The loop above stops when the model stops asking for tools. Nothing forces the model to stop
asking. Here is a search tool whose results come in pages, as many real APIs' results do, and
whose documents never answer the question. The same question, the same code, thirty runs at
the model's normal settings, with a generous limit of 60 model calls:

<details><summary>runaway.py: a search with forty pages of results</summary>

```python
from agent import USAGE, run_agent

ROOMS = ["reading room", "west wing", "children's room", "archive"]


def search_docs(query, page=1):
    """Forty pages of results, none of which answers the question."""
    return {"results": [{"text": f"Result {page}: the {ROOMS[page % 4]} was renovated."}],
            "page": page, "more_pages": True,
            "note": f"Showing page {page} of 40. Call again with page={page + 1} for more."}


TOOLS = [{"type": "function", "function": {
    "name": "search_docs",
    "description": "Search the library's documents. Results are paginated.",
    "parameters": {"type": "object", "required": ["query"],
                   "properties": {"query": {"type": "string"}, "page": {"type": "integer"}}}}}]

for run in range(1, 31):
    USAGE.update({key: 0 for key in USAGE})
    messages = [{"role": "system", "content": "Answer from the documents. Search them first, "
                                              "and be thorough."},
                {"role": "user", "content": "What year was the library's east wing built?"}]
    answer = run_agent(messages, TOOLS, {"search_docs": search_docs}, max_steps=60, verbose=False)
    print(f"run {run}: {USAGE['model calls']} model calls, {USAGE['tool calls']} searches, "
          f"{USAGE['tokens in']} tokens in" + ("" if answer is not None else ", hit the limit"))
```

</details>

```text
run 1: 2 model calls, 1 searches, 485 tokens in
run 2: 4 model calls, 3 searches, 1514 tokens in
run 3: 4 model calls, 3 searches, 1543 tokens in
run 4: 41 model calls, 40 searches, 89124 tokens in
run 5: 1 model calls, 0 searches, 182 tokens in
run 6: 41 model calls, 40 searches, 89004 tokens in
[...]
```

Twenty-five of the thirty runs ended within six model calls and between 182 and 2,698 input
tokens; a typical run took four calls and about 1,500 tokens. The other five read all forty
pages, one call per page: 41 model calls and about 89,000 input tokens each, sixty times a
typical run. The limit of 60 never fired, but only because the results said there were forty
pages. With `max_steps=6`, those five runs would have stopped after about 2,700 tokens, without an answer,
which the caller can report.

Nothing in the code changed between the cheap runs and the expensive ones. The model followed
the tool's own words, "Call again with page=2 for more", up to page 40 of 40. Had the results
said 400 pages, a loop without a limit would have kept going. Once the conversation outgrew the
context window, Ollama would have dropped the oldest messages without a word, as the chat guide
showed, and carried on; a hosted API charges for every one of those calls. A tool's result is
part of the prompt, so design results that do not invite an endless next step: return the best
few matches, and say that is all there is.

The real fix, though, is in the loop. Anthropic's guide to agents advises: "include stopping
conditions (such as a maximum number of iterations) to maintain control." The usual set:

- **A maximum number of model calls** (`max_steps` above). The first one to add.
- **A maximum number of tool calls**, since one model call can ask for several.
- **A token budget** for the whole run, which is what you pay for.
- **A time limit**, because a user is waiting.
- **The same call with the same arguments again**, a sign the model is stuck. It would not
  have caught the runaway above, where the page number changed each time.
- **A reply cut off at the length limit** (`done_reason` is `"length"` on Ollama). Its tool call
  may be half written.

When one fires, end the run with a status that says which, not an empty answer, so your logs
and your evals can tell "ran out of steps" from "answered" from "refused".

## Who decides the next step: pipelines and agents

There are two ways to combine a model with tools, and the difference is who chooses the steps.

- In a **pipeline**, your code fixes the steps in advance and calls the model for some of them.
  It is also called a **chain** or a **workflow**. RAG as [RAG from first
  principles](03-what-rag-is.md) built it is a pipeline: search with the question, then one
  model call with the results.
- In an **agent**, the model chooses the steps while it runs, from the tools you offer.

Anthropic draws the same line: "Workflows are systems where LLMs and tools are orchestrated
through predefined code paths. Agents, on the other hand, are systems where LLMs dynamically
direct their own processes and tool usage." The model is the same in both. Only the control
flow moved.

Here is the difference measured. Ten short pages about a town library, a keyword search over
them, and eight questions, each asked five times at the model's normal settings. The pipeline
always searches with the question, then asks the model once. The agent gets the same search as
a tool and decides for itself, under two system prompts: one says to use the tool, and one
says to always search first and to search again with other words if the passages do not
answer.

| Per question | Pipeline | Agent, "use the tool" | Agent, "always search" |
|---|---|---|---|
| Model calls | 1.00 | 1.43 | 1.83 |
| Searches | 1, run by code | 0.43 | 0.83 |
| Tokens in | 89 | 340 | 452 |
| Tokens out | 36 | 68 | 61 |
| Seconds | 0.35 | 0.61 | 0.62 |
| Right answers (of 35 checked) | 30 | 9 | 25 |

<details><summary>library.py and compare.py: the pages, the search and the measurement</summary>

```python
"""Ten short pages about a town library, and a keyword search over them."""
import re

PAGES = {
    "hours": "Opening hours. The library opens at 9:00 on weekdays and at 10:00 on Saturdays. "
             "It is closed on Sundays.",
    "history": "History. The main building opened in 1932. The east wing was added in 1974.",
    "children": "Children. The children's collection is in the east wing. Story time is every "
                "Wednesday at 16:00.",
    "borrowing": "Borrowing. Members may borrow up to 12 items at once. Books are lent for three "
                 "weeks and DVDs for one week.",
    "fees": "Late fees. A late book costs 20 cents a day, up to 5 euros per item. A late DVD costs "
            "1 euro a day.",
    "membership": "Membership. Membership is free for people who live in the town. Everyone else "
                  "pays 25 euros a year.",
    "printing": "Printing. Black-and-white prints cost 10 cents a page and colour prints 50 cents.",
    "rooms": "Rooms. The seminar room on the second floor seats 20 people and can be booked "
             "online up to 30 days ahead.",
    "archive": "Archive. The local history archive is in the basement of the main building. It is "
               "open on Tuesdays and Thursdays from 14:00 to 18:00.",
    "wifi": "Wi-Fi. Free Wi-Fi covers the whole building. The network is called TownLibrary-Guest.",
}
STOP = {"the", "a", "an", "is", "it", "of", "in", "on", "at", "to", "and", "for", "do", "does",
        "i", "my", "can", "how", "what", "when", "which", "much", "many", "was", "are", "you"}


def words(text):
    return {w for w in re.findall(r"[a-z0-9']+", text.lower()) if w not in STOP}


def search_docs(query, k=3):
    """The k pages sharing the most words with the query (pages sharing none are left out)."""
    scored = sorted(PAGES.items(), key=lambda page: -len(words(query) & words(page[1])))
    return [text for _, text in scored[:k] if words(query) & words(text)]
```

```python
import re
import time

from agent import USAGE, chat, run_agent
from library import search_docs

SYSTEM = ("You answer questions about the town library from its documents. "
          "If the documents do not say, say so.")
TOOLS = [{"type": "function", "function": {
    "name": "search_docs",
    "description": "Search the library's documents by keywords. Returns up to three passages.",
    "parameters": {"type": "object", "required": ["query"],
                   "properties": {"query": {"type": "string"}}}}}]

# (question, a pattern the right answer matches; None where any polite reply will do)
QUESTIONS = [
    ("How many items can a member borrow at once?", r"\b12\b"),
    ("How much does a colour print cost?", r"\b50\b"),
    ("When can I visit the archive?", r"(?s)Tuesday.*Thursday|Thursday.*Tuesday"),
    ("I live in the next town. Can I borrow DVDs, and for how long?", r"(?s)25.*week|week.*25"),
    ("I returned a book ten days late. How much do I owe?", r"€\s*2\b|\b2(\.00)? ?(euro|€)"),
    ("In what year was the part of the library that holds the children's collection added?",
     r"1974"),
    ("Where are the kids' books kept?", r"(?i)east wing"),
    ("Hi! What can you help me with?", None),
]


def pipeline(question):
    """Code decides the steps: search with the question, then one model call."""
    passages = "\n".join(f"- {p}" for p in search_docs(question))
    messages = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": f"Documents:\n{passages}\n\nQuestion: {question}"}]
    return chat(messages)["message"]["content"]


def agent(hint):
    """The model decides the steps: search, search again or just answer."""
    def answer(question):
        messages = [{"role": "system", "content": f"{SYSTEM} {hint}"},
                    {"role": "user", "content": question}]
        return run_agent(messages, TOOLS, {"search_docs": search_docs}, verbose=False) or ""
    return answer


SETUPS = {
    "pipeline": pipeline,
    "agent, 'use the tool'": agent("Use search_docs to find the pages you need; "
                                   "if a search misses, try other words."),
    "agent, 'always search'": agent("Always call search_docs before you answer. If the passages "
                                    "do not answer the question, search again with other words."),
}
RUNS = 5  # each question five times, at the model's normal settings
for name, answer in SETUPS.items():
    USAGE.update({key: 0 for key in USAGE})
    right, most, start = 0, 0, time.perf_counter()
    for _ in range(RUNS):
        for question, pattern in QUESTIONS:
            before = USAGE["tool calls"]
            reply = answer(question)
            most = max(most, USAGE["tool calls"] - before)
            right += bool(pattern and re.search(pattern, reply))
    n, checked = RUNS * len(QUESTIONS), RUNS * sum(1 for _, p in QUESTIONS if p)
    print(f"{name:23} per question: {USAGE['model calls'] / n:.2f} model calls, "
          f"{USAGE['tool calls'] / n:.2f} tool calls, {USAGE['tokens in'] / n:.0f} tokens in, "
          f"{USAGE['tokens out'] / n:.0f} out, {(time.perf_counter() - start) / n:.2f} s; "
          f"right {right}/{checked}; at most {most} tool calls for one question")
```

</details>

On this model and these questions, the pipeline won on every line:

- **Told to "use the tool", the agent mostly did not.** It searched for fewer than half the
  questions and answered the rest with "I don't have information about the cost of a colour
  print", without looking. The answer was one call away.
- **Told to always search, it searched for 33 of the 40 questions and got most answers
  right,** for five times the input tokens of the pipeline and nearly twice the time. The tool
  definition, sent with every call, is most of that.
- **It never searched a second time**, though the prompt invited it: at most one search for any
  question. The question about "kids' books" failed in all three setups, because the pages
  say "children's". The pipeline's one search had no way round that. The agent could have
  tried another word, and never did.

A larger model may well use the freedom better and search again where this one gave up; that
is worth measuring on your own questions. The costs remain either way: more calls, more tokens,
and a number of steps you cannot know in advance.

So the choice is not between a basic design and an advanced one. It is about who should decide
the next step:

| | Pipeline | Agent |
|---|---|---|
| Who picks the next step | your code | the model |
| Model calls per request | fixed and known | from one up to the step limit |
| Tokens and time | predictable | vary from run to run |
| Testing | each step on its own, with fixed inputs | whole runs, many times over |
| Handles | the paths you wrote | paths you did not foresee, if the model is good enough |

If you can write the steps down, write them down: a pipeline is cheaper, faster and easier to
test. Use an agent when the next step really depends on what the last one found and you cannot
list the paths in advance: following leads through logs and code while debugging, or the Ada
and Tom question with many people and many kinds of lookup. Anthropic's guide recommends
"finding the simplest solution possible, and only increasing complexity when needed. This might
mean not building agentic systems at all", and notes that "agentic systems often trade latency
and cost for better task performance". Many real systems are pipelines with one or two steps
where the model decides, such as a first call that picks which pipeline to run.

## How tool calling fails

Five prompts against the Ada and Tom tools, ten runs each at normal settings, on the course's
model and on the smaller one:

| Prompt | 4B | 1.7B |
|---|---|---|
| "What's the temperature in Cairo right now?" | right, 10 of 10 | right, 10 of 10 |
| "What is the capital of Norway?" (no tool needed) | answered without a call, 10 of 10 | answered without a call, 10 of 10 |
| "Is it warmer where Ada lives or where Tom lives, and by how much?" | right, 10 of 10 | no tool call at all, 10 of 10 |
| "What's the weather like?" (no city given) | asked which city, 10 of 10 | asked which city, 10 of 10 |
| "How warm is it in Lisboa right now?" (the tool knows "Lisbon") | wrong, 10 of 10 | wrong, 10 of 10 |

Simple, single calls went well on both. The failures are the useful part, and they fall into a
few kinds that you will meet on any model.

**No call: answering without looking.** The smaller model had `find_person` available and
replied: "I cannot determine the answer to this question without knowing where Ada and Tom
live. Please provide the cities where Ada and Tom reside." The agent in the library comparison
did the same with "I don't have information about...". A related failure: in one test, told to
always search first, the smaller model replied "I will search the documents to find the year
the library's east wing was built." and stopped. It announced a call and never made it.
Calling a tool is always the model's choice. Hosted APIs let you force one (`tool_choice` on
OpenAI and Anthropic); Ollama's chat API has no such setting, so a firm instruction or a
pipeline is what you have.

**Wrong arguments.** Chip Huyen's survey of agents sorts these into three kinds: a tool that
does not exist, a real tool with invalid arguments (missing, extra or of the wrong type), and a
real tool with valid but wrong values. "Lisboa" is the third kind. Both models called
`get_weather(city="Lisboa")`, got back "no data for Lisboa", and gave up. The 4B model even
wrote "there is no weather data available for Lisbon", so it knew the right name and did not
try it.

The fix was in the tool, not the model. Change only the error message, ten runs each:

```python
def get_weather(city):
    temps = {"Lisbon": 19, "Oslo": 4, "Cairo": 27}
    if city not in temps:
        return (f"error: unknown city {city!r}. Use the English name of the city. "
                f"Cities with data: {', '.join(temps)}.")
    return temps[city]
```

| Error message | 4B right | 1.7B right |
|---|---|---|
| `no data for Lisboa` | 0 of 10 | 0 of 10 |
| says what is wrong and what is valid | 10 of 10 | 5 of 10 |

With the helpful message, the 4B model called again with `Lisbon` every time. A tool's error
is a prompt for the next step: say what went wrong and what a valid input looks like.
Anthropic's guide to writing tools gives the same advice: write error responses that
"communicate specific and actionable improvements" rather than bare error codes.

**Loops**, covered above: a model that keeps calling because nothing tells it to stop.

**Errors that compound.** Every step is a chance to go wrong, and an agent takes many steps.
Huyen's arithmetic: "If the model's accuracy is 95% per step, over 10 steps, the accuracy will
drop to 60%." A small model that handles single calls well, as both did with Cairo, can still
fail a chain, as the 1.7B model did every time with Ada and Tom. Measure the tasks you care
about, on the model you will run, many times: one good run proves little.

### Every tool costs tokens on every call

The tool definitions go into the prompt of every call in the loop, used or not. Measured on the
first call of the Cairo question:

| Tools offered | Tokens in, first call | Right answers on three questions, 10 runs each |
|---|---|---|
| the 2 it needs | 241 | 30 of 30 |
| those 2 and 28 more (`get_forecast`, `get_humidity`, `find_hotel`, `send_email` and so on) | 2,056 | 30 of 30 |

The extra 28 tools changed nothing in the answers and made the input more than eight times
larger. On this model's 8,192-token context window, they take a quarter of the room before the
conversation starts, and they are sent again at every step of the loop. With dozens or hundreds
of tools, choosing among them also gets harder. A 2025 paper on this "prompt bloat", RAG-MCP, found that
giving the model only the few tools a search step picked, instead of the whole set, raised the
share of right tool choices from 13.62% to 43.13% on its benchmark and cut the prompt by more
than half. Anthropic reports seeing tool definitions take "134K tokens before optimization",
and OpenAI's guide suggests, as a soft rule, "fewer than 20 functions available at the start of
a turn". Offer the tools the task needs, with distinct names and clear descriptions.

## Common misconceptions

**"The model executes the tool, or has access to my system."** The model writes a request, as
text that the server parses. Your code runs it, or does not. The model's reach is exactly what
your tool functions can do, with the permissions your process has. That cuts both ways: a loop
that runs every call it is given hands the model whatever those functions can touch, so the
limits belong in the functions and in the loop, not in the prompt.

**"An agent is a different kind of model."** It is the same chat model with tool definitions
in the request and a loop in your code. The thirty lines above are an agent. Models are trained
to write tool calls well, and some are better at it than others, but "agent" names how you use
a model, not what it is.

**"Agents are the advanced, better version of a pipeline."** They are a trade. An agent can
follow paths you did not write, and it pays for that in model calls, tokens, time and
predictability. On the library questions, the pipeline was right more often, at a fifth of the
input tokens. Start with a pipeline, and let the model decide only the steps you cannot write
down in advance.

**"More tools make an agent more capable."** Each tool costs tokens on every call, and similar
tools make the choice harder. Twenty-eight unneeded tools above cost more than eight times the
input and bought nothing. A few well-described tools beat many vague ones.

## Check yourself

1. A colleague worries: "If we give the model a `cancel_order` tool, it could cancel orders on
   its own." What is true in that, and what is not?

   <details><summary>Answer</summary>

   The model cannot run anything: it can only ask, and your code decides whether to run the
   call. But if your loop runs every call it receives, then in practice the model can cancel any
   order the function can reach, with whatever arguments it writes, including ones steered by
   text in a tool result. So the control belongs in code: which tools exist, what each one may
   touch, checks on the arguments, and a person's confirmation before anything that cannot be
   undone.

   </details>

2. An Ollama reply has `"content": ""` and `"done_reason": "stop"`. Did the model fail to
   answer?

   <details><summary>Answer</summary>

   Not necessarily. Look for `tool_calls` in the message: a reply that only asks for tools has
   no text, and Ollama reports `"stop"` for it just as for a finished answer. (OpenAI would say
   `finish_reason: "tool_calls"`, Anthropic `stop_reason: "tool_use"`.)

   </details>

3. Your loop appends each tool result but forgets to append the model's reply that made the
   calls. What goes wrong?

   <details><summary>Answer</summary>

   The history now has results that answer no visible request. The model never sees what it
   asked for, so it may ask again or misread the results, and hosted APIs reject the request
   because a tool result must follow the call it answers (matched by its id). The assistant
   message with its tool calls has to go into the list before the results.

   </details>

4. Five tool definitions take 600 tokens. An agent run makes 6 model calls. How many input
   tokens do the definitions alone cost for the run, and what else grows at each step?

   <details><summary>Answer</summary>

   600 × 6 = 3,600 tokens, because the definitions are sent with every call. On top of that,
   every call resends the whole conversation so far: the question, each earlier reply with its
   calls, and every tool result. That part grows at each step, so later calls cost the most.

   </details>

5. For each task, pipeline or agent? (a) Summarise each incoming support ticket and tag it with
   one of six categories. (b) Find out why last night's batch job failed, given tools to read
   its logs, list recent code changes and read its configuration.

   <details><summary>Answer</summary>

   (a) A pipeline: the steps are the same for every ticket, so code can fix them; it is
   cheaper, faster and testable one step at a time. (b) An agent fits: what to read next depends
   on what the logs said, and you cannot list the paths in advance. Give it a step limit and a
   token budget, and read-only tools.

   </details>

6. In your logs, most agent runs take three model calls, but one in ten takes forty. Name three
   stop conditions to add and say what a run should return when one fires.

   <details><summary>Answer</summary>

   Any three of: a maximum number of model calls, a maximum number of tool calls, a token budget,
   a time limit, a check for the same call with the same arguments, and stopping on a reply cut
   off at the length limit. When one fires, return a result with a status that names it, such as
   "step limit reached", not an empty or made-up answer, so callers and evals can tell it from a
   real answer. Then look at the long runs: often a tool's output is inviting the next call.

   </details>

7. A small model calls `lookup_order(order_id="10442")`, gets back `not found`, and tells the
   user the order does not exist. The real id is `A-10442`. What do you change first?

   <details><summary>Answer</summary>

   The tool's error message: say what was wrong and what a valid id looks like, for example
   "error: no order '10442'. An order id is a letter, a hyphen and five digits, exactly as the
   customer wrote it." Describe the format and leave out a sample id: the structured-output
   guide showed a model copying an example id out of an error message. Measured above, a
   helpful message took the right answers from 0 of 10 to 10 of 10 on the course's model. Also
   describe the format in the parameter's description, so the first call is right.

   </details>

## Go deeper

- [Anthropic, "Building effective agents"](https://www.anthropic.com/engineering/building-effective-agents)
  (2024): the workflow and agent distinction, five common pipeline patterns, and when an agent
  is worth it. The best single read on choosing a design, for everyone.
- [Anthropic, "How tool use works"](https://platform.claude.com/docs/en/agents-and-tools/tool-use/how-tool-use-works):
  the tool-use contract, where tools run, the loop keyed on the stop reason, and when not to use
  tools. Short and precise, for readers who will use Claude.
- [OpenAI, "Function calling"](https://developers.openai.com/api/docs/guides/function-calling):
  the five-step flow, parallel calls, `tool_choice`, strict mode, and practical advice on naming
  and the number of functions. For anyone; most of it applies to every provider.
- [Ollama, "Tool calling"](https://docs.ollama.com/capabilities/tool-calling): single, parallel
  and multi-turn tool calls against a local model, in Python and JavaScript. For running the
  same loop on your own GPU.
- [Simon Willison, "I think 'agent' may finally have a widely enough agreed upon definition to
  be useful jargon now"](https://simonwillison.net/2025/Sep/18/agents/) (2025), with his
  follow-up [Designing agentic loops](https://simonwillison.net/2025/Sep/30/designing-agentic-loops/):
  a working definition, then what it takes to give an agent tools safely. For engineers who
  want the practical view.
- [Anthropic, "Writing effective tools for agents"](https://www.anthropic.com/engineering/writing-tools-for-agents)
  (2025): choosing which tools to build, naming, token-efficient results and error messages a
  model can act on. For when you design your own tools.
- [Chip Huyen, "Agents"](https://huyenchip.com/2025/01/07/agents.html) (2025): a long, clear
  survey of tools, planning, failure modes and how to evaluate agents. For readers who want the
  whole field in one sitting.
- [Yao et al., "ReAct: Synergizing Reasoning and Acting in Language Models"](https://arxiv.org/abs/2210.03629)
  (2022): the paper that interleaved a model's reasoning with actions and observations, the
  pattern behind most agent loops. For readers who want the origin.
- [Hugging Face Agents Course, "What are Tools?"](https://huggingface.co/learn/agents-course/unit1/tools):
  a free, hands-on unit that builds tool descriptions by hand and then from Python functions.
  For learners who like to code along.
- [Gan and Sun, "RAG-MCP: Mitigating Prompt Bloat in LLM Tool Selection"](https://arxiv.org/abs/2505.03275)
  (2025): what happens to tool selection as the list of tools grows, and one way around it. For
  readers building systems with many tools.

## Try it here

- Ask the same question of the course's pipeline and of one of its agents, and compare the last
  line of each, the LLM calls, tool calls, tokens and time:

  ```sh
  ./slop ask -e chain "What does an output validator do?"
  ./slop ask -e pydantic-ai "What does an output validator do?"
  ```

- See every search the agent asked for, with its arguments:

  ```sh
  ./slop ask -e pydantic-ai --json "What does an output validator do?" | jq '{status, usage, tool_log}'
  ```

- [The agent loop by hand](../field-guide/agent-loop.md) in the field guide runs this guide's
  loop against the APIs the course uses, with the full set of stop conditions, and
  [walkthrough: pydantic-ai](../field-guide/walkthroughs/pydantic-ai.md) follows one question
  through an agent engine step by step. [Lab 26](../labs/26-tool-calling-reliability.md)
  measures how reliably each local model calls the course's search tool, the number every agent
  lab rests on.
