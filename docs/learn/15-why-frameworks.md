# LangChain, LangGraph, PydanticAI and Google ADK: what each is and why there are four

*Level 2, about 35 minutes. Read it after [Tools and agents: letting the model decide what to do
next](13-tool-calling-and-the-agent-loop.md) and [Getting data, not prose: schemas, validation and retries](07-structured-output.md):
it assumes you know the agent loop (call the model, run the tool it asked for, send the result
back, repeat) and the three ways of asking a model for structured output.* The snippets need
Ollama running with the course's chat model, `slop-qwen3-4b-instruct`, and the packages the
course installs. Save them in one folder inside the checkout and run each one with `uv run
python`. The versions measured were LangChain 1.5, LangGraph 1.2, Pydantic AI 2.70 and Google
ADK 2.14.

## Why this matters

You have already written the two loops at the heart of an LLM application. The tools guide
wrote the agent loop: call the model, run the tool it asks for, send back the result, repeat.
The structured output guide wrote the repair loop: call, validate, send back the errors, try
again. Each was a few dozen lines of Python.

So here is a fair question. Why do four large libraries exist to do this, with more than a
thousand published versions between them, and why does this course teach all four?

Below, one small job is written six times: answer a customer's question from two passages of a
returns policy, and return a typed object holding the answer and the passages it used. First
with plain HTTP, then with LangChain (twice, because it has two styles), LangGraph, PydanticAI
and Google ADK. All six gave the same model the same instructions and passages, and got the
same answer back, give or take the wording. Then a small proxy cut the model's first reply in
half, the way a reply looks when it hits the length limit. Three of the six programs crashed.
Two quietly asked the model again and succeeded, and you would not have known unless you
counted the calls. LangGraph did exactly what its author had drawn, which here was to try again.

That is the whole guide in one paragraph. **A framework does not change what the model can do.
It changes how your code is organised around the model, and it makes decisions for you.**
Knowing which decisions is what lets you use a framework without being surprised by it.

After this guide you can:

- say what a framework saves you from writing, and what it costs you;
- describe each of the four in one sentence and recognise its programs;
- predict what each one does when a reply is broken, and find out what any framework sends;
- choose one for a given situation, or choose none.

## The job without a framework

Every program in this guide imports the same task. Save it as `task.py`:

```python
"""The shared task: answer a question from two passages and return a typed object."""

import os

from pydantic import BaseModel

MODEL = "slop-qwen3-4b-instruct"
OLLAMA = os.environ.get("OLLAMA", "http://localhost:11434")

PASSAGES = {
    "p1": "Items can be returned within 30 days of delivery, unused and in their original packaging.",
    "p2": "Refunds go to the original payment method within 5 business days of the return reaching our warehouse.",
}
QUESTION = "My order arrived 10 days ago. Can I still send it back, and how soon do I get my money?"

INSTRUCTIONS = (
    "Answer the question using only the passages. Reply with JSON with the keys "
    '"answer" (one or two sentences) and "sources" (the ids of the passages you used).'
)


def prompt():
    """The question and the passages as one user message."""
    passages = "\n".join(f"[{pid}] {text}" for pid, text in PASSAGES.items())
    return f"Passages:\n{passages}\n\nQuestion: {QUESTION}"


class Answer(BaseModel):
    answer: str
    sources: list[str]


# PydanticAI's "ollama:" models talk to Ollama's OpenAI-compatible API and read its address here.
os.environ.setdefault("OLLAMA_BASE_URL", f"{OLLAMA}/v1")
```

The instructions describe both fields in words. As the structured output guide showed, a schema
fixes the shape of the reply, and only the prompt tells the model what each field means.

Now the job with no framework at all: one HTTP request to Ollama, then validation. The schema
goes in the `format` field, which turns on **constrained decoding**: the server lets the model
produce only text that fits the schema. Save it as `raw.py`:

```python
import json
import urllib.request

from task import INSTRUCTIONS, MODEL, OLLAMA, Answer, prompt

body = {
    "model": MODEL,
    "messages": [{"role": "system", "content": INSTRUCTIONS},
                 {"role": "user", "content": prompt()}],
    "format": Answer.model_json_schema(),  # constrained decoding, as in the structured output guide
    "stream": False,
}
request = urllib.request.Request(f"{OLLAMA}/api/chat", data=json.dumps(body).encode())
with urllib.request.urlopen(request) as response:
    reply = json.load(response)["message"]["content"]
print(repr(Answer.model_validate_json(reply)))
```

```text
Answer(answer='Yes, you can still send it back because 10 days is within the 30-day return window. You will get your money within 5 business days of the return reaching our warehouse.', sources=['p1', 'p2'])
```

Eleven lines, not counting imports, and it works. Here is what you would add before shipping it
to real users:

- **A second provider.** Every vendor's API is shaped a little differently. Supporting two means
  translating between them (the table below).
- **Tools and the loop.** Turning a Python function into a JSON Schema the model can read, running
  the calls it makes, sending the results back, and stopping the loop when it runs too long.
- **Retries.** `raw.py` crashes on the first bad reply. Something has to catch that, decide
  whether to ask again, and say what was wrong.
- **Streaming.** Showing the answer while it is being written means reading the reply in pieces.
  Ollama sends one JSON object per line, OpenAI sends server-sent events, and a tool call's
  arguments can arrive split across several pieces.
- **A record of what happened.** Which prompts went out, how many calls, how many tokens, how long
  each took. The guide [Seeing inside a run: traces and spans](17-tracing-and-observability.md) covers this.
- **State that outlives one call.** A conversation's history, a run that waits until tomorrow for a
  person to approve a step, a run that carries on after the server restarts. The guide [Graphs,
  state and checkpoints: workflows that branch, pause and resume](16-graphs-state-and-checkpoints.md) covers this.

Here is how much the first item alone involves. The same tool call, in three APIs:

| | OpenAI (Chat Completions) | Anthropic (Messages) | Ollama (`/api/chat`) |
|---|---|---|---|
| The system prompt goes | in a message with role `system` | in a top-level `system` field | in a message with role `system` |
| The tool's schema is under | `parameters` | `input_schema` | `parameters` |
| A tool call arrives as | `tool_calls`, with `arguments` as a string of JSON | a `tool_use` block in `content`, with `input` as an object | `tool_calls`, with `arguments` as an object |
| The result goes back as | a `tool` message with the call's `tool_call_id` | a `tool_result` block inside a `user` message, with `tool_use_id` | a `tool` message with the `tool_name` |

None of it is hard. All of it is code that someone has to write, test and update when a vendor
changes its API. Every team that builds with language models writes these pieces. **A
framework** is a library in which someone has already written them, together with an opinion
about how your code should be organised around them. The opinion is why there is more than one.

An analogy: web frameworks. Flask, Django and FastAPI all speak the same HTTP, and none of them
can make a browser do anything new. They differ in how you organise request handlers, what
comes in the box and what they assume about your application. LLM frameworks are the same, with
the model's API in the place of HTTP. The analogy breaks in one important place. HTTP has been
stable for decades, while the APIs underneath LLM frameworks keep moving. OpenAI added tool
calling ("function calling") in June 2023, about eight months after LangChain's first release,
and schema-enforced output in 2024. Each change moved work from the frameworks into the APIs
and left the frameworks to reorganise around it.

## Why there are four

Each of the four was started at a different moment, by people for whom the existing options did
not fit:

- **October 2022, LangChain.** Harrison Chase's open-source side project, first published a month
  before ChatGPT. Models then took text and returned text: no tool calls, no structured output.
  LangChain supplied the missing pieces: templates for prompts, parsers for replies, "chains"
  that pass one step's output to the next, and connectors to models and data sources.
- **January 2024, LangGraph.** From the same team. Its launch post says LangChain's chains "are
  directed acyclic graphs": they run one way, start to finish. An agent is a loop, "running an
  LLM in a for-loop", and people wanted to control that loop, so LangGraph lets you write it as a
  graph.
- **Late 2024, PydanticAI.** From the team behind Pydantic, the validation library that all four
  frameworks, and the OpenAI and Ollama client libraries, depend on. Its documentation calls it a
  "typed, extensible agent loop", and it aims to give agents the feel FastAPI gave web APIs:
  type hints that do the work.
- **April 2025, Google ADK** (Agent Development Kit). Announced as "the same framework powering
  agents within Google products", with sessions, a developer web UI, evaluation and a path to
  deploying on Google Cloud. Version 2.0 added graph workflows because, in Google's words, "For
  production-grade reliability, you need full deterministic control over your application flow."

Since then they have grown towards one another. LangChain's agent now runs on LangGraph, ADK has
graphs, and PydanticAI has a graph library and durable execution (runs that survive a restart).
What still separates them is where each one starts: LangChain from integrations (connectors to
models and data stores), LangGraph from control flow, PydanticAI from types, and ADK from a
runtime (a service that runs agents and stores their conversations). The next four sections take
them in that order.

## LangChain: building blocks joined into a pipeline

Save this as `lc_chain.py`:

```python
from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate

from task import INSTRUCTIONS, MODEL, OLLAMA, Answer, prompt

model = init_chat_model(f"ollama:{MODEL}", base_url=OLLAMA)
template = ChatPromptTemplate.from_messages([("system", INSTRUCTIONS), ("user", "{prompt}")])
chain = template | model.with_structured_output(Answer)
print(repr(chain.invoke({"prompt": prompt()})))
```

```text
Answer(answer='Yes, you can still send it back because 10 days is within the 30-day return window. You will get your money within 5 business days of the return reaching our warehouse.', sources=['p1', 'p2'])
```

Read it as three blocks. `ChatPromptTemplate` turns a dictionary of values into a list of
messages. `init_chat_model` returns a chat model for the provider named before the colon.
`with_structured_output(Answer)` wraps that model so that it returns an `Answer` instead of
text. Each block is a **Runnable**: an object with the same few methods, `invoke` for one input,
`stream` for output in pieces and `batch` for many inputs. Because every block has the same
methods, the `|` operator can join them into a pipeline in which each block's output is the next
block's input. That notation is **LCEL**, the LangChain Expression Language.

The model string is where the provider table above disappears. `"ollama:..."` becomes
`"anthropic:..."` or `"openai:..."` (with that provider's package installed) and the rest of
the program stays the same. LangChain's documentation lists "1000+ integrations": chat models,
embedding models, vector stores, document loaders and tools. That catalogue is its main
strength.

LangChain also has a prebuilt agent, which runs the tools guide's loop for you. With no tools
it answers in one call. Save as `lc_agent.py`:

```python
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model

from task import INSTRUCTIONS, MODEL, OLLAMA, Answer, prompt

model = init_chat_model(f"ollama:{MODEL}", base_url=OLLAMA)
agent = create_agent(model, system_prompt=INSTRUCTIONS, response_format=Answer)
result = agent.invoke({"messages": [("user", prompt())]})
print(repr(result["structured_response"]))
```

Same answer. Underneath, though, this one offered the model a tool named `Answer` and took its
arguments, where the pipeline used constrained decoding: 270 input tokens against 124. Pass it
tools (`tools=[...]`) and `create_agent` runs the full agent loop. It is built on LangGraph, the
next section.

**Use it when** your application has a standard shape (retrieve then answer, or the plain
tool-calling loop) and you want connectors to many providers and data stores. **Watch for** the
layers: the more you customise, the more of LangChain you have to learn.

## LangGraph: draw the control flow as a graph

Start with the picture. Here is a retry loop drawn as a graph: one step that calls the model, and
a decision after it.

```mermaid
flowchart LR
    S([start]) --> G["generate:<br>call the model"]
    G --> R{"a valid Answer,<br>or 3 attempts?"}
    R -- no --> G
    R -- yes --> E([end])
```

LangGraph runs pictures like this. Four terms:

- **State**: one object that every step reads and updates. Here it holds the messages so far, the
  answer (if there is one yet) and the number of attempts.
- **Node**: a Python function that receives the state and returns the fields it changed.
- **Edge**: which node runs next.
- **Conditional edge**: a function that looks at the state and picks the next node: an `if` drawn
  as an arrow.

Save as `lg_graph.py`:

```python
from typing import TypedDict

from langchain.chat_models import init_chat_model
from langgraph.graph import END, START, StateGraph

from task import INSTRUCTIONS, MODEL, OLLAMA, Answer, prompt

model = init_chat_model(f"ollama:{MODEL}", base_url=OLLAMA)
structured = model.with_structured_output(Answer, include_raw=True)  # errors come back as data


class State(TypedDict):
    messages: list
    answer: Answer | None
    attempts: int


def generate(state: State) -> dict:
    out = structured.invoke(state["messages"])
    if out["parsing_error"]:
        retry = [out["raw"], ("user", f"Invalid reply: {out['parsing_error']}. Send corrected JSON.")]
        return {"messages": state["messages"] + retry, "attempts": state["attempts"] + 1}
    return {"answer": out["parsed"], "attempts": state["attempts"] + 1}


def route(state: State) -> str:
    return END if state["answer"] or state["attempts"] >= 3 else "generate"


graph = StateGraph(State)
graph.add_node(generate)
graph.add_edge(START, "generate")
graph.add_conditional_edges("generate", route)
app = graph.compile()
start = {"messages": [("system", INSTRUCTIONS), ("user", prompt())], "answer": None, "attempts": 0}
print(repr(app.invoke(start)["answer"]))
```

Read the bottom half against the picture. `add_node` adds the box, `add_edge(START, ...)` the
first arrow, and `add_conditional_edges` the diamond: after `generate` finishes, LangGraph calls
`route` and goes wherever it points, back to `generate` or to `END`. `include_raw=True` makes the
model wrapper hand back a parse failure as data instead of raising it, so the graph can route on
it. The bound is yours to write: `route` counts attempts. LangGraph's own step limit, in the
version measured, is 10,007 steps, so a loop without a bound of your own could make thousands of
model calls before anything stopped it.

It prints the same answer as before, after one call. It is also five times as long as the
pipeline, and for this job that buys almost nothing; an `if` in a `for` loop would do. The graph
pays off when the flow has many branches and when runs have to stop and start again. Because
every step reads and writes one state object, LangGraph can save that state after each step (a
**checkpoint**). A run can then wait for a person to approve the next step, or pick up after a
crash from the last step that finished. That is the subject of the guide "Graphs, state and
checkpoints", and it is the reason LangGraph's documentation calls it "a low-level orchestration
framework and runtime for long-running, stateful agents".

An analogy: a flowchart that runs, with an autosave after every box. It breaks down in one
place: the boxes are ordinary Python functions, and anything a box does outside the state (send
an email, write a file) is not undone by going back to a save, and can happen twice if the box
runs again when the run resumes.

Now the relationship people most often get wrong. LangGraph does not replace LangChain, and the
two are not rivals. They are two layers from the same company:

```mermaid
flowchart TD
    YOU["Your code"] --> AGENT["LangChain create_agent:<br>a prebuilt agent"]
    YOU --> LG["LangGraph:<br>graphs, state, checkpoints"]
    YOU --> CHAIN["LangChain pipelines (LCEL)"]
    AGENT -->|"is a graph run by"| LG
    LG -->|"nodes often call"| MODELS["LangChain chat models"]
    CHAIN --> MODELS
    MODELS --> API["Provider APIs:<br>Ollama, OpenAI, Anthropic, ..."]
```

The node above calls a LangChain chat model, which is common, but LangGraph does not require
LangChain: a node could send `raw.py`'s request instead. Their joint 1.0 announcement puts the
split plainly: LangChain "is the fastest way to build an AI agent", and LangGraph is "a lower
level framework and runtime, useful for highly custom and controllable agents".

**Use it when** the control flow is the hard part: branches, loops, steps a person must approve,
runs that last longer than one request. **Watch for** the extra design work: you decide what goes
in the state and draw every path, including how each loop ends.

## PydanticAI: an agent is a typed object

Save as `pai.py`:

```python
from pydantic_ai import Agent

from task import INSTRUCTIONS, MODEL, Answer, prompt

agent = Agent(f"ollama:{MODEL}", instructions=INSTRUCTIONS, output_type=Answer)
result = agent.run_sync(prompt())
print(repr(result.output))
print(result.usage)
```

```text
Answer(answer='Yes, you can still return the item since it has been less than 30 days since delivery. You will receive a refund to your original payment method within 5 business days of the return reaching our warehouse.', sources=['p1', 'p2'])
RunUsage(input_tokens=279, output_tokens=73, requests=1)
```

(It also prints a banner suggesting you turn on tracing; `PYDANTIC_AI_NO_BANNER=1` hides it.)

The agent is one object, and it is typed. `Agent(..., output_type=Answer)` is an
`Agent[None, Answer]`, so your editor and type checker know that `result.output` is an `Answer`
before the program runs. The same idea runs through the rest of the library:

- **Tools are typed functions.** Decorate a function with `@agent.tool`, and its type hints become
  the tool's schema and its docstring the description. Pydantic validates the model's arguments
  before your function runs, and a validation error goes back to the model as a request to try
  again.
- **Dependencies are typed too.** A database connection or the current user's id travels into
  tools through a typed `deps` object, not a global variable, so a test can pass in a fake one.
- **Tests need no model.** Its `TestModel` and `FunctionModel` stand in for the LLM, so you can
  run an agent's code paths offline.

Under the hood it did not use `format`. It offered the model a tool called `final_result` and
required the model to call it. That is PydanticAI's default, which it calls "tool output";
`NativeOutput(Answer)` asks for constrained decoding instead, and `PromptedOutput` describes the
schema in the prompt. Whichever you choose, the reply is validated, and a failure is sent back to
the model, as the experiment with a broken reply shows further down.

**Use it when** you write typed Python, want validation and retries to be the default, and want
to test agent code without a model. **Watch for** a smaller catalogue of integrations than
LangChain's.

## Google ADK: agents in a runtime

Save as `adk_app.py`:

```python
import asyncio

from google.adk.agents import LlmAgent
from google.adk.models.lite_llm import LiteLlm
from google.adk.runners import InMemoryRunner
from google.genai import types

from task import INSTRUCTIONS, MODEL, OLLAMA, Answer, prompt

agent = LlmAgent(name="answerer", model=LiteLlm(model=f"ollama_chat/{MODEL}", api_base=OLLAMA),
                 instruction=INSTRUCTIONS, output_schema=Answer, output_key="answer")
runner = InMemoryRunner(agent=agent, app_name="returns")


async def main():
    session = await runner.session_service.create_session(app_name="returns", user_id="u1")
    message = types.Content(role="user", parts=[types.Part(text=prompt())])
    async for event in runner.run_async(user_id="u1", session_id=session.id, new_message=message):
        print("event from", event.author)
    session = await runner.session_service.get_session(
        app_name="returns", user_id="u1", session_id=session.id)
    print(repr(Answer.model_validate(session.state["answer"])))


asyncio.run(main())
```

```text
event from answerer
Answer(answer='Yes, you can still send it back because 10 days is within the 30-day return window. You will get your money within 5 business days of the return reaching our warehouse.', sources=['p1', 'p2'])
```

That is a lot of ceremony for one model call, and the ceremony is the point. Four pieces:

- **The agent** (`LlmAgent`, also exported as `Agent`) describes what to do: the model, the
  instruction, the tools, any sub-agents it can hand work to, the output schema.
- **The runner** runs agents. It is the part that would sit behind a web server.
- **The session service** stores sessions. A session is one conversation: its history, kept as a
  list of events, and a `state` dictionary. `output_key="answer"` told the agent to save its
  reply into that dictionary. It is saved as a plain dictionary, not an `Answer`, because in
  production a session lives in a database. That is why the last line validates it again.
- **Events.** Everything that happens (a model reply, a tool call, a change to the state) is an
  event, and `run_async` hands you each one as it happens.

ADK assumes from the start that you are building an agent service: many users, many sessions,
stored and served. It comes with the tools for that. `adk web` opens a browser UI where you
chat with your agent and inspect every event, `adk eval` runs evaluation sets, and `adk deploy`
targets Google Cloud (Cloud Run, Vertex AI Agent Engine or GKE). It runs Gemini models directly.
Other models go through LiteLLM, a separate library that translates one request format into
each provider's API; that is the `LiteLlm(...)` wrapper in the program above.

**Use it when** you want sessions, a development UI, evaluation and a deployment path in one
package, especially on Google Cloud or with Gemini. **Watch for** the size: the most concepts to
learn of the four, a translation layer in between for non-Google models, and two things it
sends that you did not ask for (the next section).

## What a framework costs

You pay for the code you do not write. Here are the programs you have just met, side by side,
measured with a logging proxy that records every request a program sends to Ollama and every
reply it gets:

| Program | Lines without imports | HTTP requests | How it asked for the shape | What it added | Input tokens |
|---|---|---|---|---|---|
| `raw.py` | 11 | 1 | `format` (constrained decoding) | nothing | 124 |
| LangChain pipeline | 4 | 1 | `format` | nothing | 124 |
| LangChain `create_agent` | 4 | 1 | a tool named `Answer` | the tool's definition | 270 |
| LangGraph | 21 | 1 | `format` (through LangChain) | nothing | 124 |
| PydanticAI | 4 | 1 | a tool named `final_result`, which the model must call | the tool's definition | 279 |
| Google ADK | 12 | 2 | `format` | a sentence in the system prompt; a second request asking Ollama about the model | 137 |

<details><summary>proxy.py: the logging proxy, and how to run a program through it</summary>

```python
"""A logging proxy for Ollama. Point a program at http://127.0.0.1:11435 instead of
http://localhost:11434, and every request and reply is appended to requests.jsonl. Start it
with BREAK=1 and the first chat reply is damaged on its way back, as if the model had been cut
off at the length limit."""

import json
import os
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

OLLAMA = "http://localhost:11434"
LOG = os.environ.get("LOG", "requests.jsonl")
nothing_to_break = not os.environ.get("BREAK")


def damage(path, raw):
    """Cut the reply's text, or a tool call's arguments, in half."""
    if path.endswith("/api/chat"):  # Ollama's own API: one JSON object per line
        lines = [json.loads(line) for line in raw.decode().splitlines() if line.strip()]
        calls = [call for line in lines for call in line["message"].get("tool_calls", [])]
        if calls:  # this API sends tool arguments already parsed: drop the last one instead
            calls[0]["function"]["arguments"].popitem()
        else:  # keep half of the text, sent as one final piece
            text = "".join(line["message"]["content"] for line in lines)
            lines[-1]["message"]["content"] = text[: len(text) // 2]
            lines = lines[-1:]
        return "".join(json.dumps(line) + "\n" for line in lines).encode()
    body = json.loads(raw)  # the OpenAI-compatible API: one JSON object
    message = body["choices"][0]["message"]
    if message.get("tool_calls"):
        function = message["tool_calls"][0]["function"]
        function["arguments"] = function["arguments"][: len(function["arguments"]) // 2]
    else:
        message["content"] = message["content"][: len(message["content"]) // 2]
    return json.dumps(body).encode()


class Proxy(BaseHTTPRequestHandler):
    def do_POST(self):
        self.relay("POST", self.rfile.read(int(self.headers.get("Content-Length", 0))))

    def do_GET(self):
        self.relay("GET", None)

    def relay(self, method, body):
        global nothing_to_break
        request = urllib.request.Request(OLLAMA + self.path, data=body, method=method,
                                         headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request) as response:
            status, kind, raw = response.status, response.headers["Content-Type"], response.read()
        damaged = self.path.endswith(("/api/chat", "/chat/completions")) and not nothing_to_break
        if damaged:
            nothing_to_break, raw = True, damage(self.path, raw)
        with open(LOG, "a") as log:
            log.write(json.dumps({"path": self.path, "request": json.loads(body) if body else None,
                                  "reply": raw.decode(), "damaged": damaged}) + "\n")
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def log_message(self, *args):  # keep the terminal quiet
        pass


ThreadingHTTPServer(("127.0.0.1", 11435), Proxy).serve_forever()
```

Start it in one terminal with `uv run python proxy.py` (or `BREAK=1 uv run python proxy.py`),
run a program in another with `OLLAMA=http://127.0.0.1:11435 uv run python pai.py`, then read
what went out:

```sh
jq -r '.path, (.request.messages[]? | "  \(.role): \(.content)"), "  format: \(.request.format != null), tools: \([.request.tools[]?.function.name])"' requests.jsonl
```

</details>

The table shows four kinds of cost.

**Hidden prompts and calls.** Nobody told ADK to change the system prompt, yet the model read
this at the end of it:

```text
You are an agent. Your internal name is "answerer".
```

ADK's second request went to `/api/show`, Ollama's endpoint that describes a model. LiteLLM
sent it to learn what the model supports. It is harmless here, and it is still a call to your server
that appears nowhere in your code.

PydanticAI did not use `format` at all. It turned `Answer` into a tool called `final_result`,
described as "The final response which ends this conversation", and told the server the model
must call a tool. That more than doubled the input: 279 tokens against 124. LangChain's two
styles disagreed with each other: the pipeline used constrained decoding, the prebuilt agent a
tool. All three LangChain-based programs also asked Ollama to stream the reply, although the
code called `invoke` and never `stream`. None of these choices is wrong; the structured output
guide measured all three ways of asking for a shape. Each is a decision you did not make and
will not see unless you look. Hamel Husain, a practitioner
who teaches LLM evaluation, made this point in a 2024 post with a blunt title, and gave this
advice: "A framework agnostic way to see API calls is to setup a proxy that logs your outgoing
API requests." That is what `proxy.py` above does.

**Indirection.** When something goes wrong, the error comes from code you did not write. When
the broken reply in the next section reached each program, the traceback (the chain of function
calls that led to the error) was 2 calls deep for `raw.py`, 10 for LangChain and 66 for ADK, 61
of them inside installed packages.

**Churn.** All four frameworks shipped a new major version between October 2025 and June 2026:
LangChain and LangGraph 1.0 in October 2025, Google ADK 2.0 in May 2026 and Pydantic AI 2.0 in
June 2026. PyPI lists 535 versions of `langchain` since October 2022. ADK 2.0's own upgrade
notes warn that some 1.x customisations are now "silently ignored". Code written against a
framework has to be kept up with it.

**Weight.** A framework is code your program loads before it does anything. In these runs,
`raw.py`'s imports took about 0.05 seconds. LangChain's and PydanticAI's took about half a
second each. ADK's took a little under a second, and then LiteLLM, which ADK loads when the
first model call is made, added more than 3 seconds and about 200 MB of memory. That matters
for a command-line tool or a function that starts fresh on every request, and hardly at all for
a server that starts once.

LangChain's founder, Harrison Chase, looking back on its first three years, lists the
complaints of 2023 his team could fix, such as "preventing breaking changes, making hidden
prompts explicit," and then the one that was harder: "people wanted more control." In his
words, "The same high level interfaces in langchain that made it easy to get started were now
getting in the way." That trade, ease at the start against control later, runs through every
framework in this guide.

## The same failure in each framework

Now the experiment from the opening. The proxy cut each program's first reply in half. Where the
reply arrived as text, the text was cut. Where Ollama sends tool arguments already parsed (the
`create_agent` case), the proxy dropped the last argument instead. Here is what each program did
on its own, with the code exactly as shown above:

| Program | What happened | Model calls |
|---|---|---|
| `raw.py` | `ValidationError: Invalid JSON: EOF while parsing a string`; the program stopped | 1 |
| LangChain pipeline | `OutputParserException`; the program stopped | 1 |
| LangChain `create_agent` | sent the error back to the model as the tool's result, ending "Please fix your mistakes."; the second reply was valid | 2 |
| LangGraph | followed the edge drawn above: the error went into the messages, `generate` ran again, the second reply was valid | 2 |
| PydanticAI | sent the validation error back to the model as the result of `final_result`; the second reply was valid | 2 |
| Google ADK | `ValidationError`, raised from inside the run while saving the reply to the session; the program stopped | 1 |

PydanticAI's usage line told the story if you looked: `requests=2`, and 682 input tokens instead
of 279. Each framework also has a setting to change its default:

- **Raw:** you write the repair loop from the structured output guide.
- **LangChain pipeline:** `include_raw=True` returns the error as data, for your own loop (the
  graph above does exactly this). `chain.with_retry()` re-runs the whole pipeline on any
  exception.
- **`create_agent`:** `response_format=ToolStrategy(Answer, handle_errors=...)` sets what the
  model is told, or `handle_errors=False` turns the retry off.
- **LangGraph:** it is your graph; a retry is an edge. Its `RetryPolicy` on a node is for other
  failures: by default it retries network errors and does not retry a `ValueError`, which is what
  a parse failure is.
- **PydanticAI:** `Agent(..., retries=3)`. The default allows one retry; after that it raises
  `UnexpectedModelBehavior`.
- **ADK:** `LlmAgent(..., retry_config=RetryConfig(max_attempts=3))`, with `RetryConfig` from
  `google.adk.workflow`. Run that way, it succeeded on the second call. But the log showed that
  the second request was the first one again, with no mention of what went wrong.

Two lessons come out of that table.

**There are two kinds of retry.** One sends the error back, so the model can see what to fix
(`create_agent`, PydanticAI, the graph). The other sends the same request again and hopes
(`with_retry`, `RetryPolicy`, ADK's `retry_config`). The second kind helps when the failure was
bad luck, such as a network error or one unlucky sample. It does not help when the prompt or the
schema makes the failure likely, because nothing tells the model what to change.

**Neither default is right in general.** A crash is loud: you find out at once. A silent retry
keeps users happy and costs a call and a few hundred tokens, and it hides a symptom unless you
count calls. Know which one you have.

One more difference is easy to miss. In the LangChain run, the error message quoted the reply as
`{"answer": "Yes, you can still send it back [...] You wil"}` (shortened here): a cut-off reply
with its closing quote and brace put back. LangChain's parser repairs JSON that ends early. Here
the repaired object still failed, because `sources` was missing. Put the fields the other way
round and a cut-off answer passes. Save as `partial.py`; it needs no model:

```python
from langchain_core.output_parsers import PydanticOutputParser

from task import Answer

parser = PydanticOutputParser(pydantic_object=Answer)
print(repr(parser.parse('{"sources": ["p1", "p2"], "answer": "Yes, you can still send it ba')))
```

```text
Answer(answer='Yes, you can still send it ba', sources=['p1', 'p2'])
```

A valid `Answer` with half a sentence in it. The check that catches it is the one the
structured output guide recommended: treat a reply that stopped at the length limit as a
failure. Ollama's `done_reason` and OpenAI's `finish_reason` say `length` when that happened.

## How to choose, including none

Start from your situation, not from the framework:

| Your situation | A reasonable pick |
|---|---|
| One or two model calls in fixed steps, and you want to see every byte | No framework: the provider's SDK or plain HTTP |
| A typed Python service; you want validation, retries and tests without a model | PydanticAI |
| A standard shape (retrieve and answer, or the tool loop), and connectors to many providers and stores | LangChain |
| The control flow is the hard part: branches, loops, a person's approval, runs that pause and resume | LangGraph |
| Sessions, a development UI, evaluation and deployment in one package, on Google Cloud or with Gemini | Google ADK |
| Your team already uses one of them | That one: switching costs more than the differences |

**No framework is a real option.** Anthropic's guide to building agents says: "We suggest that
developers start by using LLM APIs directly: many patterns can be implemented in a few lines of
code. If you do use a framework, ensure you understand the underlying code." It warns that
frameworks "often create extra layers of abstraction that can obscure the underlying prompts".
`raw.py` was eleven lines. A full agent loop with tools, validation and limits is a couple of
hundred, and you will know every one of them.

**You can mix.** A LangGraph node can call a PydanticAI agent. A tool served over MCP (the guide
[MCP and friends: tools that live in another process](14-mcp-and-tool-protocols.md)) works with all four. A framework is a
library, not a platform, unless you let it become one.

**The choice matters less than it seems.** All six programs above got the same answer, because
they sent the model the same instructions and the same passages. What changes answers is what the
model sees: the prompt, the retrieved passages, the shape of the output, the model itself. Even
LangChain's founder says so: "The hard part of building reliable agentic systems is making sure
the LLM has the appropriate context at each step." A framework that lets you see and control that
context helps. One that hides it costs you, however short its examples.

## Common misconceptions

**"You need a framework to build with LLMs."** To your code, a model is an HTTP API. `raw.py`
did the whole job in eleven lines, and Anthropic's own guidance is to start there. A framework
pays off when you need what it bundles (many providers, durable runs, a session store, a UI),
not before.

**"LangGraph replaces LangChain; they are rivals."** They are two layers from the same company.
LangChain's prebuilt agent is a LangGraph graph, and LangGraph nodes often call LangChain's
model wrappers. LangGraph is what you reach for when the prebuilt shapes stop fitting.

**"Frameworks differ in what the model can do."** Every one of them sends text to the same
model's API and reads text back; the model's abilities do not change. What differs is how your
code is organised and what the framework decides for you: here, how to ask for the shape
(constrained decoding or a forced tool), what to add to the prompt, and whether to retry. Those
decisions can change cost and reliability, which is why you look at the requests.

**"Picking the right framework is the important decision."** The prompt, the retrieval, the
output's shape and the evals that measure them move results far more. In the structured output
guide, spelling out the keys in the prompt took valid replies from 0 in 100 to 100 in 100; in
this guide, six programs in four frameworks and none, given the same prompt, gave the same
answer. Teams also change
frameworks: LangChain itself was rewritten for 1.0, with the old version kept as
`langchain-classic`. Keep your prompts, schemas and evals in plain code you own, and the
framework stays replaceable.

## Check yourself

1. A colleague says: "We should drop LangChain and use LangGraph instead." What is the
   relationship between the two, and what question would you ask back?

   <details><summary>Answer</summary>

   They are layers from the same company, not alternatives. LangGraph runs graphs with state and
   checkpoints; LangChain's prebuilt agent is itself a LangGraph graph, and LangGraph nodes often
   use LangChain's model wrappers. Ask what the current code cannot do: if it needs branches,
   pauses for approval or runs that survive restarts, writing that part as a graph makes sense,
   and it can keep using LangChain's models inside the nodes.

   </details>

2. Name three things a framework saves you from writing, and three costs you pay for it.

   <details><summary>Answer</summary>

   Saves: translating between providers' APIs (where the system prompt goes, how tool calls and
   results are shaped), turning functions into tool schemas and running the loop, validation and
   retries, streaming, hooks for tracing, saved state for long runs. Costs: hidden prompts and
   calls (ADK's extra sentence, PydanticAI's forced tool), indirection (a traceback 66 calls
   deep instead of 2), churn (a new major version of all four within nine months), and weight
   (about four seconds to load ADK and LiteLLM before the first call).

   </details>

3. Your PydanticAI app's bill is twice what you estimated from one call per question. Where do
   you look first?

   <details><summary>Answer</summary>

   At the usage of each run: `result.usage` reports requests and tokens. Two requests where you
   expected one means output validation failed and the agent retried, sending the whole
   conversation plus the error again. Then look at why the first reply failed (log the messages,
   or put a logging proxy in front of the server) and fix the prompt or the schema. Also check
   the input tokens of one request: the default tool output adds the tool's definition to every
   call.

   </details>

4. You need an assistant that drafts a refund, waits until a manager approves it (perhaps the
   next day), and then sends it. The server is restarted every night. Which framework fits best,
   and what feature makes it fit?

   <details><summary>Answer</summary>

   LangGraph is the natural fit: the flow is a graph with an approval step, and its checkpointer
   saves the state after each step, so the run can stop at the approval and resume from the
   saved state after a restart. Google ADK's 2.x workflows can also pause for human input with
   sessions stored in a database, and PydanticAI supports deferred tool approval and durable
   execution. Without a framework you would write the state storage and the resume logic
   yourself.

   </details>

5. An ADK agent behaves slightly differently from the same prompt sent with `curl`. How do you
   find out why without reading ADK's source?

   <details><summary>Answer</summary>

   Capture what ADK actually sends: put a logging proxy between it and the model server, or turn
   on tracing, and compare the requests with your `curl` call. Here that shows a sentence added
   to the system prompt ("You are an agent. Your internal name is ...") and the schema sent in
   `format`. Differences in the prompt, the tools offered or the output settings explain most
   differences in behaviour.

   </details>

6. `chain.with_retry()` and PydanticAI's output retry both "retry". Why can one of them fix a
   reply that breaks the schema every time, and the other not?

   <details><summary>Answer</summary>

   `with_retry()` re-runs the same request, so the model sees exactly the same input and gets no
   hint about what went wrong; it only helps when the failure was chance. PydanticAI sends the
   validation error back to the model as part of the conversation, so the next reply can correct
   the specific problem. A failure the prompt makes likely needs the second kind, or a better
   prompt.

   </details>

7. A LangChain pipeline returned a valid `Answer` whose `answer` stops mid-word. Nothing raised an
   error. What happened, and what check would have caught it?

   <details><summary>Answer</summary>

   The reply was cut off at the length limit after the `sources` field was complete. LangChain's
   parser repairs JSON that ends early by closing the open string and object, and the repaired
   object passed the schema. Check why the reply ended: Ollama's `done_reason` and OpenAI's
   `finish_reason` are `length` when the limit cut it off. Treat that as a failure, and raise the
   limit or shorten the answer.

   </details>

## Go deeper

- [Anthropic, "Building effective agents"](https://www.anthropic.com/engineering/building-effective-agents)
  (2024): the clearest short account of workflows against agents, with the advice to start from
  the API and add a framework only when it earns its place. For everyone, before choosing.
- [Harrison Chase, "How to think about agent frameworks"](https://www.langchain.com/blog/how-to-think-about-agent-frameworks)
  (2025): LangChain's founder on what a framework should provide (memory, human-in-the-loop,
  streaming, retries, debugging) and why control over the model's context matters most. Read it
  next to Anthropic's post for two views of the same question.
- [Harrison Chase, "Reflections on Three Years of Building LangChain"](https://www.langchain.com/blog/three-years-langchain)
  (2025): why LangChain was rewritten for 1.0 and why LangGraph exists, in the founder's words.
  For anyone who has met old LangChain code and wonders what changed.
- [Hamel Husain, "F*** You, Show Me The Prompt"](https://hamel.dev/blog/posts/prompt/) (2024): how
  to intercept what any framework sends, and what five libraries actually sent, some of it
  surprising. For engineers who want to see under the hood.
- [LangGraph overview](https://docs.langchain.com/oss/python/langgraph/overview): the official
  introduction, with durable execution, streaming and human-in-the-loop in a few pages. For
  readers deciding whether a graph is worth it.
- [Pydantic AI documentation](https://pydantic.dev/docs/ai/overview/): the agent, tools,
  dependencies, output modes and testing with `TestModel`, each with short runnable examples. For
  engineers who think in types.
- [Google, "Why we built ADK 2.0"](https://developers.googleblog.com/en/why-we-built-adk-20/)
  (2026): the case for moving control flow out of the model and into deterministic workflows,
  from ADK's makers. Pair it with the [ADK documentation](https://adk.dev/) for sessions, events
  and deployment.
- [LangChain, "LangChain and LangGraph Agent Frameworks Reach v1.0 Milestones"](https://www.langchain.com/blog/langchain-langgraph-1dot0)
  (2025): the two libraries' roles side by side, what `create_agent` and middleware are, and when
  to use which. For readers who will use either.

## Try it here

- The course's study tool is built five times for the same reason this guide wrote the returns
  question five times: same job, same model, same retrieval and checks, so what differs is the
  framework.
  `chain` is a LangChain pipeline, `lc-agent` LangChain's prebuilt agent, and `langgraph`,
  `pydantic-ai` and `adk` are the other three. Ask all five the same question and compare the
  calls each made:

  ```sh
  for e in chain lc-agent langgraph pydantic-ai adk; do
    ./slop ask -e "$e" --json "What does an output validator do?" |
      jq -c '{engine, status, calls: .usage.llm_calls, retries: .usage.retries, seconds: .usage.latency_s}'
  done
  ```

- Then read [Framework comparison](../field-guide/framework-comparison.md) and
  [Framework verdicts](../field-guide/framework-verdicts.md): the same four frameworks feature by
  feature, and how each behaved on this course's questions.
- [Lab 66](../labs/66-agent-loop-by-hand.md) builds a sixth engine with no framework, and lists
  every framework behaviour you have to write yourself. [Lab 21](../labs/21-structured-output-modes.md)
  measures each framework's ways of asking for structured output, and
  [lab 20](../labs/20-dependency-refresh.md) is churn made concrete: bump all four frameworks
  and fix what breaks.
