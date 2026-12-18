# Getting data, not prose: schemas, validation and retries

*Level 1, about 25 minutes. Read it after [Prompts are code: instructions, examples and system
prompts](06-prompting-basics.md): it assumes you know that an instruction only raises the odds
of a behaviour, and that code is what enforces a rule.* The snippets need Ollama running with
the course's chat model, `slop-qwen3-4b-instruct` ("4B" below), plus Python's standard library
and Pydantic, which the course installs: run them with `uv run python` from the checkout. One
table compares a smaller model of the same family, `qwen3:1.7b` ("1.7B"; `ollama pull
qwen3:1.7b`, about 1.4 GB).

## Why this matters

Your code receives customer messages and has to route each one: who wrote it, which order it is
about, and what they want. So you ask the model:

```text
[system]  Extract the customer's name, the order id and what they want from this message.
          Answer in JSON.
[user]    Hi, this is Maria Lopez. Order A-10442 arrived with a cracked screen. I'd like my
          money back, please.
```

The course's model replies:

```json
{
  "customer_name": "Maria Lopez",
  "order_id": "A-10442",
  "request": "Refund due to cracked screen"
}
```

That is valid JSON, and it is no use to code that reads `data["name"]` and checks whether
`data["action"] == "refund"`. Send 20 such messages five times each, and all 100 replies are
valid JSON. Not one has the fields the code expects.

Now fix the shape: make the server produce only replies with exactly the right fields. Every
reply is then valid, and with a vague prompt 60 of 100 are still wrong, with answers like
`"name": "vase"`. The reply has the right shape and the wrong content.

So getting data out of a model is two jobs. The first is getting the shape reliably. The second
is checking everything the shape cannot promise. This guide covers both.

After this guide you can:

- describe the output you want as a Python class, and read the schema it turns into;
- choose between three ways of asking for structured output, and say what each one guarantees;
- explain how constrained decoding works and what it costs;
- write the checks a schema cannot express, and a bounded retry loop around them.

## A class becomes a schema, and the reply becomes an object

Start with what your code wants: a record with three fields. Written as a Python class with
**Pydantic**, a library that checks data against type annotations:

```python
import json
from typing import Literal

from pydantic import BaseModel


class Request(BaseModel):
    name: str
    order_id: str | None
    action: Literal["refund", "replace", "cancel", "track"]


print(json.dumps(Request.model_json_schema(), indent=2))
```

Save it as `schema_demo.py`. It prints:

```json
{
  "properties": {
    "name": {
      "title": "Name",
      "type": "string"
    },
    "order_id": {
      "anyOf": [
        {
          "type": "string"
        },
        {
          "type": "null"
        }
      ],
      "title": "Order Id"
    },
    "action": {
      "enum": [
        "refund",
        "replace",
        "cancel",
        "track"
      ],
      "title": "Action",
      "type": "string"
    }
  },
  "required": [
    "name",
    "order_id",
    "action"
  ],
  "title": "Request",
  "type": "object"
}
```

That is a **JSON Schema**: a standard way of describing, in JSON, what another JSON document
must look like. Read it line by line and it says what the class says. The document is an
object. `name` is a string. `order_id` is either a string or `null`, the JSON word for "no
value". `action` is a string, and only one of the four listed (an **enum**, short for
enumeration, is a fixed list of allowed values). And all three keys are **required**: a document
without one of them is invalid. The `title` entries are labels Pydantic adds for people; they
constrain nothing.

Going the other way, from text back to an object, is called **validation**: checking that data
matches the class and building the object from it. Save this as `validate_demo.py` beside the
first file:

```python
from pydantic import ValidationError

from schema_demo import Request

good = '{"name": "Maria Lopez", "order_id": "A-10442", "action": "refund"}'
print(repr(Request.model_validate_json(good)))

reply = '{"customer_name": "Maria Lopez", "order_id": "A-10442", "request": "Refund due to cracked screen"}'
try:
    Request.model_validate_json(reply)
except ValidationError as error:
    print(error)
```

```text
Request(name='Maria Lopez', order_id='A-10442', action='refund')
2 validation errors for Request
name
  Field required [type=missing, input_value={'customer_name': 'Maria ... due to cracked screen'}, input_type=dict]
    For further information visit https://errors.pydantic.dev/2.13/v/missing
action
  Field required [type=missing, input_value={'customer_name': 'Maria ... due to cracked screen'}, input_type=dict]
    For further information visit https://errors.pydantic.dev/2.13/v/missing
```

(It prints the schema from `schema_demo.py` first, since importing a module runs it.) The good
reply became a typed object your code can use. The bad one became an error that names each
problem. Keep that error in mind: it is written for people, and a model can read it too, which
is the basis of the retry loop near the end of this guide.

Here is the whole round trip. The class is written once and used at both ends:

```mermaid
flowchart LR
    A["Python class"] -->|"model_json_schema()"| B["JSON Schema"]
    B -->|"sent with the request"| C["Model"]
    C -->|"text"| D["Parse and validate"]
    A --> D
    D -->|"valid"| E["Typed object"]
    D -->|"invalid"| F["A list of what is wrong"]
```

Other languages have the same pair: Zod in TypeScript, for instance, and each vendor's SDK has
helpers that take your class directly. OpenAI's guide recommends generating the schema from
your types rather than writing both by hand, so that the two never drift apart.

## Why "answer in JSON" is not enough

The opening example failed in one of several ways a reply can fail. From the most to the least
obvious:

- **No JSON at all.** A sentence before the object ("Here is the extracted data:"), or the
  object wrapped in a Markdown code block that starts with three backticks. `json.loads` fails
  on both. The smaller model, 1.7B, wrapped 85 of its 100 replies to the opening prompt this
  way.
- **JSON, but cut off.** The reply hit the length limit halfway through an object.
- **JSON in the wrong shape.** Keys the model chose itself (`customer_name`, `request`), a
  number sent as a string, a value outside the allowed set (`"Refund due to cracked screen"`
  where your code expects `refund`), a missing field.
- **The right shape with the wrong content.** The hardest kind to spot. It has its own section
  below.

The model was not being careless. "JSON" names a syntax, not your fields. The prompt did not
say which keys, so the model picked plausible ones. As the prompting guide put it, a prompt's
job is to make the answer you want the most likely continuation, and "Answer in JSON" leaves
thousands of continuations equally likely.

## Three ways to ask, from weakest to strongest

There are three ways to tell a model what shape to produce. They differ in where the shape is
described and in what, if anything, enforces it.

**1. Describe it in the prompt.** Spell out the keys and the allowed values in the
instructions, then parse and validate the reply yourself:

```text
Extract the customer's name, the order id and what they want from the customer's message.
Reply with JSON only, with the keys "name", "order_id" (null if the message has none) and
"action" (one of "refund", "replace", "cancel", "track").
```

This works with any model. Nothing enforces it: it is an instruction, so it raises the odds.

**2. Ask for a tool call.** A **tool** is a function your code offers the model, described by a
name, a sentence on what it does and a JSON Schema for its arguments. Chat models are trained to
answer some requests with a **tool call**: a structured request, kept apart from the reply's
text, that names the tool and gives the arguments as JSON. Your code is meant to run the
function and send the result back. For extraction you never run anything: you offer a tool
whose arguments are the fields you want, and take the arguments. Two things can still go
wrong. Calling the tool is the model's choice: it can answer in text instead, unless the API
lets you force a call (OpenAI and Anthropic have a `tool_choice` setting for that). And the
arguments are only the model's attempt at the schema; nothing checks them, unless the provider
offers a **strict mode**, which applies the third way below to the arguments. (The guide
[Tools and agents: letting the model decide what to do next](13-tool-calling-and-the-agent-loop.md) covers tools properly.)

**3. Constrain the decoding.** Send the schema to the server, and the server lets the model
write only tokens that keep the output valid against it. On Ollama this is the `format` field of
the request; OpenAI calls it Structured Outputs; Anthropic's API has `output_config.format` for
replies and `strict: true` for tool calls. The next section shows how it works.

You will also meet **JSON mode**, an older and weaker relative of the third way: the server
guarantees syntactically valid JSON, in any shape. OpenAI's guide puts the difference in one
line: "While both ensure valid JSON is produced, only Structured Outputs ensure schema
adherence." On Ollama, JSON mode is `"format": "json"` and the schema version is `"format":
<the schema>`.

Libraries give the three ways their own names. PydanticAI calls them prompted output, tool
output and native output. LangChain's `with_structured_output` takes a `method`:
`function_calling` is the tool call, `json_schema` is constrained decoding and `json_mode` is
JSON mode. Whatever the name, ask which of the three it is.

Here are the three ways measured on the 20 messages, each sent five times: 100 replies per row.
The calls use the model's normal settings, which pick each token partly at random, so the same
message can get different replies. "Valid" means the reply passed `Request.model_validate`;
"all three right" compares the fields with the answers a person wrote down. The tool-call row
does not force the call.

| How it asked | Valid, 4B | All three right, 4B | Valid, 1.7B | All three right, 1.7B |
|---|---|---|---|---|
| prompt: "Answer in JSON." | 0 | 0 | 0 | 0 |
| prompt: keys and values spelled out | 100 | 95 | 100 | 71 |
| tool call | 100 | 100 | 97 | 94 |
| constrained, keys spelled out | 100 | 100 | 100 | 73 |

<details><summary>structured.py, messages.py and modes.py: the helper, the messages and the measurement</summary>

`structured.py` is a small helper that the later snippets import too. Save it beside the others:

```python
import json
import urllib.request
from typing import Literal

from pydantic import BaseModel

MODEL = "slop-qwen3-4b-instruct"


def chat(messages, options=None, **extra):
    """Send a list of messages to the local model and return Ollama's whole response."""
    body = {"model": MODEL, "messages": messages, "stream": False,
            "think": False,  # some models write out their reasoning first unless told not to
            "options": {"num_predict": 400, **(options or {})},  # a length limit; see below
            **extra}
    request = urllib.request.Request("http://localhost:11434/api/chat",
                                     data=json.dumps(body).encode())
    with urllib.request.urlopen(request) as response:
        return json.load(response)


class Request(BaseModel):
    name: str
    order_id: str | None
    action: Literal["refund", "replace", "cancel", "track"]


JUST_JSON = ("Extract the customer's name, the order id and what they want from this message. "
             "Answer in JSON.")
SPELLED_OUT = ("Extract the customer's name, the order id and what they want from the customer's "
               'message. Reply with JSON only, with the keys "name", "order_id" (null if the '
               'message has none) and "action" (one of "refund", "replace", "cancel", "track").')
```

```python
# (message, the right answer as (name, order_id, action)). Three messages have no order id.
MESSAGES = [
    ("Hi, this is Maria Lopez. Order A-10442 arrived with a cracked screen. I'd like my "
     "money back, please.",
     ("Maria Lopez", "A-10442", "refund")),
    ("Where is my parcel? I ordered a kettle last Tuesday (order A-10519) and the "
     "tracking hasn't moved since Thursday.\nTom Becker",
     ("Tom Becker", "A-10519", "track")),
    ("Please cancel order A-10633 before it ships. I ordered the wrong size. Thanks, "
     "Priya Nair",
     ("Priya Nair", "A-10633", "cancel")),
    ("The blender from order A-10701 stopped working after two days. Can you send me a "
     "new one?\nKind regards, Jonas Weber",
     ("Jonas Weber", "A-10701", "replace")),
    ("hello my name is Li Wei and i want a refund for A-10388 the shoes dont fit",
     ("Li Wei", "A-10388", "refund")),
    ("I never received my order. Order number: A-10812. Can you tell me where it "
     "is?\nFatima Al-Sayed",
     ("Fatima Al-Sayed", "A-10812", "track")),
    ("Hi, I'm Daniel Kim. I bought a lamp from you last month and it flickers. I want my "
     "money back.",
     ("Daniel Kim", None, "refund")),
    ("Order A-10455 arrived fine, but order A-10456 had a broken handle. Please replace "
     "the broken one.\nSofia Rossi",
     ("Sofia Rossi", "A-10456", "replace")),
    ("Can you stop order A-10902? I found it cheaper elsewhere and don't want it any "
     "more. Best, Ahmed Hassan",
     ("Ahmed Hassan", "A-10902", "cancel")),
    ("From: Emma Clarke\nSubject: jacket\n\nThe jacket (A-10577) is nothing like the "
     "photos. Refund please.",
     ("Emma Clarke", "A-10577", "refund")),
    ("Hi, it's Lucas Martin. My order still hasn't arrived and it's been three weeks. "
     "Where is it?",
     ("Lucas Martin", None, "track")),
    ("Order A-10340: the second chair in the set came with a missing leg. Please send a "
     "replacement chair. Olivia Brown",
     ("Olivia Brown", "A-10340", "replace")),
    ("I'd like to cancel. Order A-10995. I placed it by mistake. Noah Wilson",
     ("Noah Wilson", "A-10995", "cancel")),
    ("My headphones (order A-10264) have a buzzing left ear. I'd rather have the money "
     "back than a new pair. Ava Johnson",
     ("Ava Johnson", "A-10264", "refund")),
    ("Hola, soy Carmen Ruiz. Quiero cancelar el pedido A-10720, por favor.",
     ("Carmen Ruiz", "A-10720", "cancel")),
    ("Tracking for A-10833 says delivered but nothing is at my door. Can you check where "
     "it went? Ethan Davis",
     ("Ethan Davis", "A-10833", "track")),
    ("Dear support, the vase in order A-10611 arrived in pieces. A replacement would be "
     "great. Yours, Hannah Schmidt",
     ("Hannah Schmidt", "A-10611", "replace")),
    ("Please cancel my most recent order, I no longer need it. Thanks, Mia Taylor",
     ("Mia Taylor", None, "cancel")),
    ("Hi! Order A-10148 came in the wrong colour (blue, I ordered green). Can I get the "
     "green one instead? James Anderson",
     ("James Anderson", "A-10148", "replace")),
    ("I was charged $89.99 for order A-10377 but the item was out of stock and never "
     "shipped. I want that money back. Call me on 555-0142. Grace Lee",
     ("Grace Lee", "A-10377", "refund")),
]
```

```python
import json
from collections import Counter

from pydantic import ValidationError

from messages import MESSAGES
from structured import JUST_JSON, SPELLED_OUT, Request, chat

TOOLS = [{"type": "function", "function": {
    "name": "record_request",
    "description": "Record a customer's request: their name, the order id (null if the "
                   "message has none) and what they want.",
    "parameters": Request.model_json_schema()}}]


def ask(way, message):
    """Ask for the three fields one way. Returns the parsed JSON, or raises ValueError."""
    if way == "tool call":
        reply = chat([{"role": "system",
                       "content": "Record the customer's request with the record_request tool."},
                      {"role": "user", "content": message}], tools=TOOLS)
        calls = reply["message"].get("tool_calls")
        if not calls:
            raise ValueError("the model answered in text instead of calling the tool")
        return calls[0]["function"]["arguments"]
    system = JUST_JSON if way == "prompt: answer in JSON" else SPELLED_OUT
    extra = {"format": Request.model_json_schema()} if way == "constrained" else {}
    reply = chat([{"role": "system", "content": system}, {"role": "user", "content": message}],
                 **extra)
    return json.loads(reply["message"]["content"])  # JSONDecodeError is a ValueError


for way in ("prompt: answer in JSON", "prompt: keys spelled out", "tool call", "constrained"):
    counts = Counter()
    for _ in range(5):  # each message five times, at the model's normal settings
        for message, right in MESSAGES:
            try:
                request = Request.model_validate(ask(way, message))
            except ValueError as error:  # ValidationError is a ValueError too
                counts["wrong shape" if isinstance(error, ValidationError) else "no JSON"] += 1
                continue
            counts["valid"] += 1
            counts["all three right"] += (request.name, request.order_id, request.action) == right
    print(f"{way:25} {dict(counts)}")
```

</details>

Four things stand out.

- **Spelling out the keys did most of the work.** It took both models from no valid replies to
  all 100. On a schema this small, a clear prompt produced the right shape with or without
  enforcement.
- **A tool call is still the model's choice.** The smaller model answered in plain text instead
  of calling the tool 3 times in 100. Yet its tool calls had the best content: with the
  spelled-out prompt, it wrote `null` for the order id of six messages that do have one, in
  nearly every run, and as a tool call it did not. How you ask changes the content as well as
  the shape, differently on each model, so measure it.
- **The tool call cost more.** The tool's name, description and schema are added to the input
  on every call: 257 input tokens per call on the course's model, against 103 for the
  constrained version of the same request.
- **Constrained decoding made the shape certain, not the content.** It removed the parsing code
  (no code blocks to strip, no keys to rename) and any chance of a malformed reply. The content
  barely moved: from 95 to 100 right on the course's model (the five misses were one message,
  missed in every run) and from 71 to 73 on the smaller one.

On harder tasks the gap in shape is wider. When OpenAI launched Structured Outputs in 2024, it
reported that on its tests of complex schemas, an older model prompted to follow the schema
scored "less than 40%", and that the new model, trained to follow schemas, still reached only
93% without the constraint and 100% with it.

One detail matters for everything that follows: **the model does not always see the schema.**
Anthropic's API adds a description of it to the prompt for you: its documentation says the model
"automatically receives an additional system prompt explaining the expected output format".
Ollama does not. The requests above sent exactly as many input tokens with the schema as
without it: Ollama uses the schema only to enforce the shape, and the model reads nothing but
your prompt. That is why Ollama's documentation advises: "It is ideal to also
pass the JSON schema as a string in the prompt to ground the model's response." Wherever you
run, describe the fields in the prompt too.

## How constrained decoding works: a mask on every step

[What a language model actually does with your text](01-how-language-models-work.md) described
generation as a loop: the model gives every token in its vocabulary a probability, the loop
picks one, appends it and asks again. **Constrained decoding** adds one step to that loop.
Before the pick, every token that would make the output invalid is crossed out, its probability
set to zero. The pick is made from what is left. The crossing out is called **masking**, and
the list of allowed tokens at each step is the **mask**.

```mermaid
flowchart LR
    A["Text so far"] --> B["Model: a probability<br>for every token"]
    B --> M["Mask: zero for every token<br>that breaks the schema"]
    M --> C["Pick one of the<br>allowed tokens"]
    C --> A
```

Here is the whole idea in a toy you can run with no model at all. The schema allows a single
key, `category`, with one of two values, so there are only two valid outputs and the program
can simply list them:

```python
# Every output the schema allows. A real schema allows endlessly many (any string for a name),
# so a real server compiles it into a state machine instead of listing them; the idea is the same.
VALID = ['{"category": "billing"}', '{"category": "bug"}']

# A toy vocabulary. The course's model has about 150,000 tokens.
VOCAB = ["{", '{"', '"', "category", "cat", "egory", '":', ' "', "billing", "bill", "ing",
         "bug", '"}', "}", "Sure", "```", " ", "The"]


def allowed(text):
    """The tokens that keep the text the beginning of at least one valid output."""
    return [token for token in VOCAB if any(v.startswith(text + token) for v in VALID)]


text = ""
for step, chosen in enumerate(['{"', "category", '":', ' "', "bug", '"}'], start=1):
    print(f"step {step}: after {text!r:18} allowed: {allowed(text)}")
    text += chosen
print(f"done: {text!r}, valid: {text in VALID}")
```

```text
step 1: after ''                 allowed: ['{', '{"']
step 2: after '{"'               allowed: ['category', 'cat']
step 3: after '{"category'       allowed: ['"', '":']
step 4: after '{"category":'     allowed: [' "', ' ']
step 5: after '{"category": "'   allowed: ['billing', 'bill', 'bug']
step 6: after '{"category": "bug' allowed: ['"', '"}']
done: '{"category": "bug"}', valid: True
```

At step 1, `Sure`, `The` and the backticks of a code block are all crossed out: no valid output
starts with them. At step 5 the mask allows `bill` as well as `billing`, because a token can be
part of a word and `bill` can still be finished as `billing`. At every step the model may only
pick from the allowed list, so whatever it picks, the result is valid.

Now the real model. Asked with `logprobs`, Ollama reports beside each token it wrote the
model's own top choices and their probabilities, as they were before the mask was applied. (It
sends each probability as a logarithm, hence the `math.exp` below; [Why the same prompt gives
different answers](10-sampling-and-logprobs.md) covers them.) Here is the support ticket from
the prompting guide, with a schema that allows only `{"category": ...}`. Save as `walk.py`
beside `structured.py`, the helper in the box above the measurements:

```python
import math
from typing import Literal

from pydantic import BaseModel

from structured import chat


class Ticket(BaseModel):
    category: Literal["billing", "bug", "account", "feature"]


TICKET = "How do I switch from the monthly plan to the yearly one?"
for prompt in (f"Classify this support ticket as billing, bug, account or feature: {TICKET}",
               'Classify this support ticket. Reply with JSON like {"category": "bug"}, where '
               f"the category is billing, bug, account or feature.\n\nTicket: {TICKET}"):
    reply = chat([{"role": "user", "content": prompt}], format=Ticket.model_json_schema(),
                 logprobs=True, top_logprobs=3, options={"temperature": 0})
    for step in reply["logprobs"]:
        top = ", ".join(f"{alt['token']!r} {math.exp(alt['logprob']):.1%}"
                        for alt in step["top_logprobs"])
        print(f"wrote {step['token']!r:12} the model's top three: {top}")
    print()
```

The first prompt says nothing about JSON. Each line is one token of the reply:

```text
wrote '{\n'        the model's top three: 'This' 99.9%, 'The' 0.1%, ' This' 0.0%
wrote ' '          the model's top three: ' ' 100.0%, '"' 0.0%, ' "' 0.0%
wrote ' "'         the model's top three: ' "' 100.0%, ' "@' 0.0%, ' "_' 0.0%
wrote 'category'   the model's top three: 'classification' 97.7%, 'category' 2.0%, 'ticket' 0.2%
wrote '":'         the model's top three: '":' 100.0%, '”:' 0.0%, '\\":' 0.0%
wrote ' "'         the model's top three: ' "' 100.0%, ' “' 0.0%, ' "\\"' 0.0%
wrote 'feature'    the model's top three: 'feature' 100.0%, 'account' 0.0%, 'Feature' 0.0%
wrote '"\n'        the model's top three: '",\n' 99.9%, '"\n' 0.1%, '",' 0.0%
wrote '}'          the model's top three: '}' 99.8%, '}\n' 0.1%, '}\n\n' 0.1%
```

Read the first line. The model was certain it would start "This" (as in "This support ticket
should be classified as..."). The mask allowed only an opening brace, so an opening brace is what
it wrote. On the fourth line it wanted the key `classification` at 97.7%; the schema says
`category`, which it gave 2.0%, so `category` it was. On the eighth line it wanted a comma, to
start a second field; the schema has only one, so the object closed. Masking does not ask the
model what it thinks; it overrules it.

The second prompt describes the JSON. Now the model's own first choice is the allowed token at
every step, and the mask never has to act:

```text
wrote '{"'         the model's top three: '{"' 100.0%, '{\n' 0.0%, '{' 0.0%
wrote 'category'   the model's top three: 'category' 100.0%, ' category' 0.0%, '.category' 0.0%
wrote '":'         the model's top three: '":' 100.0%, '":"' 0.0%, ':' 0.0%
wrote ' "'         the model's top three: ' "' 100.0%, ' "@' 0.0%, ' "_' 0.0%
wrote 'feature'    the model's top three: 'feature' 100.0%, 'features' 0.0%, ' feature' 0.0%
wrote '"}'         the model's top three: '"}' 100.0%, '"}\n' 0.0%, '"})' 0.0%
```

That is the general rule: **a mask sets the probability of every invalid token to zero, and the
model picks from what is left.** It works best when it rarely has to act, which is when the
prompt already makes the valid output the likely one.

A real server cannot list every valid output, because a string field alone allows endlessly
many. Instead it compiles the schema once into a set of rules, a **grammar**, and turns that
into something like a state machine: given what has been written so far, which tokens may come
next? Willard and Louf's 2023 paper behind the Outlines library showed how to precompute that
for a whole vocabulary so that each step is a fast lookup; OpenAI describes converting each
schema into a "context-free grammar", the kind of rule set that also defines programming
languages and, unlike a regular expression, can describe nesting to any depth. Compiling takes
time once per schema. OpenAI's launch post says typical schemas take "under 10 seconds" on the
first request and complex ones "up to a minute", after which the result is cached; Anthropic
caches compiled schemas for up to 24 hours.

### What it costs

- **Time.** Compiling happens once per schema. After that it depends on the engine. A 2025
  benchmark of six engines, JSONSchemaBench, found some of them generating noticeably slower
  than the model alone, and the fastest about 50% faster, because the fixed parts of the
  output (braces, key names) can be filled in without running the model at all.
- **Not every schema is supported.** Each engine handles a subset of JSON Schema; the same
  benchmark found that the best engine supported twice as many of its real-world schemas as the
  worst. Ollama, for instance, rejected a request whose schema had the pattern `^A-\d{5}$`
  ("failed to parse grammar") and accepted the same pattern written as `^A-[0-9]{5}$`. Test
  every keyword you rely on.
- **Answers can get worse.** When the mask overrules the model, as it did three times above, the
  model continues from text it would not have written. On a well-described task that is
  harmless; the same benchmark found constrained decoding improved task scores slightly, by up
  to 4%. When the schema leaves no room for the right answer, it is not: the next section
  measures it.
- **It can run on and on.** JSON allows any amount of whitespace between its parts, and a
  string field allows a string of any length, so the mask never forces the reply to end. OpenAI's
  JSON mode documentation warns that without an instruction to write JSON, the model "may
  generate an unending stream of whitespace and the request may run continually until it
  reaches the token limit". Set a length limit on every call (`num_predict` in the snippets
  here), and treat a reply that stopped at the limit as a failure.

## Valid shape is not correct content

Keep the constraint on and change only the prompt. 100 replies each, on the course's model:

| System prompt, schema enforced | Valid | All three right |
|---|---|---|
| keys and allowed values spelled out | 100 | 100 |
| "Extract the customer's name, the order id and what they want from this message. Answer in JSON." | 100 | 88 |
| "Extract the customer's request from the message." | 100 | 40 |

Every reply passed validation. Here are some of the wrong ones:

```text
{"action": "replace", "name": "vase", "order_id": "A-10611"}           customer: Hannah Schmidt
{"action": "cancel", "name": "order A-10633", "order_id": "A-10633"}   customer: Priya Nair
{"action": "refund", "name": "Daniel Kim", "order_id": "unknown"}      the message has no id
{"action": "replace", "name": "customer_request", "order_id": "A-108"} Ethan Davis wants A-10833 tracked
```

The name was wrong in 48 of the 100 replies, the order id in 17 and the action in 8.

The schema said `name` is a string, and "vase" is a string. The schema said `order_id` may be
a string or null, and "unknown" is a string. A field name is not a definition. On Ollama, the
model does not even see the names until the mask forces it to write one. The general rule:
**a schema checks types and the set of allowed values. Meaning comes from the prompt, and only
your own checks confirm it.** The rest of this section is about the ways a schema can make
content worse, and the checks that catch what is left.

### When the schema leaves no right answer

Three of the 20 messages mention no order id. Suppose the class insists on one, and on its
format (`Field` is Pydantic's way of attaching extra rules to a field, here a regular
expression):

```python
class ForcedId(Request):
    order_id: str = Field(pattern=r"^A-[0-9]{5}$")  # must look like an id; null not allowed
```

Under constrained decoding the model has no way to say "there is none". It must write something
that matches the pattern, and it always did. Asked ten times about each of those three
messages, it wrote `"order_id": "A-12345"` 24 times out of 30, and `A-20231`, `A-00012` or
`A-00123` the rest. That is a **hallucination**, an invented fact, produced on demand by the
schema. OpenAI's guide warns about exactly this: "The model will always try to adhere to the
provided schema, which can result in hallucinations if the input is completely unrelated to the
schema."

The rule: every field the input might not contain needs a way to say so, such as `null` or an
`"unknown"` value in an enum, and every classification needs an "other". Then tell the model in
the prompt when to use it.

### The model writes left to right, so field order matters

A model writes its reply one token at a time and never goes back. So in a JSON reply, every
field is written knowing only the fields before it. Forty two-step word problems (warehouses,
tickets, trains, books, orchards; the numbers are random), at temperature 0:

| Reply format | Right |
|---|---|
| free text: show your working, then a line "Answer: N" | 40/40 |
| JSON `{"answer": ...}` | 3/40 |
| JSON `{"answer": ..., "explanation": ...}` | 5/40 |
| JSON `{"analysis": ..., "answer": ...}` | 38/40 |
| JSON `{"reasoning": ..., "answer": ...}` | 4/40 |

With the answer first, the model has to produce the number before any working, in effect
guessing. An explanation after the answer cannot change the answer already written; in one
reply the explanation worked the problem through, reached the right answer, and disagreed with
the number above it:

```text
{"answer": 162, "explanation": "First, find the total number of cans in the warehouse
initially. [...] 528 - 213 = 315 cans left. [...]"}
```

Put the working first and the model does about as well as in free text. And the last row is a
trap: the class put `reasoning` first, but Ollama (version 0.32 at the time of writing) wrote
the keys in alphabetical order, so `answer` came before `reasoning` in all 40 replies. The
`analysis` row only worked because "analysis" sorts before "answer". Servers differ here:
OpenAI writes keys in schema order, Anthropic puts required keys before optional ones, and
Google's Gemini API began keeping schema order only in late 2025. Look at what your server
actually writes.

<details><summary>word_problems.py and order.py: the measurement</summary>

```python
# Forty two-step word problems with random numbers and their answers, the same on every run.
import random

rng = random.Random(7)
PROBLEMS = []
for _ in range(8):
    a, b = rng.randint(13, 48), rng.randint(12, 36)
    c, d = rng.randint(40, 150), rng.randint(40, 150)
    PROBLEMS.append((f"A warehouse has {a} boxes, and each box holds {b} cans. It ships {c} cans "
                     f"on Monday and {d} cans on Tuesday. How many cans are left?", a * b - c - d))

    a, b, c, d = rng.randint(14, 29), rng.randint(7, 13), rng.randint(3, 9), rng.randint(3, 9)
    e = (a * c + b * d) // 100 + 1
    PROBLEMS.append((f"Tickets cost ${a} for adults and ${b} for children. A group of {c} adults "
                     f"and {d} children pays with {e} notes of $100. How much change, in dollars, "
                     "do they get?", 100 * e - (a * c + b * d)))

    a, b, c, d = rng.randint(45, 95), rng.randint(3, 7), rng.randint(45, 95), rng.randint(2, 6)
    PROBLEMS.append((f"A train travels at {a} km per hour for {b} hours, then at {c} km per hour "
                     f"for {d} hours. How many kilometres does it travel in total?", a * b + c * d))

    a, b, c, d = rng.randint(12, 35), rng.randint(6, 14), rng.randint(15, 40), rng.randint(4, 11)
    e = a * b + c * d + rng.randint(30, 200)
    PROBLEMS.append((f"Sam reads {a} pages a day for {b} days, then {c} pages a day for {d} days. "
                     f"The book has {e} pages. How many pages are left?", e - a * b - c * d))

    a, b, c, d = rng.randint(6, 19), rng.randint(11, 27), rng.randint(15, 45), rng.randint(6, 12)
    PROBLEMS.append((f"A farmer has {a} rows of apple trees with {b} trees in each row. Each tree "
                     f"gives {c} apples. He packs the apples in bags of {d}. How many full bags can "
                     "he fill?", (a * b * c) // d))
```

```python
import json
import re

from pydantic import BaseModel

from structured import chat
from word_problems import PROBLEMS


class AnswerOnly(BaseModel):
    answer: int


class AnswerThenExplanation(BaseModel):
    answer: int
    explanation: str


class AnalysisThenAnswer(BaseModel):
    analysis: str
    answer: int


class ReasoningThenAnswer(BaseModel):
    reasoning: str
    answer: int


def keys(schema_class):
    """The keys spelled out for the prompt, with what each one is for."""
    what = {"answer": "the final number", "explanation": "how you got it",
            "analysis": "your step-by-step working", "reasoning": "your step-by-step working"}
    return " and ".join(f'"{k}" ({what[k]})' for k in schema_class.model_fields)


def solve(question, schema_class=None):
    options = {"temperature": 0, "num_predict": 700}
    if schema_class is None:  # free text, with the answer on a last line
        system = "Solve the problem. Show your working, then end with a line 'Answer: <number>'."
        reply = chat([{"role": "system", "content": system}, {"role": "user", "content": question}],
                     options=options)["message"]["content"]
        found = re.findall(r"Answer:\s*\$?(-?[\d,]+)", reply)
        return int(found[-1].replace(",", "")) if found else None
    system = f"Solve the problem. Reply in JSON with the keys {keys(schema_class)}."
    reply = chat([{"role": "system", "content": system}, {"role": "user", "content": question}],
                 format=schema_class.model_json_schema(), options=options)["message"]["content"]
    try:
        return json.loads(reply)["answer"]
    except (ValueError, KeyError):  # cut off at the length limit
        return None


for schema_class in (None, AnswerOnly, AnswerThenExplanation, AnalysisThenAnswer,
                     ReasoningThenAnswer):
    right = sum(solve(question, schema_class) == answer for question, answer in PROBLEMS)
    name = schema_class.__name__ if schema_class else "free text"
    print(f"{name:22} {right}/{len(PROBLEMS)}")
```

</details>

This is also the honest answer to a debate you may run into. A 2024 paper, "Let Me Speak
Freely?", reported that format restrictions significantly hurt models' reasoning. A reply from
the team behind the Outlines library re-ran the tests with prompts that described the format
properly and found structured output doing as well or slightly better. The table above shows
both effects at once: JSON itself did not hurt, the shape that forced an answer before the
working did.

### Optional fields are not harmless

Add a fourth field to the class and leave the prompt as it was, the way a field usually gets
added in a real codebase. Two versions differ by one default value:

```python
class OptionalProduct(Request):
    product: str | None = None  # has a default, so it is not "required"


class RequiredProduct(Request):
    product: str | None  # no default: required, but null is allowed
```

Sixty replies each, schema enforced:

| Version | `product` written | written as null | left out |
|---|---|---|---|
| optional (`= None`) | 0 | 0 | 60 |
| required, nullable | 38 | 22 | 0 |

Eight of the messages name a product (a kettle, a blender, a vase and so on). The required
version filled it in for all 24 of those replies; the optional one never once. The grammar
allowed the key, but nothing in the prompt asked for it, so the model closed the object without
it. Then Pydantic filled in the default, `None`, for every reply, so your code cannot tell "the
message names no product" from "the model never considered the question".

Required is not the whole fix, though. The other 14 values the required version wrote were not
products: "wrong size", "green", "item was out of stock and never shipped". The prompt never
said what `product` means, so the model guessed from the key.

The rule: **make every field required, allow null where "not there" is a real answer, and say
in the prompt what each field holds.** OpenAI's strict mode enforces the first part ("To
represent an optional value, keep the key in `required` and allow `null` as a value").

### Checks only your code can do

What is left after a valid shape is checking the content against what your code knows and the
model does not:

- **An id that was never offered.** If the model picks from ids you supplied (passages to cite,
  products in a catalogue, this customer's orders), check that the id is one of them. `A-12345`
  above is a well-formed id that exists nowhere.
- **A quote that is not in the source.** If the model claims to quote a document, check that the
  quoted text really appears there, after normalising whitespace and curly quotes. A quote
  with one word changed has the same shape as the real one, and a schema cannot tell them apart.
- **Rules that span fields or need your data**: a refund no larger than the order total, a date
  after the order date. OpenAI's guide says the application must still "validate any business
  rules that the schema does not express".

For the order id, the check is a few lines. Save it as `checks.py`:

```python
import re

ORDER_ID = re.compile(r"A-\d{5}")


def problems(request, message):
    """What only code can check: is the order id a real one from this message?"""
    if request.order_id is None:
        return []
    if not ORDER_ID.fullmatch(request.order_id):
        return [f'order_id "{request.order_id}" is not an order id; '
                "use null if the message has none"]
    if request.order_id not in message:
        return [f'order_id "{request.order_id}" does not appear in the message']
    return []
```

Both tests matter. One of the messages without an id asks to cancel "my most recent order", and
with the "Answer in JSON." prompt the model wrote `"order_id": "most recent"`, which does appear
in the message. Only the format test rejects it. A real system would also look the id up in the
customer's order history.

## Validate, then retry with the error

When a check fails, the cheapest fix is often to tell the model what was wrong and ask again.
This is the **repair loop**: call, validate, check, and on failure append the model's reply and
the list of problems to the conversation, then call again, a fixed number of times at most.

```mermaid
flowchart TD
    A["Call the model"] --> B{"Valid against<br>the schema?"}
    B -- no --> E["Add the reply and<br>the errors to the chat"]
    B -- yes --> C{"Passes your<br>checks?"}
    C -- no --> E
    C -- yes --> D["Use the object"]
    E --> F{"Attempts left?"}
    F -- yes --> A
    F -- no --> G["Give up: log it, fall back<br>or hand it to a person"]
```

Save this as `repair.py` beside `checks.py`. It uses the prompt that says only "Answer in
JSON.", so there is something to repair:

```python
from pydantic import Field, ValidationError

from checks import problems
from structured import JUST_JSON, Request, chat


def extract(message, schema_class=Request, attempts=3):
    """Ask, validate, check; on a problem, show the model what was wrong and ask again."""
    messages = [{"role": "system", "content": JUST_JSON}, {"role": "user", "content": message}]
    for attempt in range(1, attempts + 1):
        reply = chat(messages, format=schema_class.model_json_schema())["message"]["content"]
        try:
            request = schema_class.model_validate_json(reply)
        except ValidationError as error:  # also catches a reply cut off at the length limit
            wrong = [f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in error.errors()]
        else:
            wrong = problems(request, message)
            if not wrong:
                return request, attempt
        print(f"  attempt {attempt}: {reply!r} -> {wrong}")
        messages += [{"role": "assistant", "content": reply},
                     {"role": "user", "content": "Your reply had these problems: "
                      + "; ".join(wrong) + ". Reply again with corrected JSON."}]
    return None, attempts  # give up: log it, then use a fallback or ask a person


class ForcedId(Request):
    order_id: str = Field(pattern=r"^A-[0-9]{5}$")  # must look like an id; null not allowed


MESSAGE = ("Hi, it's Lucas Martin. My order still hasn't arrived and it's been three weeks. "
           "Where is it?")
print(extract(MESSAGE))
print(extract(MESSAGE, schema_class=ForcedId))
```

```text
  attempt 1: '{\n  "action": "track",\n  "name": "Lucas Martin",\n  "order_id": "unknown"\n}' -> ['order_id "unknown" is not an order id; use null if the message has none']
(Request(name='Lucas Martin', order_id=None, action='track'), 2)
  attempt 1: '{\n  "action": "track",\n  "name": "Lucas Martin",\n  "order_id": "A-12345"\n}' -> ['order_id "A-12345" does not appear in the message']
  attempt 2: '{\n  "action": "track",\n  "name": "Lucas Martin",\n  "order_id": "A-12345"\n}' -> ['order_id "A-12345" does not appear in the message']
  attempt 3: '{\n  "action": "track",\n  "name": "Lucas Martin",\n  "order_id": "A-12340"\n}' -> ['order_id "A-12340" does not appear in the message']
(None, 3)
```

With a nullable id, the first reply said `"unknown"`, the error said to use null, and the second
reply did. With `ForcedId`, there was no right answer to steer to.

The same loop, run on each of the three messages without an order id ten times per setup (30
runs per row), with at most three attempts:

| Setup | Passed on attempt 1 | 2 | 3 | Never |
|---|---|---|---|---|
| nullable id, error says "use null if the message has none" | 5 | 25 | 0 | 0 |
| nullable id, error says "is not an order id like A-10442" | 4 | 0 | 10 | 16 |
| `ForcedId`: id required and must match the pattern | 0 | 0 | 0 | 30 |

Three lessons come out of that table.

**Retries fix slips, not impossibilities.** Where a right answer existed (null), the error
message steered the model to it in every run. Where the schema forbade the right answer, every
retry was another invented id, such as `A-12345` or `A-20231`, and the loop spent three calls
per message finding that out. A retry helps when the model slipped. It cannot help when the
information is not in the input or the schema rules out the correct answer.

**The error message is part of the prompt.** The second row changed only the wording of one
error, to say the value "is not an order id like A-10442". In all 26 runs that needed a second
attempt, the model copied the example into its next reply: `"order_id": "A-10442"`, an id from
a different customer's message. The check rejected that, and in 16 runs the model went back to
its first wrong value and stayed there. Say what to do, and do not put values in the error that
the model could copy.

**The loop must be bounded.** Each attempt is a full model call, with the whole conversation so
far as input. The Instructor library's documentation suggests two or three attempts for
validation errors, and says to "Always set `stop_after_attempt()` or `stop_after_delay()`".
Decide in advance what happens when the attempts run out: log the input and the last reply, then
return an error, use a default, or queue the item for a person.

Libraries such as PydanticAI, Instructor and LangChain implement this loop for you, with a
setting for the number of retries. Knowing what they do underneath tells you what to set and
what to check in their logs.

## Common misconceptions

**"JSON mode, or a schema, guarantees a correct answer."** It guarantees a shape, and not even
always that: a reply cut off at the length limit is not valid, and a hosted model that declines
the request returns a refusal in place of your object. Every reply in the vague-prompt row above
was valid and 60 of 100 were wrong, with a product in the name field and "unknown" in the id
field. OpenAI's own guide says "Structured Outputs can still contain mistakes."

**"Constrained decoding makes the model smarter."** It makes the output parseable. The model's
knowledge and judgement are unchanged, and a badly chosen shape makes answers worse: answering
before the working dropped the word problems from 38 of 40 to 3, and a field with no way to
say "none" produced an invented id every time.

**"Optional fields are harmless."** An optional field is one the model may skip, and when the
prompt does not ask for it, it will: 60 of 60 times in the measurement above. The default then
hides the skip. Make fields required and nullable instead.

**"A retry will eventually succeed."** A retry fixes a slip. When the input lacks the
information or the schema forbids the right answer, the model keeps failing: 30 runs of 30
above, every attempt an invented id. Worse, those ids match the id format, so a check of the
format alone would have let them through. Bound every loop and decide what happens when it
gives up.

## Check yourself

1. A colleague says: "We switched on JSON mode, so the parser can't fail any more." What can
   still go wrong?

   <details><summary>Answer</summary>

   JSON mode guarantees valid JSON, not your schema: the keys can still be the model's own
   choice, values can be outside the allowed set and fields can be missing, so the reply can
   still fail validation. A reply cut off at the length limit is not valid JSON at all, and
   without an instruction to write JSON the model can produce whitespace until it hits that
   limit. And even a reply that passes validation can be wrong in content.

   </details>

2. A Pydantic class has the field `priority: Literal["low", "medium", "high"]`. What does that
   become in the JSON Schema, and what does the mask allow when the model reaches that value?

   <details><summary>Answer</summary>

   An enum: `"enum": ["low", "medium", "high"], "type": "string"`, with `priority` listed under
   `required`. When the model reaches the value, the mask allows only tokens that begin one of
   those three strings (a quote, then `low`, `med`, `high` and so on), and then only the tokens
   that finish the one it started.

   </details>

3. With constrained decoding on Ollama, a model fills a field called `summary` with something
   that is not a summary at all. Why might that be, and what do you change?

   <details><summary>Answer</summary>

   Ollama uses the schema only to enforce the shape; the model never reads it. Unless the prompt
   says what `summary` should contain, the model meets the key for the first time when the mask
   forces it to write it, and fills it with whatever seems plausible. Describe each field in the
   prompt (or paste the schema into it), then measure again.

   </details>

4. You want a model to grade an essay and return `{"score": 1-10, "justification": "..."}`. What
   is wrong with that order, and how do you check what your server actually does?

   <details><summary>Answer</summary>

   The model writes left to right, so with `score` first it commits to a number before writing
   any reasoning, and the justification can only defend the number already chosen. Put the
   justification first. Then look at real replies: some servers reorder keys (Ollama 0.32 wrote
   them alphabetically, which would put `justification` first here by luck and would not for
   other names).

   </details>

5. A schema has `phone: str | None = None`. Most replies leave the field out, though many
   messages contain a phone number. What is happening, and what is the fix?

   <details><summary>Answer</summary>

   The default makes the field optional, so the grammar lets the model close the object without
   it, and if the prompt does not mention phones the model has no reason to write one. Pydantic
   then fills in `None`, which hides the omission. Remove the default (`phone: str | None`) so
   the key is required but may be null, and say in the prompt what the field holds and when to
   use null.

   </details>

6. Your code sends a question with five numbered passages and asks for an answer that cites
   them (the setup [RAG from first principles](03-what-rag-is.md) describes). The reply is valid
   JSON with `"citations": [{"id": "d4", "quote": "..."}]`. Name two checks your code should run
   before showing it.

   <details><summary>Answer</summary>

   That `d4` is one of the ids of the passages you actually sent with the question, and that the
   quote appears in that passage's text after normalising whitespace and quotation marks. Neither
   can be expressed in a schema, because both depend on what this particular request contained.

   </details>

7. Your repair loop allows five attempts. In the logs, some inputs use all five and still fail.
   What do you look at before raising the limit?

   <details><summary>Answer</summary>

   Whether a right answer exists for those inputs at all. If the information is missing or the
   schema rules out the correct answer (a required field with no null, a classification with no
   "other"), no number of retries fixes it; change the schema or the prompt instead. Also read
   the error messages the loop sends: an example value in an error can be copied, and a vague
   error gives the model nothing to act on. Then measure how many failures each extra attempt
   actually rescues, against what each attempt costs.

   </details>

## Go deeper

- [OpenAI, "Structured model outputs"](https://developers.openai.com/api/docs/guides/structured-outputs):
  the clearest vendor guide to the subject, including JSON mode against schemas, why every field
  must be required, key order, refusals and handling mistakes. For everyone; most of it applies
  to any provider.
- [OpenAI, "Introducing Structured Outputs in the API"](https://openai.com/index/introducing-structured-outputs-in-the-api/)
  (2024): the launch post, with a readable explanation of constrained decoding and context-free
  grammars and the 40%, 93% and 100% figures. For readers who want the mechanism in plain words.
- [Anthropic, "Structured outputs"](https://platform.claude.com/docs/en/build-with-claude/structured-outputs):
  JSON outputs and strict tool use, grammar compilation and caching, property ordering and the
  cases where output still fails the schema. For readers who will use Claude.
- [Ollama, "Structured outputs"](https://docs.ollama.com/capabilities/structured-outputs): the
  `format` field with a Pydantic schema, in a page you can read in five minutes. For running the
  same thing locally.
- [Pydantic, "JSON Schema"](https://pydantic.dev/docs/validation/latest/concepts/json_schema/): how
  classes, types and `Field` options turn into a schema, and how to customise it. For anyone
  defining output classes.
- [Pydantic AI, "Output"](https://pydantic.dev/docs/ai/core-concepts/output/): the three ways to
  ask, under the names tool output, native output and prompted output, plus output validators
  and retries in a real framework. For when you stop writing the loop by hand.
- [Aidan Cooper, "A Guide to Structured Generation Using Constrained Decoding"](https://www.aidancooper.co.uk/constrained-decoding/)
  (2024): a practitioner's guide to how constrained decoding works, the patterns that make it
  pay off and the pitfalls, with code. For engineers who want to try it on their own models.
- [Willard and Louf, "Efficient Guided Generation for Large Language Models"](https://arxiv.org/abs/2307.09702)
  (2023): the paper behind Outlines, showing how a schema or regular expression becomes a state
  machine over the vocabulary. For readers who want the algorithm.
- [Will Kurt, "Say What You Mean: A Response to 'Let Me Speak Freely'"](https://blog.dottxt.ai/say-what-you-mean.html):
  the reply to the 2024 paper on format restrictions and reasoning, re-running its tests with
  better prompts. A short lesson in how prompt and parser choices decide such comparisons.
- [Geng et al., "JSONSchemaBench"](https://arxiv.org/abs/2501.10868) (2025): six constrained
  decoding engines compared on 10,000 real schemas for speed, schema coverage and answer
  quality. For choosing or debugging an engine.

## Try it here

- See the schema travel in a real request: [walkthrough: chain](../field-guide/walkthroughs/chain.md#the-prompt-the-model-saw),
  "The prompt the model saw". The answer's JSON shape is nowhere in the prompt text; now you
  know where it went. Then read the prompt's rules with this guide in mind: do they say what
  each field of the answer holds?
- Look at a structured answer, its citations and its retries in one run:

  ```sh
  ./slop ask --json "What is an output validator?" | jq '{status, answer, calls: .usage.llm_calls, retries: .usage.retries}'
  ```

- [Exercise 03](../exercises/03-citation-normaliser.md) is a quote check that goes wrong, and
  works offline. [Structured output validation](../field-guide/structured-output.md) in the field
  guide shows how this course's engines get their answers and check citations, and
  [lab 21](../labs/21-structured-output-modes.md) measures the three ways to ask across four
  frameworks on the course's model.
