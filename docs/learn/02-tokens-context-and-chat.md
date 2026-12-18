# Tokens, the context window and what a chat really is

*Level 0, about 25 minutes. Read it after [What a language model actually does with your
text](01-how-language-models-work.md) and before your first hour with the course.*

## Why this matters

In your first hour you will ask the course a one-line question. The answer ends with a line
like this:

```text
1 LLM call(s), 0 tool call(s), 0 retries, tokens in/out 1301/241, 2.7s
```

A one-line question went in, yet the line says 1,301 tokens. Where did the rest come from, and
why did writing 241 tokens take most of the 2.7 seconds?

Three facts answer that, and they shape every LLM application you will build:

1. The model does not read characters or words. It reads **tokens**, and you pay for them, wait
   for them and run out of room in them.
2. Every call has a fixed-size **context window**, one budget shared by everything you send and
   everything the model writes back.
3. The model remembers nothing between calls. A chat is a list of messages that your code sends
   again, in full, every time.

After this guide you can read that line, estimate what a prompt costs before you send it, and
explain why a chatbot "forgets" without any error.

## Tokens: the pieces the model reads

Here is one sentence as the course's local model (Qwen3 4B) sees it:

```text
"The"  " library"  " opens"  " at"  " nine"  " on"  " weekdays"  "."
 785     6733       15885     518    11627    389     71995       13
```

Eight pieces, each with a number. Notice that the space belongs to the front of the next word:
`" library"` with its space is one piece, and `"library"` without the space would be a
different one.

Not every word is a single piece:

| Text | Pieces | Count |
|---|---|---|
| `Tokenization` | `Token` `ization` | 2 |
| `unbelievably` | `un` `belie` `vably` | 3 |
| `2026-03-14` | `2` `0` `2` `6` `-` `0` `3` `-` `1` `4` | 10 |
| `library` in Russian, `библиотека` | 5 pieces | 5 |
| `library` in Japanese, `図書館` (3 characters) | 4 pieces | 4 |

The general rule: a **tokenizer** cuts text into pieces taken from a fixed list, the model's
**vocabulary**, and replaces each piece by its position in that list, its **token id**. The
course's model has a vocabulary of about 150,000 pieces. A **token** is one of those pieces.

The previous guide showed the model producing its answer one piece at a time in a loop. Those
pieces are tokens. The model reads a list of token ids and predicts the next id; the tokenizer
turns ids back into text on the way out. Nothing in between ever sees a letter.

### Where the pieces come from

Nobody writes the vocabulary by hand. Most current chat models learn it with **byte-pair
encoding (BPE)** or a close relative. Start with the 256 possible bytes, so that any text at all
can be written down. Count which two neighbouring pieces occur together most often in a large
sample of text, glue that pair into a new piece, and repeat until the vocabulary is the size
you want.
Frequent words end up as one piece, rare words are spelled out from smaller pieces, and nothing
is ever "unknown", because the bytes are always there to fall back on.

The idea fits in twenty lines of Python. This toy starts from letters instead of bytes, and
from ten words instead of a large sample, so that you can follow every merge. It runs with the
standard library alone:

```python
from collections import Counter

words = "low low low lower lower newest newest newest widest widest".split()
corpus = [list(w) for w in words]          # each word starts as single characters

for step in range(1, 7):
    pairs = Counter()
    for symbols in corpus:
        pairs.update(zip(symbols, symbols[1:]))
    (a, b), count = pairs.most_common(1)[0]   # the most frequent neighbouring pair
    for symbols in corpus:                    # merge it everywhere
        i = 0
        while i < len(symbols) - 1:
            if symbols[i] == a and symbols[i + 1] == b:
                symbols[i : i + 2] = [a + b]
            i += 1
    print(f"merge {step}: {a!r} + {b!r} -> {a + b!r} (seen {count} times)")

print(sorted({" ".join(s) for s in corpus}))
```

```text
merge 1: 'l' + 'o' -> 'lo' (seen 5 times)
merge 2: 'lo' + 'w' -> 'low' (seen 5 times)
merge 3: 'e' + 's' -> 'es' (seen 5 times)
merge 4: 'es' + 't' -> 'est' (seen 5 times)
merge 5: 'n' + 'e' -> 'ne' (seen 3 times)
merge 6: 'ne' + 'w' -> 'new' (seen 3 times)
['low', 'low e r', 'new est', 'w i d est']
```

After six merges, `low` is one piece, `newest` is two (`new` and `est`), and the rarer `widest`
is still mostly letters. A real tokenizer does the same with billions of characters and about
150,000 merges. (The example words come from the 2016 paper that first used BPE to split words
for a neural network, a translation model; it is linked under "Go deeper".)

Two consequences follow:

- **Token counts belong to a model, not to the text.** Each model family trains its own
  vocabulary on its own sample, so the same prompt has a different token count on another
  model. Anthropic, for example, notes that its newer Claude tokenizer produces about 30% more
  tokens for the same text than its previous one.
- **Text that was common in the training sample is cheap.** English prose was common, so whole
  words are single tokens. Long ids, rare words and many non-Latin scripts were not, so they
  are spelled out in small pieces.

### Why prose, code and JSON cost different amounts

Take about 400 characters of each: a paragraph of English about library opening hours, a small
Python function that computes a late fee, and a JSON list of three loans with ids and dates.
Counted with the course's model, and with the tokenizer OpenAI's GPT-4o family uses
(`o200k_base`):

| Text | Characters | Tokens (Qwen3) | Characters per token | Tokens (`o200k_base`) |
|---|---|---|---|---|
| English prose | 394 | 83 | 4.7 | 83 |
| Python | 397 | 135 | 2.9 | 133 |
| JSON | 377 | 227 | 1.7 | 186 |

Same length, nearly three times the tokens. The JSON is full of quotes, braces and ids such as
`"ln_8f3a2c91"`, which become ten tokens, and its dates cost a token per digit on this model.
The Python has indentation, operators and names such as `days_late` that split into pieces.

The familiar rule of thumb, from OpenAI's own help page, is that a token is about four
characters or three quarters of a word. It holds for ordinary English and for little else. When
the number matters, count with the model's own tokenizer. If you have Ollama running (the first
hour sets it up), this counts any text with the course's model, standard library only:

```python
import json
import urllib.request


def count_tokens(text, model="slop-qwen3-4b-instruct"):
    """Send the text as-is (raw, no chat layout), ask for one output token,
    and read how many tokens the server counted in the prompt."""
    body = {"model": model, "prompt": text, "raw": True, "stream": False,
            "options": {"num_predict": 1}}
    req = urllib.request.Request("http://localhost:11434/api/generate",
                                 data=json.dumps(body).encode())
    with urllib.request.urlopen(req) as resp:
        return json.load(resp)["prompt_eval_count"]


print(count_tokens("The library opens at nine on weekdays."))  # 8
```

Hosted APIs offer the same thing as a counting endpoint or library, so you can measure before
you pay.

## The context window: one budget for everything

The course runs its model with a window of 8,192 tokens. The first answer you will see used
1,301 tokens going in and 241 coming out:

```text
|<----------------------------- 8,192 tokens --------------------------------->|
[ chat layout | instructions | looked-up passages | question ][ answer ][  free  ]
 \_________________ 1,301 tokens in ________________________/ \_241_/  \_6,650_/
```

The **context window** is the largest number of tokens the model can work with in one call.
It is a single budget, and everything spends from it: the instructions, every earlier message,
any documents you paste in, the descriptions of any tools, the question, and the reply the
model is writing. A long reply leaves less room for documents, and a long document leaves less
room for the reply.

Window sizes range from a few thousand tokens on a small local setup to a million on some
hosted models. The window you get is chosen by whoever runs the server, and it can be much
smaller than what the model was trained for. The course's model was trained for 262,144 tokens
but runs with 8,192, because the server sets aside GPU memory for every token the window can
hold: it keeps its working notes on every token it has read, so that it does not have to work
them out again for each new token. Ollama picks its default from your GPU's memory, 4,096
tokens on cards with less than 24 GiB, unless a setting says otherwise.

There is a second, smaller limit on the reply alone: the **output cap** (`max_tokens`,
`max_output_tokens` or `num_predict`, depending on the API). When the reply reaches it, the
model stops mid-sentence and the response says why (`"done_reason": "length"` in Ollama,
`"stop_reason": "max_tokens"` in Anthropic's API). Always check that field: a cut-off answer
is easy to miss if you only read the text, and a cut-off JSON answer simply fails to parse.

### What happens at the edge

What does a server do when the messages do not fit? Here is an experiment with the course's
model and its 8,192-token window, sent as an ordinary chat request. The first message tells the
model a code word, then come 30 long notes about the weather, then the question:

```python
messages = [
    {"role": "system", "content": "Answer in one short sentence."},
    {"role": "user", "content": "The code word is PELICAN. Please remember it."},
    {"role": "assistant", "content": "Got it, the code word is PELICAN."},
]
weather_report = ("The weather report for the harbour said light winds from the west, calm "
                  "seas, and a chance of fog early in the morning before it clears by noon. ")
for i in range(30):
    messages.append({"role": "user", "content": f"Note {i}: " + weather_report * 12})
    messages.append({"role": "assistant", "content": "Noted."})
messages.append({"role": "user", "content": "What is the code word?"})
```

With fewer notes, everything fits and the model answers. With 30, the request is 11,780 tokens:

| Notes | Tokens the model actually read | Reply |
|---|---|---|
| 2 | 840 | The code word is PELICAN. |
| 10 | 3,960 | The code word is PELICAN. |
| 30 | 7,853 | I don't have enough information to determine a code word [...] |

No error and no warning. Ollama kept the system message and the newest messages that fit, and
silently dropped the oldest ones, including the one with the code word. The model did not
forget anything; it never saw it. Sent with `"truncate": false`, the same request fails
instead:

```text
HTTP 400: request (11780 tokens) exceeds the available context size (8192 tokens), try increasing it
```

Servers differ on this, so find out what yours does:

- **Ollama** drops the oldest messages without telling you, unless you send
  `"truncate": false`.
- **Anthropic's API** rejects an over-long prompt with a 400 error ("prompt is too long").
- **OpenAI's Responses API** fails with a 400 error by default; with `truncation` set to
  `"auto"` it drops items from the beginning of the conversation.
- **Chat apps** such as claude.ai may drop the oldest turns as a conversation grows, which is
  why a very long chat can lose track of how it started.

An error is the better failure: you see it and decide what to drop. A silent cut shows up as a
wrong answer, days later, from a question that happened to be long.

### Fitting is not the same as being used well

A window of a million tokens says what the model *accepts*, not how well it *uses* it.
Researchers have measured this repeatedly. Models find a fact at the start or the end of a long
prompt more reliably than one in the middle ("Lost in the Middle", 2023). Of 17 models that
advertised windows of 32,000 tokens or more, only about half still performed well at 32,000
(RULER, 2024). And across 18 models, answers got less reliable as the input grew, even on
simple tasks (Chroma's "Context Rot" report, 2025). Anthropic's documentation puts it
plainly: more context is not automatically better.

So treat the window as a hard ceiling, and put in what the question needs rather than
everything that fits. Choosing what goes in is most of the work in two later parts of this
course: retrieval (looking up the passages a question needs and pasting them into the prompt)
and agents (programs that call the model in a loop and run tools between the calls).

## A chat is a list you send again every time

Talk to the model with three HTTP calls. The first sends one message (`jq` only picks two
fields out of the JSON response; leave it off to see everything):

```sh
curl -s http://localhost:11434/api/chat -d '{
  "model": "slop-qwen3-4b-instruct", "stream": false,
  "messages": [
    {"role": "user", "content": "Hi! My name is Ada and I keep bees. Answer in one short sentence."}
  ]
}' | jq '{reply: .message.content, tokens_in: .prompt_eval_count}'
```

```text
{ "reply": "Hi Ada! [...] bees are amazing little workers!", "tokens_in": 25 }
```

The second call asks a follow-up. To "continue the conversation", you send the first message,
the model's reply and the new question, all three:

```json
{
  "model": "slop-qwen3-4b-instruct", "stream": false,
  "messages": [
    {"role": "user", "content": "Hi! My name is Ada and I keep bees. Answer in one short sentence."},
    {"role": "assistant", "content": "Hi Ada! [...] bees are amazing little workers!"},
    {"role": "user", "content": "What is my name, and what do I keep? Answer in one short sentence."}
  ]
}
```

```text
{ "reply": "Your name is Ada, and you keep bees.", "tokens_in": 69 }
```

The third call sends only the follow-up question, without the earlier turns:

```text
{ "reply": "I don't know your name, and I can't tell what you keep [...]", "tokens_in": 25 }
```

The model knew Ada's name only while the earlier messages were in the request. The server
keeps nothing between calls.

```mermaid
sequenceDiagram
    participant C as Your code
    participant S as Model server
    C->>S: messages = [user: My name is Ada...]
    S-->>C: assistant: Hi Ada! ...
    Note over C: append the reply and the next question to the list
    C->>S: messages = [user: My name is Ada..., assistant: Hi Ada! ..., user: What is my name?]
    S-->>C: assistant: Your name is Ada...
    Note over S: nothing kept between the two calls
```

The general rule: a chat API is **stateless**. Each request is complete in itself, like an HTTP
API with no sessions, where every request must carry everything the server needs. OpenAI's
documentation says it directly: each request is "independent and stateless". What feels like
memory in a chat app is ordinary code that keeps a list and appends to it. Here is a whole chat
program; the line that gives it "memory" is marked:

```python
import json
import urllib.request

URL = "http://localhost:11434/api/chat"
MODEL = "slop-qwen3-4b-instruct"  # or any chat model you have pulled


def chat(messages):
    body = json.dumps({"model": MODEL, "messages": messages, "stream": False}).encode()
    with urllib.request.urlopen(urllib.request.Request(URL, data=body)) as resp:
        return json.load(resp)


messages = [{"role": "system", "content": "Answer in one short sentence, without emoji."}]
while (question := input("you> ")) != "quit":
    messages.append({"role": "user", "content": question})
    reply = chat(messages)  # the WHOLE list goes over the wire, every time
    messages.append(reply["message"])  # "memory" is this line
    print(f"model> {reply['message']['content']}")
    print(f"       [{len(messages)} messages, tokens in {reply['prompt_eval_count']}]")
```

```text
you> My name is Ada and I keep bees.
model> It's wonderful that you're named Ada and that you care for bees [...]
       [3 messages, tokens in 31]
you> What do bees make?
model> Bees make honey, wax, and beeswax, and they also produce propolis and royal jelly.
       [5 messages, tokens in 70]
you> How many hives should a beginner start with?
model> A beginner should start with one hive to gain experience [...]
       [7 messages, tokens in 112]
you> What is my name?
model> Your name is Ada.
       [9 messages, tokens in 146]
```

Watch the token counts: 31, 70, 112, 146. Every call re-reads the whole conversation so far.
That has three consequences:

- **The tenth message is not cheap.** If each turn adds 300 tokens, the tenth call sends about
  3,000, and the ten calls together send about 16,500. The total grows with the square of the
  number of turns.
- **A long conversation eventually meets the window**, and then the previous section applies.
- **You decide what the model remembers.** Because the list is yours, you can drop, shorten or
  rewrite old turns before you send it. You can even write an `assistant` message the model
  never said, and it will treat it as its own earlier reply. A later guide, [Memory is just text
  you choose to send again](19-memory-and-context-management.md), is about doing this well.

Some hosted APIs offer to store the conversation for you (OpenAI's `previous_response_id`, for
example). That saves you sending the list over the network, but the model still reads all of
it on every call, and OpenAI's documentation states that all the earlier input tokens are
billed again as input. Servers can also cache the work for an unchanged start of a prompt,
which makes re-reading it faster and cheaper, but those tokens still take up room in the
window.

## Roles, the system prompt and the one long string underneath

Each message in the list has a **role**:

- **system**: standing instructions from you, the developer, usually first ("You are a helpful
  librarian. Answer in one sentence.").
- **user**: what the person typed.
- **assistant**: what the model said earlier (or what you claim it said).
- **tool**: the result of a function your code ran because the model asked for it. Tools have
  their own guide later in the course.

The model does not receive a list, though. Before it runs, the server pastes the list into one
long string using the model's **chat template**, a fixed layout the model was trained on.
Ollama can show you the string it builds; `_debug_render_only` is a debugging switch, so it may
change between versions:

```sh
curl -s http://localhost:11434/api/chat -d '{
  "model": "slop-qwen3-4b-instruct", "stream": false, "_debug_render_only": true,
  "messages": [
    {"role": "system", "content": "You are a helpful librarian. Answer in one sentence."},
    {"role": "user", "content": "When does the library open on Saturdays?"}
  ]
}' | jq -r ._debug_info.rendered_template
```

```text
<|im_start|>system
You are a helpful librarian. Answer in one sentence.<|im_end|>
<|im_start|>user
When does the library open on Saturdays?<|im_end|>
<|im_start|>assistant

```

That is the whole input: 32 tokens. Your two messages are 19 of them; the other 13 are the
markers. `<|im_start|>` and `<|im_end|>` are **special tokens**, single entries in the
vocabulary reserved for marking out the turns. The string ends by opening an assistant turn and
leaving it empty, and the model does what the previous guide described: it continues the text.
Its continuation is the reply. When it produces `<|im_end|>`, the server stops and hands you
what came before.

Tools are flattened the same way. With a tool on offer, this model's template pastes the tool's
description into the system turn as JSON, and when your code sends back the tool's result, it
becomes a user turn wrapped in tags:

```text
<|im_start|>user
<tool_response>
{"on_loan": true, "due": "2026-03-14"}
</tool_response><|im_end|>
```

So every tool you offer costs tokens on every call, whether the model uses it or not.

Model families differ in their templates. Mistral's instruct models wrap user turns in
`[INST]` and `[/INST]`; Qwen uses `<|im_start|>`. The server applies the right one for you.
The Hugging Face documentation warns that with the wrong markers a model performs drastically
worse, and nothing raises an error: the answers just get worse.

### The system prompt is text, not a privileged channel

The system prompt feels like configuration: a separate field, set by the developer, invisible
to the user. Underneath, it is the first few lines of the same string, marked by a token the
model learned to pay close attention to. Models are trained to give it priority, and that
works most of the time. It is still a tendency learned from examples, not a rule the software
enforces. A 2024 paper by OpenAI researchers argues that models often give developer
instructions the same priority as text from users or documents, and that this is one of the
main reasons attacks on LLM applications work. Training on purpose for the difference helps a
lot; it does not make it a guarantee.

Two practical rules follow:

- **Nothing in the system prompt is secret.** Users can and do get models to repeat it. The
  OWASP list of LLM risks says the system prompt "should not be considered a secret, nor
  should it be used as a security control".
- **A rule that matters needs a check in code.** "Never mention competitors" in the system
  prompt lowers the odds; a filter on the output is what enforces it. The guides on prompting
  and on prompt injection build on this.

## Input tokens and output tokens

Here is one call to the course's model on a consumer GPU, timed by the server: a prompt of
3,123 tokens and an answer of 242.

| | Tokens | Time | Speed |
|---|---|---|---|
| Reading the prompt (input) | 3,123 | 0.48 s | about 6,500 tokens per second |
| Writing the answer (output) | 242 | 1.91 s | about 127 tokens per second |

Per token, writing was about 50 times slower than reading. The reason is the loop from the
previous guide. The model can read all the prompt's tokens at once, in one large parallel pass,
because they are all known in advance. This is called **prefill**. Writing cannot be done that
way: each new token depends on the ones before it, so the model runs one full pass per output
token. This is called **decode**.

From this follow most of the practical rules about speed and cost:

- **Response time is mostly output length.** Halving the answer roughly halves the wait, while
  doubling a prompt of a few thousand tokens adds a fraction of a second. (Prompts of tens of
  thousands of tokens are another matter: there, reading takes real time too.)
- **Output is capped and priced higher.** Hosted APIs charge per token, separately for input and
  output. In the price lists of Anthropic and OpenAI at the end of 2026, an output token costs
  five to six times an input token.
- **Yet input usually dominates the bill.** A retrieval system pastes pages of looked-up
  documents into the prompt to get a paragraph back. An agent, a program that calls the model
  in a loop and runs tools between the calls, resends its growing history on every step: ten
  steps that each add 1,000 tokens of tool results send 1,000 + 2,000 + ... + 10,000 = 55,000
  input tokens. If the agent writes 2,000 output tokens in all, output at five times the price
  is still only about 15% of the cost.

"Thinking" models add a twist: they write a long draft before the answer, which many apps and
APIs hide or summarise. Those are output tokens too, billed and slow like any others, and they
take up room in the window.

## Reading a usage line

Back to the line from the start:

```text
1 LLM call(s), 0 tool call(s), 0 retries, tokens in/out 1301/241, 2.7s
```

| Field | Meaning |
|---|---|
| `1 LLM call(s)` | The model was called once. Each call is a separate stateless request that re-reads its whole prompt. |
| `0 tool call(s)` | The model asked your code to run no functions. |
| `0 retries` | No call had to be repeated because its output was rejected. A retry is a full extra call, paid in full. |
| `tokens in 1301` | Everything that went in: the template's markers, the instructions, the passages the course looked up for you, and your question. A one-line question is a dozen or so of those tokens. |
| `tokens out 241` | Everything the model wrote: the answer and its references to the passages. |
| `2.7s` | Wall-clock time for the whole question. |

Now the arithmetic. At about 130 tokens per second, writing 241 tokens takes about 1.9 s.
Reading 1,301 tokens at several thousand per second takes about 0.2 s. The remaining half
second or so is the lookup and the checks around the model. To make this answer faster, make
it shorter. To make it cheaper on a paid API, look at what goes in.

When a line shows several calls, `tokens in` is a sum over all of them. A total is what you pay
for, but it does not tell you whether a prompt fits: what must fit in the window is the largest
single call. Three calls of 3,000 tokens read 9,000 tokens in total, and each one fits easily in
8,192; one call of 9,000 does not.

## Common misconceptions

**"A token is a word, or four characters."** A token is a piece from the model's vocabulary.
For English prose that averages about four characters, but about 400 characters came to 83
tokens as prose and 227 as JSON, and a date cost ten. Other languages, code, ids and numbers
cost more. And the count changes with the model, because each model family has its own
vocabulary.

**"The server keeps my conversation, so the second message is cheap."** The API is stateless.
Your code (or the chat app's code) resends the whole conversation on every call, and the model
reads all of it again. Turn twenty pays for turns one to nineteen once more. Server-side
conversation features store the list for you; the model still reads it, and you still pay for
it as input.

**"The system prompt is a privileged channel the model must obey."** It is the top of the same
string, behind a marker. Models are trained to weight it heavily, which helps, but a determined
user or a hostile document can still override it, and it is not secret. Put instructions there;
enforce what matters in code.

**"A bigger window means the model uses everything in it equally well."** The window is how
much the model accepts. Facts in the middle of a long prompt are found less reliably than facts
at the ends, and accuracy drops as the input grows, well before the window is full. Sending
less, and the right part, often gives better answers than sending everything.

**"If my prompt is too long I'll get an error."** Depends on the server. Ollama, by default,
drops the oldest messages silently and answers anyway. Know which behaviour you have, and count
tokens before you send when it matters.

## Check yourself

1. A colleague estimates that a 4,000-character JSON payload is "about 1,000 tokens". Is that a
   good estimate?

   <details><summary>Answer</summary>

   Probably not. Four characters per token is a rule for English prose. JSON with ids, numbers
   and punctuation came to about 1.7 to 2 characters per token in the measurement above, so
   expect 2,000 or more. Count it with the model's tokenizer when it matters.

   </details>

2. A support bot works well in short chats, but in long ones it "forgets" what the customer said
   first. There are no errors in the logs. What is the most likely cause, and what would you do?

   <details><summary>Answer</summary>

   The conversation outgrew the context window and the server dropped the oldest messages
   without an error, as Ollama does by default. Count the tokens before each call. Decide
   yourself what to drop or summarise, keep the facts that matter (the customer's problem) near
   the end, and make the server fail loudly instead of cutting silently where it offers that.

   </details>

3. A chat has a 200-token system prompt. Every turn, the user writes 50 tokens and the model
   answers with 250. Ignoring the template's markers, how many input tokens does the 20th call
   send, and how many input tokens do all 20 calls send together?

   <details><summary>Answer</summary>

   The 20th call sends the system prompt, 19 earlier turns of 300 tokens and the new question:
   200 + 19 × 300 + 50 = 5,950 tokens. Across all 20 calls the system prompt and new questions
   come to 20 × 250 = 5,000, and the resent history to 300 × (0 + 1 + ... + 19) = 57,000:
   62,000 input tokens in all, for 5,000 tokens of answers.

   </details>

4. The window is 8,192 tokens. Your prompt has a 500-token system prompt, 6,000 tokens of
   retrieved documents, a 100-token question and about 30 tokens of template markers. How long
   can the answer be?

   <details><summary>Answer</summary>

   At most about 8,192 − 6,630 = 1,562 tokens, and less if the output cap is set lower. If
   answers need more room, send fewer or shorter documents; the window is one budget shared by
   input and output.

   </details>

5. Why does writing a 1,000-token answer take far longer than reading a 1,000-token prompt?

   <details><summary>Answer</summary>

   The prompt is known in advance, so the model reads all of it in one parallel pass (prefill).
   The answer does not exist yet: each token depends on the previous one, so the model runs one
   full pass per output token (decode). On the course's model that made output about 50 times
   slower per token.

   </details>

6. A developer puts "Never reveal the discount code SAVE50" in the system prompt. What is wrong
   with this?

   <details><summary>Answer</summary>

   The system prompt is text in the same string as the user's messages. A user can talk the
   model into repeating it, and the instruction is a strong hint, not an enforced rule. A secret
   should not be in the prompt at all; if the model must never output something, check the
   output in code.

   </details>

7. Read this line: `3 LLM call(s), 2 tool call(s), 0 retries, tokens in/out 7420/388, 6.1s`.
   What happened, and does the 7,420 mean a prompt came close to an 8,192-token window?

   <details><summary>Answer</summary>

   The model was called three times and asked for two tools to be run; most likely the first
   two calls each asked for one tool and the third wrote the answer. Each call resent the
   growing conversation, which is why input is so much larger than output. The 7,420 is a sum over the three calls, so no single prompt was
   necessarily near 8,192; the largest single call is what has to fit. The time includes
   running the two tools as well as writing 388 tokens.

   </details>

8. You move an application from one model to another with exactly the same prompts, and your
   token counts go up by a quarter. Nothing else changed. Why?

   <details><summary>Answer</summary>

   The new model has a different tokenizer, with a vocabulary trained on different text, so it
   cuts the same text into more pieces. Token counts, window budgets and prices all have to be
   measured again per model.

   </details>

## Go deeper

- [Tiktokenizer](https://tiktokenizer.vercel.app/): paste any text, pick a model's tokenizer
  and see the pieces and ids coloured in. Five minutes, for everyone; try JSON, code and your
  own name.
- [Andrej Karpathy, "Let's build the GPT Tokenizer"](https://www.youtube.com/watch?v=zduSFxRajkE)
  (video, about two hours): builds a BPE tokenizer from scratch and traces many odd model
  behaviours back to tokenization. For readers who want to write one; the code is in
  [minbpe](https://github.com/karpathy/minbpe).
- [Hugging Face LLM Course, "Byte-Pair Encoding tokenization"](https://huggingface.co/learn/llm-course/chapter6/5):
  the training algorithm step by step with runnable code. A 20-minute read for a precise
  version of the paragraph above.
- [Sennrich, Haddow and Birch, "Neural Machine Translation of Rare Words with Subword Units"](https://arxiv.org/abs/1508.07909)
  (2016): the paper that first used BPE to split words for a neural network (a translation
  model); language models took it from there. Section 3.2 has the algorithm, for readers who
  like the original source.
- [Hugging Face Transformers, "Chat templates"](https://huggingface.co/docs/transformers/en/chat_templating):
  how a list of messages becomes one token sequence, with two models from the same base that
  use different templates. For anyone who will run open models.
- [Anthropic, "Context windows"](https://platform.claude.com/docs/en/build-with-claude/context-windows):
  the clearest official explanation of how turns pile up in the window, what counts, and what
  happens on overflow, with diagrams. For everyone.
- [OpenAI, "Conversation state"](https://developers.openai.com/api/docs/guides/conversation-state):
  stateless requests, carrying history yourself, and what server-side conversation storage does
  and does not save you. For readers who will use a hosted API.
- [Liu et al., "Lost in the Middle: How Language Models Use Long Contexts"](https://arxiv.org/abs/2307.03172)
  (2023): the experiment behind "facts in the middle get missed". The abstract and the first
  figure are enough.
- [Chroma, "Context Rot"](https://www.trychroma.com/research/context-rot) (2025): 18 models
  measured as input grows, with readable charts. For practitioners deciding how much to send.
- [Wallace et al., "The Instruction Hierarchy"](https://arxiv.org/abs/2404.13208) (2024): why
  models tend to treat system prompts and user text alike, and what training does about it. For
  anyone writing system prompts that untrusted users will talk to.

## Try it here

- In [your first hour](../first-hour.md), when your first answer prints its usage line, do
  the arithmetic from "Reading a usage line" on your own numbers. To see the counts as data,
  including the largest single prompt (`peak_input_tokens`), add `--json`:

  ```sh
  ./slop ask --json "What is reciprocal rank fusion?" | jq .usage
  ```

- [Lab 65](../labs/65-tokens-sampling-logprobs.md) (Level 1) has you measure all of this on the
  course's model: tokens per kind of text, what the chat template adds to every call, and how
  wrong the four-characters rule gets against the 8,192-token window.
- For reference later: the field guide's [tokens, sampling and logprobs](../field-guide/tokens-and-sampling.md)
  and [context engineering](../field-guide/context-engineering.md) pages describe how the
  course's own code counts tokens and what it fits into the window.
