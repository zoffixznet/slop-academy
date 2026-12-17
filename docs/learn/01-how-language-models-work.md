# What a language model actually does with your text

Level 0, about 30 minutes, nothing to read first. Read it while `make setup` downloads. The
Python snippets run once setup has finished: they need Ollama running and the course's chat
model, `slop-qwen3-4b-instruct`, and only the standard library unless a snippet says otherwise.

## Why this matters

When you use ChatGPT or Claude, it feels like talking to something that looks things up,
remembers you and knows when it is unsure. None of that is what happens underneath, and the
difference matters the moment you build on one. Why does a model state a wrong fact as calmly as
a right one? Why does the same question get two different answers? Why does an application
resend the whole conversation on every turn? Why does nearly every serious LLM application
search for documents first and check the answer afterwards?

All of it follows from one mechanism that fits in a sentence: **a language model is a function
that takes the text so far and returns a probability for every possible next piece of text, and
an answer is that function called in a loop.** This guide builds that sentence up from a real
model's real numbers, then uses it to explain the rest.

## A function that scores every possible next piece

Give the course's local chat model (Qwen3 4B, a model made of 4 billion numbers; more on those
below) the text `The capital of France is`. It does not return "Paris". It returns a score for
every piece of text it knows. These are the top five, as percentages:

```text
    ' Paris'  60.3%
  ' located'   5.8%
   ' ______'   5.4%
       ' in'   5.1%
     ' what'   2.7%
```

(Run it yourself and the figures can differ by a point or so, and close neighbours can swap
places: the arithmetic on a graphics card is not exact to the last digit.)

Three things are worth noticing.

**The pieces are not quite words.** Each is a **token**: one entry from a fixed list the model
was built with, about 150,000 entries for this model. A common word with the space before it,
like `' Paris'`, is usually one token; a rare word is split into several. The next guide is
about tokens. Until then, read "token" as "a word or a piece of one".

**"Paris" gets 60%, not 100%.** The model has no idea of a correct answer. It has learned what
tends to come next in text that looks like this, and text that starts "The capital of France
is" goes on in many ways: "located on the Seine", "in the north", "what?", and, on quiz
worksheets, a blank line to fill in. The `' ______'` at 5.4% is almost certainly those
worksheets showing through.

**That function is the whole model.** Text goes in; one probability for each of the 150,000
tokens comes out, all adding up to 1. There is no other output and nothing else it consults: no
database, no web search, no memory of an earlier call.

You can get these numbers yourself. Save this helper as `lm.py`; the later snippets import it.
It sends plain HTTP requests to Ollama, the program that runs the model locally.

```python
import json
import urllib.request


def ollama(endpoint, **body):
    """POST a request to the local Ollama server and return its JSON reply."""
    body = {"model": "slop-qwen3-4b-instruct", "stream": False, **body}
    request = urllib.request.Request(
        f"http://localhost:11434/api/{endpoint}",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request) as response:
        return json.load(response)


def chat(message):
    """Send one user message and return the model's reply."""
    reply = ollama("chat", messages=[{"role": "user", "content": message}],
                   options={"temperature": 0})  # explained in the next section
    return reply["message"]["content"]
```

Then ask for the five likeliest next tokens:

```python
import math

from lm import ollama

reply = ollama(
    "generate",
    prompt="The capital of France is",
    raw=True,  # continue this exact text: no chat formatting added
    logprobs=True,  # return the model's probabilities...
    top_logprobs=5,  # ...for the five likeliest next tokens
    options={"num_predict": 1},  # generate one token only
)
for choice in reply["logprobs"][0]["top_logprobs"]:
    print(f"{choice['token']!r:>12} {math.exp(choice['logprob']):6.1%}")
```

The server reports each probability as its natural logarithm, called a **logprob**, and
`math.exp` turns it back into a probability. `raw=True` asks for the text to be continued
exactly as given, instead of being wrapped in the conversation format a chat model expects.

## An answer is that function called in a loop

A function that predicts one token does not write sentences. A loop does: get the
probabilities, pick one token, add it to the text, ask again. Here are twelve turns of that
loop, each picking the single most likely token:

```python
from lm import ollama

text = "The capital of France is"
for _ in range(12):
    reply = ollama("generate", prompt=text, raw=True,
                   options={"num_predict": 1, "temperature": 0})
    print(repr(reply["response"]), end=" ")
    text += reply["response"]
print()
print(text)
```

```text
' Paris' '.' ' Paris' ' is' ' a' ' city' ' in' ' France' '.' ' So' ',' ' the'
The capital of France is Paris. Paris is a city in France. So, the
```

```mermaid
flowchart LR
    A["Text so far"] --> B["Model: a probability<br>for every token"]
    B --> C["Pick one token"]
    C --> D{"End-of-reply token,<br>or length limit?"}
    D -- no --> E["Add it to the text"]
    E --> A
    D -- yes --> F["Return the new text"]
```

That is all generation is. Every token the model writes becomes input for the next one, so it
writes strictly left to right and cannot go back and change an earlier token. Four consequences
show up in everything you build:

- **Nothing in the loop knows the answer is finished.** Above, the model ran on into "So, the"
  and stopped only because the loop allowed twelve tokens. Chat models are trained to produce a
  special end-of-reply token when a reply is complete, and the server stops at that token or at
  a length limit you set. A reply cut off mid-sentence usually hit the limit.
- **Each token costs one full run of the model.** A 300-token answer is 300 runs, one after
  another. That is why long answers are slow, and why hosted services charge several times
  more for a token the model writes than for a token it reads.
- **The pick does not have to be the top token.** This loop always took the most likely one,
  which is what `"temperature": 0` asks for. By default a server draws at random, weighted by
  the probabilities, so a less likely token sometimes wins and the text goes another way from
  there. That is why the same question can get two differently worded answers. A later guide
  covers the settings that shape the draw.
- **One token at a time does not mean no plan.** Researchers at Anthropic found that a model
  writing a rhyming couplet settles on the rhyming word before it writes the line that leads to
  it. The output arrives one token at a time; the computation behind each token can look ahead.

## A toy model you can run: training is counting

Where do the probabilities come from? Here is a complete language model in standard-library
Python. It learns from five sentences and predicts the next word from the last word alone.

```python
import random
from collections import Counter, defaultdict

corpus = (
    "the capital of france is paris . the capital of italy is rome . "
    "the capital of spain is madrid . paris is in france . rome is in italy ."
).split()

# Training: count which word follows which. These counts are the model's parameters.
counts = defaultdict(Counter)
for word, next_word in zip(corpus, corpus[1:]):
    counts[word][next_word] += 1


def next_word_probabilities(text):
    last = text.split()[-1]  # this tiny model only ever looks at the last word
    total = sum(counts[last].values())
    return {word: n / total for word, n in counts[last].items()}


print(next_word_probabilities("the capital of france is"))

# Generation: call the function in a loop, appending one word each time.
random.seed(7)
text = "the capital of germany is"
while not text.endswith("."):
    probabilities = next_word_probabilities(text)
    text += " " + random.choices(list(probabilities), weights=probabilities.values())[0]
print(text)
```

```text
{'paris': 0.2, 'rome': 0.2, 'madrid': 0.2, 'in': 0.4}
the capital of germany is rome .
```

The first line is everything it knows about what follows "is": in its five sentences, "is" came
before "paris", "rome" and "madrid" once each and before "in" twice. The second line is the
interesting one. Asked about Germany, which it has never seen, it answered "rome": a complete,
confident, wrong sentence. It could not say "I don't know", because "I don't know" was never a
likely continuation in its training text. Remember that for the section on making things up.

Two terms just became concrete:

- **Training** is fitting a model's numbers to example text. Here it is counting.
- **Parameters**, also called **weights**, are the numbers training produces and the function
  uses. Here they are the counts.

A real language model changes three things and keeps the rest.

1. It looks at all of the text so far, not just the last word. The design that made this work
   at scale is the **transformer**, published by Google researchers in 2017: at every position,
   the model can draw on every earlier token. That is how "capital of Germany is" and "capital
   of France is" get different predictions.
2. Its parameters are not counts in a table but billions of numbers in many layers of
   arithmetic. Training starts them at random and adjusts them a little at a time, so that the
   token that really came next in the training text gets a higher probability, over trillions
   of tokens.
3. Because of that, it **generalises**: it gives sensible probabilities for text it has never
   seen, which includes almost every question you will ask it.

What stays the same: text in, probabilities out, a loop around it, and no built-in "I don't
know".

The usual analogy is the next-word suggestion on a phone keyboard. It is right about the job:
predict what comes next from what came before. It breaks down on scale. A keyboard looks at the
last few words and learned from comparatively little text; a language model takes in thousands
of tokens at once and learned from a large share of the public internet. At that scale, the
likely continuation of "Translate into French:" and a sentence is a translation, and of a
function signature and its docstring, a working body. "Just autocomplete" undersells what the
scale buys, but it does not change what kind of thing it is.

## Training and using are separate events

### What "4B" means

Model names usually carry a parameter count. Qwen3 4B has about 4.0 billion parameters. The
course's embedding model (see the table below) has 137 million. The largest hosted models are
thought to have hundreds of billions or more; their providers do not publish the number.

Some arithmetic with real figures:

- 4.0 billion numbers at 16 bits each would be 8 GB. The copy the course downloads stores them
  at about 5 bits each on average (a compression called quantization, covered in a later guide),
  so the file is 2.5 GB.
- The Qwen3 models were trained on about 36 trillion tokens of text in 119 languages, according
  to their technical report: on the order of a hundred terabytes.
- So the file is tens of thousands of times smaller than the text it learned from. It cannot
  contain that text. What survives is patterns, and facts that appeared often enough to become
  patterns: "Paris" after "the capital of France is" appears in countless documents. A fact
  that appeared a handful of times comes out blurred, or not at all.

### Training once, inference every time

Training happens once, before you download the file, on large clusters of machines over weeks
or months. Using the model is called **inference**, and it happens every time you call it.
Inference only reads the weights. It never writes them.

```mermaid
flowchart LR
    subgraph training ["Training: once, before you download it"]
        T1["Trillions of tokens of text"] --> T2["Adjust the numbers to predict<br>the next token better"]
    end
    T2 --> W[("Weights file:<br>4 billion numbers, 2.5 GB")]
    subgraph inference ["Inference: every call you make"]
        P["Your text"] --> M["Compute probabilities,<br>pick, repeat"] --> R["Generated text"]
    end
    W --> M
```

Training has two main stages, and they explain why a chat model behaves as it does.

1. **Pretraining** on a huge mix of web pages, books and code teaches next-token prediction.
   The result, a **base model**, continues text. Give it a question and it may well continue
   with three more questions, as if it were halfway down an exam paper.
2. **Fine-tuning**, more training on a smaller, targeted set of text, turns the base model into
   a **chat model**, also called an **instruct model**. The extra text is example
   conversations, plus ratings of which answers people preferred. Afterwards, the most
   likely continuation of a question is a helpful answer followed by an end-of-reply token.
   OpenAI's InstructGPT paper (2022) described this recipe, and almost every chat model since
   follows a version of it.

A chat model is still a next-token predictor. Fine-tuning changed which continuations are
likely, not what kind of thing the model is.

### So does it learn from your conversation?

No. The weights are the same before and after your chat, and the same for every user. When a
chat product seems to remember, one of three things is happening:

- the application resends the whole conversation with every message (the next guide shows
  this);
- a "memory" feature saved notes about you and adds them, as text, to later prompts;
- the provider uses conversations to train a future model, depending on the product and your
  settings. That is a new weights file released later, not the model changing while you talk.

## Why it knows things, and why it makes things up

Ask the local model about a Python feature, at temperature 0 so the answer barely changes
from run to run:

```python
from lm import chat

question = ("What does PEP 750 add to Python, and which Python version is it in? "
            "Answer in two sentences.")
print(chat(question))
```

```text
PEP 750 adds support for the `__future__` module to enable the use of the `annotations`
feature in Python, allowing type hints to be used in a more consistent and forward-compatible
way. It was introduced in Python 3.7.
```

Your wording may differ slightly; the substance will not. Every claim is wrong. PEP 750 adds
template strings (t-strings) to Python 3.14. It was written in July 2024 and accepted in April
2025, so the model saw little or no text about it. Yet the answer reads exactly like a right
one: the right length, a calm tone, a plausible topic (`from __future__ import annotations`
really did arrive in Python 3.7, from a different PEP).

Now put the facts in the text:

```python
from lm import chat

notes = """Release notes, Python 3.14 (released 7 October 2025):
- PEP 750: Template string literals. A t-string such as t"Hello {name}" creates a
  Template object that keeps the literal text and the interpolated values apart,
  instead of a finished str.
- PEP 784: Zstandard support in the standard library, in the new compression.zstd module.
"""
print(chat(notes + "\nUsing only the release notes above: What does PEP 750 add to "
           "Python, and which Python version is it in? Answer in two sentences."))
```

```text
PEP 750 adds template string literals, allowing t"Hello {name}" to create a Template object
that separates the literal text from interpolated values. This feature is part of Python 3.14.
```

Same model, same weights, a correct answer. Nothing was learned between the two calls. The
second prompt made the true continuation the likely one.

The general rule has three parts.

- **What a model knows** is whatever patterns its training text left in the weights: strong for
  facts that appeared often, weak for rare ones, missing for anything after the training text
  was collected. That date is the model's **knowledge cutoff**. Asking the model for its cutoff
  only produces more generated text: the local model says "October 2024", which is a plausible
  continuation, not a lookup.
- **Hallucination** is the usual name for "plausible but false statements generated by language
  models" (OpenAI's definition). It is not a malfunction. It is the loop doing what it always
  does, producing a likely continuation, on a question where the likely-sounding answer and the
  true one differ. A 2025 OpenAI paper names two pressures behind it: next-token training cannot
  learn arbitrary rare facts from patterns (their example is a person's birthday), and the tests
  models are tuned against usually score "I don't know" as zero, so a guess pays better than an
  honest blank.
- **Chat models are trained to decline sometimes**, and larger ones do it more reliably.
  Anthropic's researchers found that inside Claude, "I can't answer" is the default, switched
  off when the model recognises a name; a hallucination is often that switch firing on a name it
  only half knows. A 4B model declines less often, as the PEP 750 answer shows.

The conclusion the rest of the course builds on: **fluency is not evidence.** When an answer has
to be right, put the facts in the prompt and check the output against them in code. Finding the
right facts with a search and putting them in the prompt automatically is called
retrieval-augmented generation (RAG), and a later guide is about it.

## Kinds of models, and what size buys you

The same idea, a network trained on text, comes in several kinds. The course runs the first
three locally.

| Kind | Takes | Returns | Course example | Used for |
|---|---|---|---|---|
| Chat (instruct) model | a conversation | text | `slop-qwen3-4b-instruct` (Qwen3 4B) | answering, extracting, summarising, grading |
| Embedding model | a text | a fixed-length list of numbers, 768 here | `slop-nomic-embed-text` (137 million parameters) | search by meaning |
| Classifier or guard model | a conversation | a label: `safe`, or `unsafe` and a category such as `S2` | `slop-llama-guard3` (Llama Guard 3 1B) | screening what goes in and comes out |
| Reasoning ("thinking") model | a conversation | written-out working, then an answer | a Qwen3 model with thinking switched on, in [lab 61](../labs/61-reasoning-mode-control.md) | multi-step maths, code and planning |
| Base model | raw text | a continuation | not used directly | the starting point for fine-tuning |

An embedding model does not generate text at all: it returns numbers arranged so that texts
with similar meanings get similar numbers (a later guide covers them). A reasoning model is a
chat model trained to write out its working before the answer, as OpenAI's o-series and
DeepSeek-R1 do. The working is ordinary generated tokens, so hard problems come out right more
often and every answer takes longer and costs more.

Size is a trade, not a ranking.

- **Small local models** (roughly 1 to 10 billion parameters) fit in a few GB of graphics-card
  memory, keep your data on your computer and cost nothing per call. They are weaker at rare
  facts (fewer parameters to hold them, as PEP 750 showed), long chains of reasoning, many
  instructions at once and long documents. They are good at work where the information is
  already in the prompt: extracting, classifying, summarising, answering from given passages.
- **Large hosted models** are better at all of those. They cost money per token, send your data
  to a third party, and the exact model behind a name can change.

A 4B model is not a toy. On the benchmark table its makers published, this one scores 69.6 on
MMLU-Pro, a hard multiple-choice knowledge test: level with a 30-billion-parameter model from
the same family (69.1) and above OpenAI's small hosted GPT-4.1 nano (62.8). Those are the
vendor's numbers on a general test. Whether a model is good enough for your task is something
you measure on your task, and the course teaches you how.

## Where the model runs

On its own, a model is a file of numbers, and something has to load it and run the loop.
Locally that is **Ollama**: a server that loads model files into your graphics card's memory (or
ordinary memory, more slowly, without one) and answers HTTP requests on `localhost:11434`. The
snippets above are plain HTTP POSTs to it. A cloud API from OpenAI, Anthropic, Google or anyone
else is the same contract on someone else's hardware: you POST text with an API key, their
servers run the loop on their weights, and you get text, a token count and a bill per token.

```mermaid
flowchart LR
    code["Your code"] -- "HTTP: text in, text out" --> ollama["Ollama on localhost:11434"]
    ollama --> gpu["Weights in your<br>graphics card's memory"]
    code -- "HTTPS + API key: same shape" --> cloud["A provider's API"]
    cloud --> dc["Their weights<br>on their machines"]
```

The contracts are close enough that one client library talks to both. Ollama also accepts
OpenAI-style requests, so this snippet, using the `openai` package (the course's environment has
it: run it with `uv run python` from the checkout), talks to the local model. Point `base_url`
at a provider, give it a real key, and the same code talks to the cloud.

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:11434/v1", api_key="unused-locally")
reply = client.chat.completions.create(
    model="slop-qwen3-4b-instruct",
    messages=[{"role": "user", "content": "Name the capital of France in one word."}],
)
print(reply.choices[0].message.content)
print("tokens in:", reply.usage.prompt_tokens, "out:", reply.usage.completion_tokens)
```

```text
Paris
tokens in: 17 out: 2
```

Seventeen tokens went in for an eight-word question, because the server wrapped the message in
the conversation format the model was trained on. Two came out: "Paris" and the end-of-reply
token. The next guide opens up that wrapping.

## The shape of every LLM application

Here is a complete, if tiny, LLM application: find which line of some release notes is about a
topic.

```python
from lm import chat

NOTES = [
    "PEP 750: Template string literals",
    "PEP 758: Allow except and except* expressions without brackets",
    "PEP 779: Free-threaded Python is officially supported",
    "PEP 784: Zstandard support in the standard library",
]


def find_note(topic):
    # 1. Build the prompt: the data, the question, the shape of reply wanted.
    numbered = "\n".join(f"{i}. {line}" for i, line in enumerate(NOTES, 1))
    prompt = (f"Release notes:\n{numbered}\n\nWhich line is about {topic}? "
              "Reply with the line number only, or 0 if no line is.")
    # 2. Call the model.
    reply = chat(prompt).strip()
    # 3. Check what came back before anything else uses it.
    if not reply.isdigit() or int(reply) > len(NOTES):
        raise ValueError(f"expected a line number, got {reply!r}")
    return NOTES[int(reply) - 1] if int(reply) else None


print(find_note("running Python without the global interpreter lock"))
print(find_note("compressing files"))
print(find_note("a faster start-up time"))
```

```text
PEP 779: Free-threaded Python is officially supported
PEP 784: Zstandard support in the standard library
None
```

Take away the frameworks and every LLM application has this shape: **ordinary code builds a
prompt, calls the function, and checks what comes back.** Step 3 is not optional. The reply is
text from a loop that picks likely tokens, and likely is not the same as valid: a reply of
`Line 3`, or `5`, is caught here instead of crashing the lookup or returning the wrong line.

The rest of the course is variations on those three steps:

- Building the prompt from a search over documents is **RAG**.
- Asking for an exact shape of reply and validating it is **structured output**.
- Running the checks over hundreds of questions with known answers is an **eval**.
- Letting the reply choose the next step (search again, call a tool, or finish) is an **agent**.
- Checks on what goes in and what comes out, against attacks and leaks, are **guardrails**.

Each has its own guide and labs. None of them changes what the model is.

## Common misconceptions

**"It looks the answer up in a database or on the internet."** It computes probabilities from
its weights; there is nothing else to consult. When a product does search, application code runs
the search and pastes the results into the prompt as text, as in the release-notes example. If
the search finds nothing useful, the model answers from its patterns anyway, unless the code
stops it.

**"It learns from my conversation, or remembers me."** Inference never changes the weights. What
looks like memory is text: the conversation resent on every call, or saved notes added to the
prompt. Start a new conversation without them and it is gone.

**"A confident, fluent answer is a correct one."** Fluency is what training produces, for false
answers as much as true ones. The PEP 750 answer was fluent, specific and wrong. A confident tone
tells you nothing; a check against a source tells you the most.

**"Bigger is always better; a 4B model is a toy."** Bigger models know more and reason further,
at a cost in memory, money, speed and privacy. When the facts are in the prompt and the output is
checked, a small model often does well enough. A measurement on your task, not the parameter
count, is how you find out.

**"To learn about the model, ask it."** What a model says about its cutoff, its size or how it
reached an answer is generated text like everything else it writes. Read the model card (the
documentation its makers publish), or measure.

## Check yourself

1. The model gave `' Paris'` 60.3%. What does the other 40% tell you about what it learned?

   <details><summary>Answer</summary>

   That it learned how text continues, not what is true. In its training text, "The capital of
   France is" is often followed by other things: "located", "in", a blank on a quiz worksheet.
   The probability says how text like this tends to go on, not how sure the model is of a fact.

   </details>

2. You send the same question twice and get two differently worded answers. Did the model
   change between the calls?

   <details><summary>Answer</summary>

   No. The weights are fixed during inference. The server picked tokens by a weighted random
   draw, and a different pick early on sends the rest of the text another way. Always taking the
   top token (temperature 0) usually gives the same text both times.

   </details>

3. A colleague suggests: "We'll explain our product in a long first message and the model will
   learn it." What actually happens?

   <details><summary>Answer</summary>

   Nothing is learned. The explanation only has an effect while it is part of the text sent with
   each call, so the application has to resend it, or the relevant parts of it, every time. In a
   new conversation without it, the model knows nothing about the product.

   </details>

4. The toy model said the capital of Germany is Rome. What does that have in common with the
   PEP 750 answer?

   <details><summary>Answer</summary>

   Both are the loop producing a likely continuation where the true answer is not among the
   patterns it learned. Neither has anything that checks facts, and "I don't know" only comes
   out if it is a likely continuation. Chat training makes declining more likely, not certain,
   and less so in small models.

   </details>

5. The raw continuation ran on into "So, the". Why did it not stop at "Paris.", and what makes a
   chat reply stop?

   <details><summary>Answer</summary>

   Nothing in plain text marks an answer as finished, so the loop stopped only at its
   twelve-token limit. Chat models are trained to produce an end-of-reply token, and the server
   stops when it sees one or when the reply reaches the length limit.

   </details>

6. A model has 8 billion parameters stored at about 5 bits each. Roughly how big is the file?
   And at 16 bits each?

   <details><summary>Answer</summary>

   8 billion × 5 bits ÷ 8 bits per byte = 5 GB. At 16 bits, 16 GB. Running it needs more memory
   than the file alone; a later guide explains where the rest goes.

   </details>

7. You have to answer questions about your team's internal wiki with a small local model. From
   this guide alone: what goes in the prompt, and what should your code do with the reply?

   <details><summary>Answer</summary>

   The relevant wiki passages, found by a search, plus the question and an instruction to answer
   only from those passages. The model has never seen your wiki; without the passages it will
   produce a plausible invention. Then check the reply in code: the expected shape, that it
   rests on the passages, and "not found" as an allowed outcome instead of a guess passed on.
   That is RAG with output checks, the core of this course.

   </details>

8. Which kind of model would you use (a) to find wiki pages that mean the same as a question
   worded differently, and (b) to flag a message asking how to break into a house?

   <details><summary>Answer</summary>

   (a) An embedding model: it turns texts into numbers, and similar meanings get similar
   numbers. (b) A guard (classifier) model: it labels a conversation `safe`, or `unsafe` with a
   category.

   </details>

## Go deeper

- [Large Language Models explained briefly](https://www.youtube.com/watch?v=LPZh9BOjkQs),
  3Blue1Brown, 8 minutes. The next-word function and how training tunes it, animated. Watch it
  first if you think in pictures.
- [Large language models, explained with a minimum of math and jargon](https://www.understandingai.org/p/large-language-models-explained-with),
  Timothy B. Lee and Sean Trott. What happens inside the function (word vectors, attention,
  training), for an engineer who wants the mechanism without the maths.
- [Intro to Large Language Models](https://www.youtube.com/watch?v=zjkBMFhNj_g), Andrej
  Karpathy, 1 hour. A model as a parameters file plus a small program that runs it, and how
  pretraining and fine-tuning make an assistant. The best single hour on the big picture. His
  [Deep Dive into LLMs like ChatGPT](https://www.youtube.com/watch?v=7xTGNNLPyMI) is the
  3.5-hour version, hallucinations included.
- [Why language models hallucinate](https://openai.com/index/why-language-models-hallucinate/),
  OpenAI, with [the paper](https://arxiv.org/abs/2509.04664) behind it. The argument that both
  training and test scoring reward guessing. The post is short; the paper has the detail.
- [Tracing the thoughts of a large language model](https://www.anthropic.com/research/tracing-thoughts-language-model),
  Anthropic. What researchers found inside a model: planning ahead, the default refusal, and how
  hallucinations slip past it.
- [The spelled-out intro to language modeling: building makemore](https://www.youtube.com/watch?v=PaCmpygFfXo),
  Andrej Karpathy, 2 hours. Builds the counting model from this guide in Python, then trains a
  small neural network to do the same job. For engineers who want to write one.
- [Ollama API: generate a response](https://docs.ollama.com/api/generate). Every option the
  snippets here used, and the rest. Keep it open while you experiment.

## Try it here

Once `make setup` has finished:

- `ollama list` shows the three local models from the table and their file sizes;
  `ollama show slop-qwen3-4b-instruct` shows the parameter count and how the numbers are stored.
- `./slop ask --context "What is reciprocal rank fusion?"` runs the three-step shape for real:
  the passages a search found and pasted into the prompt, the answer, and a last line with the
  number of model calls and the tokens in and out.
- [Your first hour](../first-hour.md), after the next two guides, asks a first question and says
  in plain words what each part of the answer shows.
- Later, [lab 65](../labs/65-tokens-sampling-logprobs.md) measures the model's probabilities on
  the course's own questions, and [lab 66](../labs/66-agent-loop-by-hand.md) writes, by hand,
  the loop that lets a model call tools, against the same HTTP API used here.
