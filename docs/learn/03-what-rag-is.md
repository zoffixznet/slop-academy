# RAG from first principles: answering from documents instead of memory

About 30 minutes. This guide builds on
[What a language model actually does with your text](01-how-language-models-work.md) and
[Tokens, the context window and what a chat really is](02-tokens-context-and-chat.md).

## Why this matters

Here is a question about LangGraph, a Python library for building workflows around models,
put to a small local model with nothing to look it up in:

> **Q:** In LangGraph, when I resume a graph after interrupt(), does the node carry on from
> the line where interrupt() was called?
>
> **A:** No, [...] Instead, execution resumes at the next node in the graph's workflow, as the
> interrupt only pauses the current node and does not preserve its internal state or
> execution position.

"No" is right. Everything after it is made up. LangGraph runs the *same* node again from its
first line, so any code before `interrupt()` runs twice. If that code writes to a database,
you get duplicate rows. The answer reads just as confidently as a correct one would, and
nothing in it tells you which half to trust.

The fix is not a bigger model. It is to stop asking the model to remember, and to hand it the
relevant page instead. That is retrieval-augmented generation, RAG for short, and it is how
most systems that answer questions about a company's own documents work, including the one you
will run in your first hour of this course. This guide builds that pipeline from nothing. By
the end you will know what each step does, why documents are cut into pieces and what the size
of the pieces changes, how to make a citation something you can check rather than trust, and
the first question to ask when an answer comes out wrong.

## RAG by hand, in two calls

Start with the smallest version possible: ask the question twice, once on its own and once
with the paragraph that answers it pasted above. The script below talks to a local model
through Ollama's HTTP API using only the standard library. It needs Ollama running and the
course's model pulled, which `make models` does during your first hour.

```python
import json
import urllib.request


def ask(prompt):
    """Send one user message to the local model and return its reply."""
    body = {"model": "slop-qwen3-4b-instruct", "stream": False,
            "messages": [{"role": "user", "content": prompt}]}
    req = urllib.request.Request("http://localhost:11434/api/chat",
                                 data=json.dumps(body).encode())
    with urllib.request.urlopen(req) as resp:
        return json.load(resp)["message"]["content"]


question = ("In LangGraph, when I resume a graph after interrupt(), does the node carry on "
            "from the line where interrupt() was called? Answer in two sentences.")

passage = """When execution resumes (after you provide the requested input), the runtime
restarts the entire node from the beginning; it does not resume from the exact line where
interrupt was called. This means any code that ran before the interrupt will execute again."""

print("CLOSED BOOK:", ask(question))
print("OPEN BOOK:", ask(f"Answer from this passage only.\n\n{passage}\n\nQuestion: {question}"))
```

Typical output:

```text
CLOSED BOOK: No, when you resume a graph after `interrupt()`, the node does not carry on from
the line where `interrupt()` was called. Instead, execution resumes at the next node in the
graph's workflow, as the interrupt only pauses the current node and does not preserve its
internal state or execution position.
OPEN BOOK: No, the node does not carry on from the line where interrupt() was called. When
execution resumes, the runtime restarts the entire node from the beginning.
```

Your wording will differ. Run it a few times and the closed-book answer may even come out
right once, which is its own problem: you cannot tell which runs those are.

What changed between the two calls? Not the model. Its weights were the same numbers both
times, and using a model never changes them (the first guide covers why). Only the text
changed. In the first call the model could only produce whatever reads as plausible given its
training. In the second, the most plausible continuation is the one that agrees with the
passage in front of it.

That is the whole idea, in three steps:

1. **Retrieve**: find the passage that answers the question.
2. **Augment**: put it into the prompt, with an instruction to answer from it.
3. **Generate**: let the model write the answer.

The name comes from a 2020 paper by Patrick Lewis and colleagues at Facebook AI Research. They
called what a model learned in training its *parametric memory* (stored in its parameters, the
weights) and a searchable collection of documents its *non-parametric memory* (stored outside
the model, where you can read it, change it and point at it). The paper trained its search and
its model together. Most systems built today join an off-the-shelf search to an off-the-shelf
model instead, but the shape is the same.

**An analogy.** It is the difference between a closed-book exam and an open-book one (IBM
Research uses the same comparison). Closed book, you answer from memory, and when memory runs
out you are tempted to write something that sounds right. Open book, you look the answer up
and work from the page. The analogy breaks in two places. A student who reads the book
remembers some of it next time; the model remembers nothing, and every question starts again
from the same weights. And an open book only helps if you open it at the right page. Finding
that page is most of the work in RAG.

## Why not paste in everything?

If handing the model the page works, why search at all? Why not put all the documentation into
every prompt?

Do the arithmetic. LangGraph's full documentation page on interrupts is about 56,000
characters, roughly 13,000 tokens. The local model in this course runs with a context window of
8,192 tokens, the fixed budget that the prompt and the answer share (the second guide explains
it). One page does not fit. The documentation the course answers from is well over a million
tokens.

Large hosted models accept 200,000 tokens or more, and for them a small document set can fit.
Anthropic's advice is that below about 200,000 tokens, roughly 500 pages, you can often skip
retrieval and send everything. Even when it fits, three costs remain:

- **Money.** Input tokens are billed on every call. A 150,000-token prompt answered 1,000 times
  a day is 150 million input tokens a day. Providers discount a prompt whose opening repeats
  from call to call (prompt caching), which shrinks this bill without removing it.
- **Time.** The model has to read the whole prompt before the first word of the answer appears.
- **Attention.** Models use long inputs unevenly. The 2023 study "Lost in the Middle" found
  accuracy was often highest when the relevant text sat at the start or end of the input, and
  dropped when it was in the middle.

RAG sends only what one question needs: a handful of passages of a few hundred tokens each,
instead of the whole library.

## Two phases: index once, answer every time

A RAG system does its work in two separate phases.

```mermaid
flowchart LR
    subgraph indexing["Indexing: once, and again when the documents change"]
        D[Documents] --> L[Load and clean] --> S[Split into chunks] --> M[Make searchable] --> I[(Index)]
    end
    subgraph answering["Answering: every question"]
        Q[Question] --> R[Search the index] --> P["Build the prompt:<br/>rules + passages + question"] --> G[Model writes the answer] --> C[Check the reply in code]
    end
    I --> R
```

**Indexing** happens before anyone asks anything:

1. **Load**: read each document and reduce it to clean text, without navigation bars, HTML
   tags or other markup that would only add noise.
2. **Split**: cut each document into **chunks**, pieces small enough that several fit in one
   prompt. Each chunk keeps a record of where it came from (file, heading, link) and gets an
   id.
3. **Make searchable**: build an **index**, a data structure that takes a question and quickly
   returns the chunks most likely to answer it, best first.

**Answering** happens for every question:

1. **Search**: run the question against the index and keep the **top k** results, meaning the
   k best-ranked chunks. k is a setting, commonly somewhere between 3 and 10.
2. **Build the prompt**: the rules, the chunks (each labelled with its id), then the question.
3. **Generate**: one model call.
4. **Check**: ordinary code verifies the reply, for example that every cited id is one of the
   chunks that was sent.

How does search decide which chunks "most likely answer" a question? There are two main
families. Keyword search scores a chunk by the words it shares with the question. Embedding
search compares meaning, so it can match "re-run" with "restarts". The next two guides build
both from scratch:
[Embeddings: turning meaning into numbers you can search](04-embeddings-and-similarity.md) and
[Keyword search, hybrid search and how two rankings become one](05-keyword-and-hybrid-search.md).
For now, treat search as a black box: give it a question and a number k, get back the k best
chunks in order.

Here is what the model receives in the answering phase, with three retrieved chunks:

```text
Answer the question using only the passages below.
Reply with JSON: {"answer": "...", "citations": [{"id": "p1", "quote": "..."}]}
[...]

[p1] To use interrupt, you need a checkpointer to persist the graph state and a thread ID in
your config so the runtime knows which state to resume from.

[p2] The value passed to Command(resume=...) becomes the return value of the interrupt call.

[p3] When execution resumes, the runtime restarts the entire node from the beginning; it does
not resume from the exact line where interrupt was called. [...]

Question: What happens to code that ran before interrupt() when the graph resumes?
```

The model has no idea a search happened. It gets one block of text and continues it, exactly as
in the two calls above. Everything that makes this "RAG" is ordinary code that runs before and
after that single call.

Two consequences follow from the split into phases:

- **Changing how you index means rebuilding the index.** A new chunk size, a different way of
  cleaning the text, a different search method: none of it affects answers until the
  documents are indexed again. A change to the prompt, by contrast, applies on the next
  question.
- **Keeping answers current is an indexing job, not a training job.** When the documentation
  changes, re-index the changed pages and the next answer uses the new text. The model is never
  touched.

## Chunking: why documents are cut up, and what size changes

A whole page is usually the wrong unit to retrieve. It is too long to send several of, and it
covers many topics, so it is a mediocre match for any single question. So documents are cut
into chunks. How you cut them decides what search can find.

### One page, two sizes

Save this page as `page.md`. It is LangGraph's documentation page on interrupts, shortened and
lightly reworded.

```markdown
# Interrupts

Interrupts allow you to pause graph execution at specific points and wait for external input before continuing. When an interrupt is triggered, LangGraph saves the graph state using its persistence layer and waits indefinitely until you resume execution.

## Pause using interrupt

The interrupt function pauses graph execution and returns a value to the caller. To use interrupt, you need a checkpointer to persist the graph state, a thread ID in your config so the runtime knows which state to resume from, and a call to interrupt() where you want to pause.

## Resuming interrupts

After an interrupt pauses execution, you resume the graph by invoking it again with a Command that contains the resume value. You must use the same thread ID when resuming that was used when the interrupt occurred. The value passed to Command(resume=...) becomes the return value of the interrupt call.

## Rules of interrupts

When you call interrupt within a node, LangGraph suspends execution by raising an exception that signals the runtime to pause. This exception propagates up through the call stack and is caught by the runtime, which notifies the graph to save the current state and wait for external input.

When execution resumes, the runtime restarts the entire node from the beginning; it does not resume from the exact line where interrupt was called. This means any code that ran before the interrupt will execute again.

### Do not wrap interrupt calls in try/except

The way that interrupt pauses execution at the point of the call is by throwing a special exception. If you wrap the interrupt call in a try/except block, you will catch this exception and the interrupt will not be passed back to the graph.

### Side effects called before interrupt must be idempotent

Because interrupts work by re-running the nodes they were called from, side effects called before interrupt should be idempotent. For example, an API call that updates a record, placed before interrupt, will run again when the node is resumed, potentially creating duplicate records.
```

This splitter, saved as `chunks.py` next to it, fills each chunk with whole paragraphs (or
whole sentences, when a paragraph is too long) up to a size limit in characters. Then it cuts
the page at 300 and at 2,000 characters and finds the chunk holding the answer to "what happens
when execution resumes?":

```python
import re


def split(text, size):
    """Cut text into chunks of at most `size` characters, at paragraph or sentence ends."""
    pieces = []
    for para in text.split("\n\n"):
        pieces += [para] if len(para) <= size else re.split(r"(?<=[.;])\s+", para)
    chunks = [""]
    for piece in pieces:
        if chunks[-1] and len(chunks[-1]) + len(piece) > size:
            chunks.append("")
        chunks[-1] += piece + "\n\n"
    return [c.strip() for c in chunks]


page = open("page.md").read()
for size in (300, 2000):
    chunks = split(page, size)
    hit = next(i for i, c in enumerate(chunks) if "restarts the entire node" in c)
    print(f"--- size {size}: {len(chunks)} chunks; the answer is in chunk {hit + 1}, "
          f"{len(chunks[hit])} characters:")
    print(chunks[hit] if size == 300 else chunks[hit][:200] + " [...]")
```

```text
--- size 300: 9 chunks; the answer is in chunk 6, 264 characters:
When execution resumes, the runtime restarts the entire node from the beginning; it does not resume from the exact line where interrupt was called. This means any code that ran before the interrupt will execute again.

### Do not wrap interrupt calls in try/except
--- size 2000: 2 chunks; the answer is in chunk 1, 1784 characters:
# Interrupts

Interrupts allow you to pause graph execution at specific points and wait for external input before continuing. When an interrupt is triggered, LangGraph saves the graph state using its  [...]
```

**At 300 characters** the page becomes 9 chunks, and the answer sits in a chunk of two
sentences. If search finds it, the model gets exactly the fact it needs, for about 50 tokens.
But read that chunk as if it were all you had:

- It never says "LangGraph", and it does not say which rule it belongs to. A keyword search
  for a question that names LangGraph will favour chunks that name it too.
- It ends with the *next* section's heading, about try/except, glued on. The splitter only
  counts characters, so it has no idea a heading starts a new topic.
- Print all 9 chunks and you will find chunk 8 is nothing but the heading "Side effects called
  before interrupt must be idempotent", 59 characters, while the paragraph that explains it
  went into chunk 9 without its heading.
- A question like "why must code before interrupt() be idempotent?" needs chunk 6 (the node
  runs again) and chunk 9 (so side effects repeat). Both have to be retrieved for a complete
  answer.

**At 2,000 characters** the page becomes 2 chunks. The answer sits in the first one, 1,784
characters long, together with the introduction, how to pause, how to resume and the try/except
rule. Nothing is cut apart, but:

- Search judges each chunk as a whole. A chunk about six things is a so-so match for a question
  about one of them, and a focused chunk from some other page can outrank it.
- It costs about 350 tokens of prompt to deliver one sentence of answer. With k set to 5 and
  every chunk this size, that is 1,750 tokens per question, most of it text the question did not
  need and the model has to read past.

The general rule: **chunk size trades precision against context.** Small chunks are focused and
cheap to send, but they lose the surrounding context that made them findable and they split
answers that span paragraphs. Large chunks keep context, but they blur the match and fill the
prompt. Neither direction is "safe"; the best size depends on your documents and your questions.

One published measurement gives a sense of scale. Chroma's 2024 chunking study retrieved five
chunks per question. Chunks of 800 tokens with 400 tokens of overlap (the default for OpenAI's
hosted file search) found 85.4% of the relevant text. Chunks of 200 tokens with no overlap found
88.1%, while sending a quarter as many tokens to the model. That is one benchmark with one
search model; on documents whose answers span whole sections, small chunks can lose. That is
why chunk size is something you measure rather than pick from a blog post.

A note on units: some tools count chunk size in characters, others in tokens. English prose
averages roughly four characters per token, so 1,200 characters is about 300 tokens.

### Overlap

Cut a sentence at a fixed character count and you can split a fact in half. Here is one
sentence from the page cut every 60 characters:

```text
'When execution resumes, the runtime restarts the entire node'
' from the beginning; it does not resume from the exact line '
'where interrupt was called.'
```

"Restarts the entire node" and "from the beginning" are now in different chunks, and neither
says the whole thing. **Overlap** repeats the end of each chunk at the start of the next. With
20 characters of overlap:

```text
'When execution resumes, the runtime restarts the entire node'
'arts the entire node from the beginning; it does not resume '
' it does not resume from the exact line where interrupt was '
'where interrupt was called.'
```

Now one chunk holds "the entire node from the beginning". The price: four chunks instead of
three, and the same words can come back twice in one search, using prompt space twice.
Splitters that cut at paragraph and sentence ends, like the one above, need less overlap. The
Chroma study found its effect mixed: it helped in some settings and slightly hurt in others.

### Split on structure, and keep the heading

Most documents already say where their topics start: headings. A better splitter cuts at
headings first, and only then by size, and starts every chunk with its **heading path**, the
chain of headings above it. Add this to the end of `chunks.py`:

```python
def split_on_headings(text, size):
    """Split at headings first, then by size; start every chunk with its heading path."""
    chunks, path = [], []
    for section in re.split(r"\n(?=#)", text):
        heading, _, body = section.partition("\n")
        level = len(heading) - len(heading.lstrip("#"))
        path = path[: level - 1] + [heading.lstrip("# ")]
        for piece in split(body.strip(), size):
            chunks.append(" > ".join(path) + "\n" + piece)
    return chunks


for chunk in split_on_headings(page, 300):
    if "restarts the entire node" in chunk:
        print(chunk)
```

Run it again. After the earlier output, it prints:

```text
Interrupts > Rules of interrupts
When execution resumes, the runtime restarts the entire node from the beginning; it does not resume from the exact line where interrupt was called. This means any code that ran before the interrupt will execute again.
```

Same 300-character limit, better chunk: no stray heading at the end, and the first line says
what it is about, both to search and to the model reading it later. Anthropic's "contextual
retrieval" pushes the same idea further: before indexing, a model writes a sentence of context
for every chunk (which document, which section, what it refers to), and that sentence is
indexed with the chunk. In their tests, doing this for both keyword and embedding search cut
failed retrievals by 49%.

### Predicting what a change does

Before you change chunking, write down what you expect. Then measure.

| You change | Expect |
|---|---|
| Smaller chunks | More chunks, each about one thing. Single-fact questions often rank the right chunk higher. Answers that span paragraphs get split, so those questions can get worse. Prompts get shorter. |
| Larger chunks | Fewer chunks, context kept. Matches get blurrier, so the right chunk can drop in rank. Prompts get longer and noisier. |
| More overlap | More chunks and more duplicate text in results. Fewer facts cut in half at a boundary. |
| Split on headings | Chunks follow topics. Very short sections become very short chunks, unless they carry their heading path. |
| Anything above | Nothing changes until the documents are indexed again. |

## Grounding: answer from the passages, or say so

An answer is **grounded** when every claim in it is supported by the passages the model was
given, rather than by what it remembers. You cannot make a model grounded, but you can ask for
it in a form your code can check. This script sends three passages and asks for JSON that names
the passage behind each claim and quotes it word for word. Save it as `grounded.py`; it takes
the question as its argument:

```python
import json
import sys
import urllib.request

PASSAGES = {
    "p1": "To use interrupt, you need a checkpointer to persist the graph state "
          "and a thread ID in your config so the runtime knows which state to resume from.",
    "p2": "The value passed to Command(resume=...) becomes the return value of the "
          "interrupt call.",
    "p3": "When execution resumes, the runtime restarts the entire node from the "
          "beginning; it does not resume from the exact line where interrupt was "
          "called. This means any code that ran before the interrupt will execute again.",
}

RULES = """Answer the question using only the passages below.
Reply with JSON: {"answer": "...", "citations": [{"id": "p1", "quote": "..."}]}
Each quote must be copied word for word from the passage it cites.
If the passages do not contain the answer, reply {"answer": null, "citations": []}."""


def ask_json(prompt):
    """Send one user message, require a JSON reply, and parse it."""
    body = {"model": "slop-qwen3-4b-instruct", "stream": False, "format": "json",
            "messages": [{"role": "user", "content": prompt}]}
    req = urllib.request.Request("http://localhost:11434/api/chat",
                                 data=json.dumps(body).encode())
    with urllib.request.urlopen(req) as resp:
        return json.loads(json.load(resp)["message"]["content"])


question = sys.argv[1]
passages = "\n\n".join(f"[{pid}] {text}" for pid, text in PASSAGES.items())
prompt = f"{RULES}\n\n{passages}\n\nQuestion: {question}"
print(json.dumps(ask_json(prompt), indent=2))
```

```sh
python3 grounded.py "What happens to code that ran before interrupt() when the graph resumes?"
```

It cites `p3` and quotes it:

```json
{
  "answer": "When execution resumes, the runtime restarts the entire node from the beginning; it does not resume from the exact line where interrupt was called. This means any code that ran before the interrupt will execute again.",
  "citations": [
    {
      "id": "p3",
      "quote": "When execution resumes, the runtime restarts the entire node from the beginning; it does not resume from the exact line where interrupt was called. This means any code that ran before the interrupt will execute again."
    }
  ]
}
```

Asked "How long does LangGraph wait for the resume value before it gives up?", it refuses:

```json
{
  "answer": null,
  "citations": []
}
```

The refusal is correct for these three passages: none of them says. But look back at
`page.md`. Its first paragraph answers the question: LangGraph "waits indefinitely until you
resume execution". The answer was in the documents; it just never reached the prompt. The model
behaved well and the system still failed. Keep that case in mind for the section on failures.

Two things make refusals like this possible:

- **A way out in the instructions.** A model told only to answer will answer. Spelling out what
  to do when the passages fall short, here `null`, makes "I don't know" an acceptable
  continuation. Anthropic's prompting guide lists this first among its ways to reduce made-up
  answers.
- **A check before the model is called.** If the best search result is a poor match, code can
  refuse without asking the model at all. How a match is scored is a topic of the next guide.

The instructions are a request, not a guarantee. A small model will sometimes answer from memory
anyway, or cite a passage that does not say what it claims. That is why the reply is structured:
structure lets code check it.

## Citations you can check

A **citation** here is two things: the id of a passage that was in the prompt, and a quote
copied from it. The quote matters because it can be checked mechanically. A short function
does it:

```python
PASSAGES = {
    "p3": "When execution resumes, the runtime restarts the entire node from the "
          "beginning; it does not resume from the exact line where interrupt was "
          "called. This means any code that ran before the interrupt will execute again.",
}


def bad_citations(reply, passages):
    """Return every citation whose id was not offered or whose quote is not in that passage."""
    flat = {pid: " ".join(text.split()) for pid, text in passages.items()}
    return [c for c in reply["citations"]
            if c["id"] not in flat or " ".join(c["quote"].split()) not in flat[c["id"]]]
```

(`" ".join(text.split())` collapses runs of spaces and line breaks, so a quote is not rejected
over whitespace.) Now suppose the model sent back either of these:

```python
invented = {"answer": "The node carries on from the line after interrupt().",
            "citations": [{"id": "p3", "quote": "execution continues from the line after interrupt"}]}
misread = {"answer": "Code before interrupt() runs only once, so side effects there are safe.",
           "citations": [{"id": "p3", "quote": "the runtime restarts the entire node"}]}
print(bad_citations(invented, PASSAGES))
print(bad_citations(misread, PASSAGES))
```

```text
[{'id': 'p3', 'quote': 'execution continues from the line after interrupt'}]
[]
```

The first reply is caught: its "quote" appears nowhere in `p3`. The model wrote something that
looks like a citation and is not one. Code can reject it and ask again, or refuse.

The second reply passes, and it is wrong. The quote really is in `p3`, but the answer says the
opposite of what `p3` means. A passing check proves the passage was offered and that the quoted
words are in it. It does not prove the answer follows from those words. Catching that takes a
reader: a person, or a second model asked whether each claim is supported.
[How do you know it works? Evals from scratch](08-evals-from-scratch.md) covers that second
model, and how far to trust it.

This gap is not hypothetical. In 2023, Nelson Liu, Tianyi Zhang and Percy Liang audited four
commercial AI search engines (Bing Chat, NeevaAI, perplexity.ai and YouChat) and found that only
51.5% of the sentences they generated were fully supported by their citations, and only 74.5% of
the citations supported the sentence they were attached to. Some APIs now extract the quoted
text for you: Anthropic's citations feature guarantees the cited text exists in your document.
Whether it supports the sentence is still your problem.

## The two ways RAG fails

When the documents contain the answer and the system still gets it wrong, there are two
possible causes, and the first job is to find out which.

- **Retrieval failure: the right passage never reached the prompt.** It was not indexed at
  all; it was indexed but ranked below k; it was split across chunks so neither half matched
  well; or it uses different words than the question (the docs say "restarts the node", the
  user asks "does my function run again?"). The timeout question above is one: the answer was
  in `page.md`, and it never arrived.
- **Generation failure: the passage arrived and the answer still went wrong.** The model
  ignored it and answered from memory, misread it, combined two passages into a claim neither
  makes, left out part of the answer, or cited the wrong passage. The `misread` reply above is
  one.

```mermaid
flowchart TD
    W[Wrong or missing answer] --> Q{"Was the passage that answers it<br/>among the chunks retrieved?"}
    Q -- no --> RF["Retrieval failure<br/>not indexed, ranked below k,<br/>split apart, different wording"]
    Q -- yes --> GF["Generation failure<br/>ignored, misread, mixed with memory,<br/>incomplete, wrong citation"]
```

Why keep them apart? Because the fixes do not overlap. No prompt can fix a retrieval failure:
the model cannot use a passage it never saw. No better search can fix a model that misreads a
passage it already had. Mixing them up is the classic way to lose a week: rewording the prompt
again and again when the right chunk was never retrieved.

The way to tell is to look at what retrieval returned *before* you read the answer. That step
needs no model call, so it is fast and gives the same result every time. If the answering
passage is not in the list, it is a retrieval problem: check whether it was indexed, at what
rank it came back, and how it was split. If it is in the list, it is a generation problem: look
at the prompt, the model, and where the passage sat among the others.

Researchers who studied three real RAG projects (Barnett and colleagues, 2024) listed seven
failure points. Two are about the right text not reaching the model: ranked too low, or dropped
when the prompt was assembled. Four are about what the model did with text it had: missed the
answer in it, ignored the requested format, answered too vaguely or too specifically, or left
part out. The seventh is answering at all when the documents do not contain the answer, where
the right output was a refusal.

## RAG and the alternatives

RAG is not the only way to get a model to answer from your material. In two lines each:

- **Long context**: put the whole document set in the prompt. Simplest when it fits and nothing
  can be missed by a search, but you pay for every token on every call, and long inputs are used
  unevenly. Worth trying first when the documents fit comfortably in a large model's window.
- **Fine-tuning**: train the model further on your documents, which changes its weights. Good
  for teaching a style, a format or a behaviour, poor at adding facts (a 2023 comparison by
  Ovadia and colleagues found RAG beat it on both familiar and new facts), and it cannot cite or
  update without training again.
- **A search tool an agent calls**: give the model a search function and let it decide when to
  search, what for, and whether to search again. Handles questions that need two lookups, at the
  cost of more model calls and less predictable behaviour. It is still RAG; the model just
  writes its own queries.

They combine. An agent's search tool usually runs a RAG pipeline underneath, and a fine-tuned
model can still be given retrieved passages.

## Common misconceptions

- **"RAG trains the model on my documents."** Nothing about the model changes. The documents are
  indexed, not learned. Each answer can use only the passages retrieved for that one question,
  and if you remove a document from the index, the next answer cannot use it.
- **"If the right document is in the index, the answer will be right."** Three things have to go
  right, and each can fail on its own: the document is indexed, the right chunk of it ranks in
  the top k for this question, and the model uses that chunk correctly.
- **"Smaller chunks are always more precise" or "bigger chunks are always safer."** Small chunks
  lose the context that made them findable and split answers apart. Big chunks blur the match
  and fill the prompt with text nobody asked for. The right size is a measured result for your
  documents and questions.
- **"A citation next to an answer proves the answer came from it."** A citation is text the
  model wrote. Unchecked, it can point at a passage that says something else, or quote words that
  are not there. A quote check proves the words exist in the passage; it does not prove the
  answer follows from them.
- **"RAG means a vector database."** The retrieval can be any search: keyword search, a SQL
  query, a call to an internal API. Searching by embeddings, often stored in a vector database,
  is one popular way, and the next guide explains it.

## Check yourself

1. A teammate says: "We set up RAG over our wiki, so the model knows our wiki now." What is
   wrong with that sentence?

   <details><summary>Answer</summary>

   The model knows nothing new; its weights are unchanged. Each answer can use only the passages
   that search retrieved for that one question. A wiki page the search does not return for a
   question might as well not exist for that answer.

   </details>

2. You have a 300-page manual (about 150,000 tokens) and a hosted model with a
   200,000-token window. Do you need RAG?

   <details><summary>Answer</summary>

   Not necessarily. Sending the whole manual is the simplest option and cannot miss a passage.
   Weigh the cost and delay of sending 150,000 tokens on every question, and the weaker use of
   text in the middle of a long input. If questions are frequent, the manual grows, or tests show
   middle-of-the-manual answers going wrong, RAG earns its keep.

   </details>

3. You shrink chunks from 1,200 to 300 characters. Name one kind of question likely to improve
   and one likely to get worse, and the step you must not forget before measuring.

   <details><summary>Answer</summary>

   Single-fact lookups tend to improve: the chunk holding the fact is focused, so it ranks
   higher and wastes less of the prompt. Questions whose answer spans several paragraphs, or
   whose chunk only makes sense with its section's context, tend to get worse. Re-index before
   measuring: a chunking change does nothing until the documents are split again.

   </details>

4. The system replies "the documents do not cover this", but you know the answer is on a page
   that was indexed. Which kind of failure is it, and what do you look at first?

   <details><summary>Answer</summary>

   A retrieval failure that looks like an honest refusal. Run the search alone for the same
   question and look at the list: is the answering chunk there at all, at what rank, and was it
   split so that the key sentence lost its context?

   </details>

5. Every quote in an answer passes the check that it appears word for word in the cited
   passage. What does that prove, and what does it not?

   <details><summary>Answer</summary>

   It proves the cited passages were among those sent and that the quoted words are really in
   them, so the citations are not invented. It does not prove the answer's claims follow from
   those words: a model can quote a real sentence and draw the wrong conclusion. That needs a
   human or a second model judging support.

   </details>

6. Why does each passage in the prompt get an id such as `[p1]`?

   <details><summary>Answer</summary>

   So the model can say which passage supports a claim, and so code can check the reply: a
   cited id must be one of the ids that were sent, and the quote must be found in that passage's
   text. Without ids there is nothing to check a citation against.

   </details>

7. An answer is wrong. The search returned five chunks, and the one that answers the question
   came back second. Where do you look, and where is it pointless to look?

   <details><summary>Answer</summary>

   It is a generation failure: the passage was in the prompt. Look at the prompt's rules, what
   the other passages said (a conflicting or distracting passage), and what the model did with
   the text. Tuning search is pointless for this case; it already did its job.

   </details>

8. Your documents change every week. Why is that an argument for RAG over fine-tuning?

   <details><summary>Answer</summary>

   With RAG, a change means re-indexing the changed pages, and the next answer uses the new text,
   with a citation you can follow. A fine-tuned model would need training again to change what it
   says, would still not cite anything, and is poor at absorbing new facts this way in the first
   place.

   </details>

## Go deeper

- [Lewis et al., "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks" (2020)](https://arxiv.org/abs/2005.11401):
  the paper that named RAG. The introduction gives the parametric and non-parametric memory
  framing; the rest is for readers comfortable with machine-learning papers.
- [Anthropic, "Introducing Contextual Retrieval" (2024)](https://www.anthropic.com/news/contextual-retrieval):
  why chunks lose their context, a concrete fix with measured results, and when to skip RAG and
  send everything. For practitioners; very readable.
- [Pinecone, "Chunking Strategies for LLM Applications"](https://www.pinecone.io/learn/chunking-strategies/):
  a practical survey of chunking methods from fixed-size to structure-aware, with code. Assumes
  you have read the embeddings guide.
- [Smith and Troynikov, "Evaluating Chunking Strategies for Retrieval" (Chroma, 2024)](https://www.trychroma.com/research/evaluating-chunking):
  chunk size and overlap measured rather than argued about. For when you want numbers.
- [Barnett et al., "Seven Failure Points When Engineering a Retrieval Augmented Generation System" (2024)](https://arxiv.org/abs/2401.05856):
  a short paper on what went wrong in three real RAG projects. A good checklist for debugging.
- [Liu, Zhang and Liang, "Evaluating Verifiability in Generative Search Engines" (2023)](https://arxiv.org/abs/2304.09848):
  the citation audit quoted above. For anyone tempted to treat a citation as proof.
- [Anthropic, "Reduce hallucinations"](https://platform.claude.com/docs/en/test-and-evaluate/strengthen-guardrails/reduce-hallucinations):
  one page of prompt patterns for grounding: permission to say "I don't know", quotes before
  answers, withdrawing claims without a supporting quote. Applies to any model.
- [Jason Liu, "How to Systematically Improve RAG Applications" (2025)](https://jxnl.co/writing/2025/01/24/systematically-improving-rag-applications/):
  a practitioner's playbook that starts by measuring retrieval on its own. Best once you have a
  working pipeline and want to make it better.
- [Ovadia et al., "Fine-Tuning or Retrieval? Comparing Knowledge Injection in LLMs" (2023)](https://arxiv.org/abs/2312.05934):
  the evidence behind "fine-tuning is poor at adding facts". Read the abstract and the
  conclusions.

## Try it here

Read [Your first hour](../first-hour.md) next. Its first question, `./slop ask`, runs the whole
answering phase: search, prompt, one model call, citation check.

Once the index is built, try the debugging habit from this guide on the question it started
with. `./slop search` runs the retrieval half alone, without calling the model, and
`./slop ask --context` lists the chunks the model was given next to its answer:

```sh
./slop search --full "Does a LangGraph node carry on from the line where interrupt() was called when it resumes?"
./slop ask --context "Does a LangGraph node carry on from the line where interrupt() was called when it resumes?"
```

Find the chunk that contains "restarts the entire node from the beginning". At what rank did it
come back? Would it survive `./slop search -k 3`? Did the answer cite it?

Then [lab 01](../labs/01-tune-chunking-and-recall.md) changes the chunk size and measures what
happens to retrieval. Before you run it, write down your prediction using the table in
[Predicting what a change does](#predicting-what-a-change-does).
