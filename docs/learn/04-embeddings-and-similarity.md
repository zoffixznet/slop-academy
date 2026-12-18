# Embeddings: turning meaning into numbers you can search

About 25 minutes. This guide builds on [RAG from first principles](03-what-rag-is.md), which
showed that a RAG system finds the passages that answer a question and pastes them into the
prompt. This guide is about how the "finds" part works.

## Why this matters

Here are two sentences:

> How do I reset my password?
>
> I forgot my login and need a new one.

They ask for the same thing, and they share no word that matters. A keyword search, which
looks for the question's words in the documents, sees almost nothing in common between them. A
person sees the same request.

Embeddings are how software gets closer to the person's view. They turn each text into a list
of numbers, so that texts with similar meaning get similar numbers. "Similar meaning" then
becomes something you can compute and sort by.

This is the engine under most RAG systems, and under semantic search, duplicate detection and
recommendations. It is also where many RAG bugs live: when an assistant answers from the wrong
document, often the search never returned the right one. To debug that, you need to know what
a similarity score means, what this kind of search is good at, and what it cannot see. By the
end of this guide you will be able to read a score such as 0.74 next to a search result and know
what it does and does not tell you.

## Meaning as a position

Start with a toy. Describe every sentence with two numbers you choose yourself: how much it is
about animals, and how much it is about money, each from 0 to 1.

| Sentence | animals | money |
|---|---|---|
| The cat sat on the mat. | 0.9 | 0.1 |
| A kitten was lying on the rug. | 0.8 | 0.2 |
| Share prices dropped a lot this afternoon. | 0.1 | 0.9 |

Each pair of numbers is a point on a flat map:

```text
 money
  1.0 |
      |  * share prices (0.1, 0.9)
      |
  0.5 |
      |
      |                     * kitten (0.8, 0.2)
      |                        * cat (0.9, 0.1)
  0.0 +------------------------------------ animals
     0.0           0.5           1.0
```

The two animal sentences sit close together, far from the money one. "Similar meaning" has
become "nearby points", and a computer can measure nearness.

Now try to place "How do I reset my password?". It is about neither animals nor money. You
would need a third axis for accounts, a fourth for weather, a fifth for cooking, and so on. Two
hand-picked axes cannot hold everything text can be about.

An **embedding** is this idea at scale. An **embedding model** reads a text and returns a
fixed-length list of numbers, called a **vector**. Each number is one coordinate, and the count
of numbers is the vector's **dimension**. The model this course uses, nomic-embed-text, returns
768 numbers for every input, whether the input is three words or three paragraphs. Nobody chose
what the 768 axes mean. The model learned them in training, and no single axis has a clean
label like "animals".

The map analogy holds in the way that matters: closeness means relatedness. It breaks in two
ways. You cannot picture 768 dimensions, and you cannot read meaning off any one coordinate.
You can only compare whole vectors with each other.

## What an embedding model is, and what it is not

An embedding model is a neural network, like a chat model, but it has a different job.

A chat model reads text and writes more text. An embedding model reads text and returns one
vector. It writes no words at all. It is usually much smaller too: nomic-embed-text has about
137 million parameters (the learned numbers inside a model), where chat models have billions,
and the whole model is under 300 MB.

How does it learn to put related texts near each other? It is trained on a very large number
of text pairs that belong together, such as a question and the passage that answers it, or a
title and the article under it. Training nudges the model so that each pair's vectors move
closer, while vectors of texts that do not belong together move apart. This is called
**contrastive training**. What "belong together" means comes entirely from those training
pairs, which is why two embedding models can disagree about which texts are similar.

Here is a real one. The snippet asks the embedding model, running locally in Ollama, for the
vectors of six sentences. (`slop-nomic-embed-text` is the name the course's setup gives
nomic-embed-text; the last section says how to run the snippets.)

```python
import numpy as np
import ollama

sentences = [
    "The cat sat on the mat.",
    "A kitten was lying on the rug.",
    "How do I reset my password?",
    "I forgot my login and need a new one.",
    "The stock market fell sharply today.",
    "Share prices dropped a lot this afternoon.",
]
resp = ollama.embed(model="slop-nomic-embed-text",
                    input=["search_document: " + s for s in sentences])
vecs = np.array(resp.embeddings)
print(vecs.shape)            # (6, 768): six texts, 768 numbers each
print(vecs[0][:5].round(3))  # [ 0.043  0.059 -0.134 -0.02   0.075]
```

The `search_document: ` label in front of each sentence is something this particular model
expects; the section on practical facts below explains it.

The five numbers mean nothing on their own. Their value is in comparison, and the next section
shows how to measure how close two vectors are.

One fact is worth fixing in memory now, because a common misunderstanding grows from it. In
RAG, the vectors are used only to choose which chunks to retrieve. The chosen chunks go into
the chat model's prompt as plain text. The chat model never sees a vector, and could not read
one if it did: whatever numbers it uses inside come from a different network, trained for a
different job.

```mermaid
flowchart LR
    subgraph index["Indexing: once per chunk"]
        C["Document chunks"] --> E1["Embedding model"]
        E1 --> S[("Vector store:<br/>vector + text + metadata")]
    end
    subgraph query["Searching: once per question"]
        Q["Question"] --> E2["Same embedding model"]
        E2 --> N["Find the nearest<br/>stored vectors"]
    end
    S --> N
    N --> T["The text of those chunks"]
    T --> P["Chat model's prompt"]
```

## Measuring closeness: cosine similarity

Take three numbers instead of 768, so you can do the arithmetic by hand:

```text
a = [1, 2, 2]
b = [2, 1, 2]
```

1. Multiply the numbers in matching positions and add the results. This is the **dot
   product**: 1×2 + 2×1 + 2×2 = 8.
2. Find each vector's length: the square root of the sum of its squares. For `a` that is
   √(1 + 4 + 4) = 3. For `b` it is also 3.
3. Divide the dot product by both lengths: 8 / (3 × 3) = 0.889.

That number is the **cosine similarity** of `a` and `b`. Picture each vector as an arrow from
zero to its point. Cosine similarity is the cosine of the angle between the two arrows, so it
cares only about which way they point, not how long they are. Four cases show the whole range:

```python
import math

def cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    return dot / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))

a = [1, 2, 2]
print(round(cosine(a, [2, 1, 2]), 3))     # 0.889  pointing almost the same way
print(round(cosine(a, [2, 4, 4]), 3))     # 1.0    same direction, twice as long
print(round(cosine(a, [2, -1, 0]), 3))    # 0.0    at a right angle
print(round(cosine(a, [-1, -2, -2]), 3))  # -1.0   pointing the opposite way
```

The general rule: cosine similarity runs from 1 (same direction) through 0 (at right angles,
nothing in common) to -1 (opposite). On the toy map, cat and kitten score 0.991, and cat and
share prices score 0.22.

Two shortcuts you will meet in real code:

- Many embedding services return vectors already scaled to length 1, which is called
  **normalized**. Ollama does. Step 3 then divides by 1 × 1, so cosine similarity is just the
  dot product. That is why search code often computes `doc_vectors @ query_vector` and
  nothing else.
- Some tools report a **distance** instead of a similarity, where smaller means closer. Cosine
  distance is 1 minus cosine similarity. For normalized vectors, ordinary straight-line
  distance puts results in exactly the same order as cosine similarity, so the choice between
  them rarely changes what a search returns.

## What a score like 0.74 means

Back to the six real sentences. Compare every one with every other, using the vectors from
the earlier snippet:

```python
print((vecs @ vecs.T).round(2))  # the vectors are normalized, so this is cosine similarity
```

The output, with labels added by hand:

```text
           cat  kitten  password  forgot  stocks  shares
cat       1.00    0.80      0.54    0.52    0.53    0.51
kitten    0.80    1.00      0.47    0.53    0.56    0.54
password  0.54    0.47      1.00    0.72    0.48    0.49
forgot    0.52    0.53      0.72    1.00    0.57    0.57
stocks    0.53    0.56      0.48    0.57    1.00    0.84
shares    0.51    0.54      0.49    0.57    0.84    1.00
```

The three paraphrase pairs stand out: 0.80, 0.72 and 0.84. The password pair shares no word
that matters and still scores 0.72. That is the thing keyword search cannot do.

Now look at the unrelated pairs. Cats and share prices have nothing to do with each other, yet
they score between 0.47 and 0.57, nowhere near 0. With this model, about 0.5 means "unrelated".

Run the same six sentences through a different embedding model, Qwen3-Embedding-0.6B, and every
number moves:

| Pair | nomic-embed-text | Qwen3-Embedding-0.6B |
|---|---|---|
| cat / kitten | 0.80 | 0.71 |
| password / forgot login | 0.72 | 0.62 |
| stocks / shares | 0.84 | 0.83 |
| the twelve unrelated pairs | 0.47 to 0.57 | 0.20 to 0.42 |

(Qwen3-Embedding got the bare sentences, because it expects no label on documents.)

Both models put the right pairs on top. They disagree on almost every absolute number. A cutoff
of 0.5 cleanly separates related from unrelated for the second model, and lets most of the
unrelated pairs through for the first. Even one model shifts its scores when the label in front
of the text changes: with `clustering: ` instead of `search_document: `, nomic-embed-text
scores the password pair 0.84 and the unrelated pairs 0.55 to 0.60.

So the rules are:

- A cosine similarity is not a probability or a percentage. 0.5 does not mean "half relevant".
- What carries information is the order: which chunk scored higher than which, for one query,
  under one model.
- Scores from different models, or from one model with different labels, are not comparable.
- Any threshold, such as "refuse to answer when the best match scores below 0.5", has to be set
  by looking at scores on your own data with your own model, and set again when either changes.

The authors of the E5 embedding models say the same about theirs. Their scores bunch between
0.7 and 1.0, and the [model card's FAQ](https://huggingface.co/intfloat/e5-base-v2) explains
that "what matters is the relative order of the scores instead of the absolute values".

## Semantic search: embed once, compare many

Searching by embeddings is called **semantic search** (search by meaning) or **dense
retrieval**. The vectors are called dense because every one of their numbers is in use. Keyword
search can be described with vectors too, with one slot per word of the vocabulary and zeros
for every word a text does not contain. Those are almost all zeros, which is why keyword search
is also called **sparse** retrieval. Semantic search has two phases:

1. **Indexing**, done once. Split the documents into chunks, embed every chunk, and store the
   vectors.
2. **Searching**, done for each question. Embed the question with the same model, compare its
   vector with every stored vector, and return the chunks with the highest scores. These are
   the question's **nearest neighbours**.

The split is what makes it fast. The expensive step, running the model over every chunk,
happens once. A question costs one model call plus some arithmetic. The
[Sentence-BERT paper](https://arxiv.org/abs/1908.10084), which made this approach practical
for sentences in 2019, gives a vivid comparison: finding the most similar pair among 10,000
sentences took about 65 hours with a model that reads every pair of texts together, and about
5 seconds when each sentence is embedded once and only the vectors are compared.

Here is the whole thing in one page of Python. The "documents" are the first lines of the
docstrings of a few hundred functions in Python's standard library, so it runs anywhere:

```python
import importlib
import inspect

import numpy as np
import ollama

MODEL = "slop-nomic-embed-text"


def embed(texts, prefix):
    resp = ollama.embed(model=MODEL, input=[prefix + t for t in texts])
    return np.array(resp.embeddings, dtype=np.float32)


# The documents: the first line of every documented function in some standard modules.
chunks = []
for name in ["os.path", "shutil", "json", "re", "itertools", "functools", "textwrap",
             "random", "statistics", "math", "heapq", "bisect", "difflib", "shlex",
             "base64", "zlib", "hashlib", "glob", "fnmatch", "time", "calendar"]:
    for fname, obj in vars(importlib.import_module(name)).items():
        doc = inspect.getdoc(obj)
        if callable(obj) and not inspect.isclass(obj) and not fname.startswith("_") and doc:
            chunks.append(f"{name}.{fname}: {doc.splitlines()[0]}")

doc_vecs = embed(chunks, "search_document: ")  # indexing: once per chunk
print(len(chunks), "chunks,", doc_vecs.shape[1], "numbers each")


def search(question, k=3):
    q = embed([question], "search_query: ")[0]  # one call per question
    scores = doc_vecs @ q  # cosine similarity: every vector has length 1
    for i in np.argsort(-scores)[:k]:  # brute force: score everything, sort
        print(f"  {scores[i]:.3f}  {chunks[i][:75]}")


for question in ["combine several already sorted lists into one sorted stream",
                 "show which lines changed between two versions of a file",
                 "nsmallest"]:
    print(question)
    search(question)
```

```text
312 chunks, 768 numbers each
combine several already sorted lists into one sorted stream
  0.693  heapq.merge: Merge multiple sorted inputs into a single sorted output.
  0.614  random.shuffle: Shuffle list x in place, and return None.
  0.613  bisect.insort: Insert item x in list a, and keep it sorted assuming a is so
show which lines changed between two versions of a file
  0.656  difflib.context_diff: Compare two sequences of lines; generate the delta as
  0.655  difflib.restore: Generate one of the two sequences that generated a delta.
  0.647  difflib.IS_LINE_JUNK: Return True for ignorable line: iff `line` is blank o
nsmallest
  0.725  heapq.nsmallest: Find the n smallest elements in a dataset.
  0.541  heapq.nlargest: Find the n largest elements in a dataset.
  0.527  fnmatch.translate: Translate a shell PATTERN to a regular expression.
```

Your counts and scores will differ a little with your Python version, because docstrings change
between releases.

The search itself is three lines: one matrix product scores every chunk, and a sort picks the
best. Comparing the question with everything like this is called **exact** or **brute-force**
search. The first question found `heapq.merge` while sharing only one word that matters with it
("sorted"): "combine" matched "merge", "several" matched "multiple", "stream" matched "output".

Look at the scores as well as the order. The second question's three hits score 0.656, 0.655
and 0.647, and the third of them is not about comparing files at all. The numbers alone would
not tell you which hits to trust. The previous section's rule holds here too: the order is the
result, and the scores are only how it was reached.

## What semantic search is good at, and what it misses

That last example is the strength: paraphrase, synonyms, and questions phrased the way a user
thinks rather than the way the author wrote.

The weaknesses come from the same place. A vector holds the gist of a text, squeezed into a
fixed number of coordinates, so anything that does not change the gist barely moves the vector.
Three experiments with the same model show where that bites.

**A rare name inside a long chunk.** In the search above, `nsmallest` found `heapq.nsmallest`
first, by a wide margin. That works because each chunk is one line and the name is a large part
of it. Rebuild the corpus from the full docstrings, packed into chunks of about 1,000
characters with several functions in each, and the same query puts the chunk containing
`nsmallest()` at rank 13 of 127, behind chunks about temporary files and floating-point
comparison. One vector has to summarize the whole chunk, and one identifier among several
functions' worth of text hardly shifts it.

**Identifiers.** Make 300 support tickets that differ mainly by their number, search for one of
them, then search for every one of them in turn. Append this to the script above:

```python
import random

random.seed(7)
issues = ["the parcel arrived damaged", "the invoice total is wrong", "the login link expired",
          "the refund has not arrived", "the app crashes on start",
          "the password reset email never came"]
chunks = [f"Ticket {random.randint(10000, 99999)}: customer says {random.choice(issues)}."
          for _ in range(300)]
doc_vecs = embed(chunks, "search_document: ")
search("Ticket 55089", k=5)

ids = [c.split(":")[0] for c in chunks]  # "Ticket 55089" and the 299 others
scores = embed(ids, "search_query: ") @ doc_vecs.T  # every number against every ticket
first = sum(int(row.argmax() == i) for i, row in enumerate(scores))
print(first, "of", len(ids), "ticket numbers find their own ticket first")
```

```text
  0.660  Ticket 55898: customer says the app crashes on start.
  0.652  Ticket 55812: customer says the login link expired.
  0.646  Ticket 54299: customer says the app crashes on start.
  0.644  Ticket 55089: customer says the password reset email never came.
  0.631  Ticket 75889: customer says the login link expired.
262 of 300 ticket numbers find their own ticket first
```

Ticket 55089 comes fourth, behind tickets whose numbers merely look alike. It is not typical:
most numbers do find their own ticket. But about one lookup in eight returns the wrong ticket
first, and nothing in the scores marks which ones. A number has no meaning for the model to
capture, only a shape, so near-identical digits make near-identical vectors. For an exact
lookup, right seven times in eight is a bug. A keyword search finds the exact string every
time.

**Negation.** One small word can reverse a sentence and barely move its vector. Append:

```python
a, b, c = embed(["The bridge is open to traffic.", "The bridge is not open to traffic.",
                 "Cars can drive across the bridge."], "search_document: ")
print(f"{a @ b:.3f} {a @ c:.3f}")  # 0.986 0.823
```

"The bridge is open to traffic." and "The bridge is not open to traffic." score 0.986. A true
paraphrase, "Cars can drive across the bridge.", scores 0.823. To this model, the opposite
statement is the closer one. This is not a quirk of one small model: the
[NevIR benchmark](https://arxiv.org/abs/2305.07614) found that most retrieval models, including
the best of the time, "do not consider negation", and ranked no better than chance on its test.

The general lesson: semantic search does not replace keyword search, because the two fail on
different queries. When the [BEIR benchmark](https://arxiv.org/abs/2104.08663) tested retrieval
models on many kinds of data in 2021, it called the classic keyword method, BM25, "a robust
baseline": the dense models of the time often did worse on data unlike what they were trained
on. Embedding models have improved a lot since, but the blind spots above remain. That is why
production systems usually run both kinds of search and merge the two rankings, which is called
**hybrid search**. The guide on keyword and hybrid search covers how the merge works.

## Vector databases: an index, not magic

You can keep vectors in a numpy array, as above, and for a few hundred thousand chunks that is
a perfectly good design. A **vector database** (also called a vector store) is what you reach
for when you also need what databases give you: storage on disk, updates and deletes, filters,
and fast search over millions of vectors.

Each record holds three things:

- the vector;
- the text it came from, because the text is what goes into the prompt;
- **metadata**: fields such as source file, date or who may read it, used to filter
  ("only chunks from the HR handbook").

The main query is: give me the k records whose vectors are nearest to this one, optionally
with a filter.

If you know relational databases, the clearest way to see this is
[pgvector](https://github.com/pgvector/pgvector), an extension that adds a vector column type
to Postgres:

```sql
CREATE TABLE chunks (id bigserial PRIMARY KEY, body text, source text, embedding vector(768));

-- The five handbook chunks nearest to the question's vector ($1). <=> is cosine distance.
SELECT body FROM chunks WHERE source = 'handbook' ORDER BY embedding <=> $1 LIMIT 5;
```

It is `ORDER BY distance LIMIT k`. There is no AI inside the database. The embedding model runs
in your application, which hands the database finished vectors. Dedicated products such as
Qdrant, Pinecone, Weaviate and Milvus do the same job with more features around it; the core is
the same.

### Exact or approximate search

Without an index, pgvector does what the numpy code did: it compares the query with every row.
Its documentation says that by default it "performs exact nearest neighbor search, which
provides perfect recall". **Recall** here means the share of the true nearest neighbours that
a search actually returns. Exact search always returns them all.

Exact search costs time in proportion to the number of vectors. As a rough guide, scoring
100,000 vectors of 768 numbers takes about 5 to 10 milliseconds on an ordinary CPU, and the
vectors fill about 300 MB of memory. At tens of millions of vectors, or many queries a second,
comparing with everything stops being affordable.

An **approximate nearest neighbour** (ANN) index solves this by looking at only a small
fraction of the vectors. The most common kind today, HNSW (hierarchical navigable small world),
links every vector to a handful of its neighbours, forming a graph. A search starts somewhere
in the graph and keeps hopping to whichever neighbour is closer to the query, until no hop gets
closer. In pgvector it is one line:

```sql
CREATE INDEX ON chunks USING hnsw (embedding vector_cosine_ops);
```

Think of finding the café nearest to your hotel in a strange city by asking at each café which
café near it is closer to the hotel. You visit far fewer cafés than checking every one on the
map, and you usually end up at the right one. Now and then, though, the best café was around a
corner your hops never reached.

That is the trade: a little recall for a lot of speed, and the index settings let you choose
where to sit on that curve. For now, keep this much: exact search is simple, perfect, and gets
slow; approximate search is fast and occasionally misses.

## Practical facts that bite

**The dimension is fixed by the model.** nomic-embed-text gives 768 numbers, Qwen3-Embedding-0.6B
gives 1,024, and the popular small all-MiniLM-L6-v2 gives 384. A vector store collection is
created for one dimension, and inserting a vector of another size fails. Storage grows with the
dimension: 768 numbers stored as 4-byte floats are about 3 KB per chunk, so a million chunks
need about 3 GB before any index. Some newer models, nomic-embed-text v1.5 among them, let you
ask for a shorter vector, such as 256 numbers instead of 768, at some cost in quality.

**Changing the embedding model means re-embedding everything.** Each model has its own
coordinate system. A question embedded by model B, compared with chunks embedded by model A,
gets scores that mean nothing, and when the dimensions happen to match, nothing warns you. The
same goes for a change of prefix or of chunking: the stored vectors must be rebuilt. Treat
re-indexing as a normal operation, and record which model built an index next to the index.

**Many models want a prefix on queries and documents.** A short question and the long passage
that answers it do not look alike, so many retrieval models are trained to treat the two
differently, and they expect a label in front of the text. The nomic-embed-text
[model card](https://huggingface.co/nomic-ai/nomic-embed-text-v1.5) says the input "must include
a task instruction prefix": `search_query: ` for questions and `search_document: ` for the
passages you store. The E5 models use `query: ` and `passage: `. Others want a full instruction
sentence, or nothing. Leave the prefix off and nothing breaks; results just get quietly worse,
and, as the six-sentence example showed, the scores shift. Read the model card before you index.

**Inputs have a maximum length.** An embedding model has a context limit like any other model,
and text past it is dropped. By default Ollama cuts over-long input to fit without raising an
error (the `truncate` option in its [embed API](https://docs.ollama.com/api/embed) controls
this), so the end of an over-long chunk simply does not count. Keep chunks well inside the
limit. Long chunks also blur, as the `nsmallest` experiment showed: one vector per chunk means
one gist per chunk.

## Common misconceptions

**"Embeddings are the chat model's understanding of my text, and the chat model reads them."**
They come from a separate, usually much smaller model trained only to place related texts near
each other. In RAG they decide which chunks are retrieved; the chat model then receives those chunks
as text. Chat models do turn text into vectors internally (you may read about their "embedding
layer"), but those vectors stay inside the chat model and are not what a RAG system stores; a
chat API has no way to accept them.

**"A cosine similarity of 0.5 means 50% relevant."** It is not a probability. With the model in
this guide, unrelated sentences scored about 0.5 and paraphrases about 0.8; with another model,
unrelated sentences scored 0.2 to 0.4. Only the order of the scores, within one model and one
query, is reliable, and any threshold has to be calibrated for the model.

**"Semantic search replaces keyword search."** It wins on paraphrase. It is unreliable on
identifiers and on rare names inside long chunks, and it barely registers negation. Keyword
search is exact on names and identifiers and blind to paraphrase, so most production systems
use both.

**"A vector database is a special kind of AI."** It is a database with an index for
nearest-neighbour queries. The intelligence is in the embedding model that produced the vectors;
the database does arithmetic on them. Postgres with an extension does the job.

**"Vectors are an anonymized form of the text, safe to share."** They are not. Researchers
[recovered 92% of 32-token inputs exactly](https://arxiv.org/abs/2310.06816) from their
embeddings alone. Treat stored vectors as being as sensitive as the text they came from.

**"The model at the top of a public leaderboard will be best on my documents."** Leaderboards
average over public datasets that may look nothing like yours. The only reliable comparison is
retrieval quality on your own questions, with the cost of each model next to it.

## Check yourself

1. Compute the cosine similarity of `[3, 4]` and `[6, 8]`, then of `[3, 4]` and `[4, -3]`.

   <details><summary>Answer</summary>

   1.0 and 0.0. `[6, 8]` points the same way as `[3, 4]`, only twice as long, and cosine
   ignores length. For the second pair the dot product is 3×4 + 4×(-3) = 0, so the arrows are
   at right angles.

   </details>

2. Your top search hit scores 0.62. Is it relevant?

   <details><summary>Answer</summary>

   The number alone cannot tell you. A score means something only next to other scores from
   the same model: what do chunks you know are relevant, and chunks you know are not, score for
   questions like this one? Read the chunk, and look at the gap between it and the next hits.

   </details>

3. You switch to a new embedding model that also returns 768 numbers. New questions are
   embedded with the new model; the stored chunks are left as they were. What happens?

   <details><summary>Answer</summary>

   Nothing errors, because the sizes match, and the results become close to random. The two
   models' coordinates mean different things, so comparing a vector from one with a vector from
   the other is meaningless. Every chunk has to be embedded again with the new model.

   </details>

4. Users search for order numbers like `ORD-88213`, and semantic search keeps returning orders
   whose numbers look similar. Why, and what would you add?

   <details><summary>Answer</summary>

   An identifier has no meaning for the model to encode, only its look, so orders with similar
   digits land near each other and sometimes outrank the right one. Add exact matching: keyword
   search next to the semantic search (hybrid search), or a filter on an order-number metadata
   field.

   </details>

5. In a RAG system, at what point does the chat model see the vectors?

   <details><summary>Answer</summary>

   Never. The vectors are compared to pick the nearest chunks, and the text of those chunks is
   pasted into the prompt. The chat model only ever receives text.

   </details>

6. A chunk of 1,200 characters describes four functions. A search for one function's name does
   not return the chunk in the top 5, even though the name is in it. Why?

   <details><summary>Answer</summary>

   The whole chunk gets one vector, a summary of everything in it. One name among four
   functions' worth of text barely affects that summary. Smaller, single-topic chunks, or a
   keyword search next to the semantic one, would find it.

   </details>

7. You have 40,000 chunks. Do you need an approximate nearest-neighbour index?

   <details><summary>Answer</summary>

   Not for speed. Comparing a query with 40,000 vectors takes a few milliseconds of arithmetic
   and has perfect recall. You may still want a database for storage, updates and metadata
   filters, but an approximate index starts to pay off at millions of vectors or very high
   query rates.

   </details>

8. You forgot the query prefix the model card asks for. How would you notice?

   <details><summary>Answer</summary>

   Not from an error: everything still runs and returns results. You would notice only by
   measuring retrieval quality on questions whose right answers you know, or by seeing the
   scores shift. That is one reason to keep a small set of test questions for retrieval.

   </details>

## Go deeper

- [Embeddings: What they are and why they matter](https://simonwillison.net/2023/Oct/23/embeddings/),
  Simon Willison. A talk write-up by a working engineer, with related-content and search demos
  and code you can run. The best next read for a programmer.
- [What are embeddings?](https://vickiboykis.com/what_are_embeddings/), Vicki Boykis. A free
  short book from word counts to modern embeddings and the engineering around them, for readers
  who want the history and some of the maths at a gentle pace.
- [The Illustrated Word2vec](https://jalammar.github.io/illustrated-word2vec/), Jay Alammar.
  Pictures of how words become vectors and why directions can carry meaning. It covers word
  embeddings, the older relative of today's text embeddings; good for visual intuition.
- [Semantic Search](https://sbert.net/examples/sentence_transformer/applications/semantic-search/README.html),
  Sentence Transformers documentation. Symmetric versus asymmetric search and exact versus
  approximate search, with working code, for when you want a Python library instead of Ollama.
- [Sentence-BERT](https://arxiv.org/abs/1908.10084), Reimers and Gurevych, 2019. The paper that
  made "embed once, compare many" practical for sentences. The introduction reads fine without
  a machine-learning background.
- [nomic-embed-text-v1.5 model card](https://huggingface.co/nomic-ai/nomic-embed-text-v1.5).
  The model used in this guide: prefixes, dimensions, input length. A good example of what to
  check on any model card before you index.
- [E5 model card](https://huggingface.co/intfloat/e5-base-v2), the FAQ at the end. Model authors
  explaining in a few lines why absolute scores do not matter and prefixes do.
- [BEIR](https://arxiv.org/abs/2104.08663), Thakur and others, 2021. The benchmark that showed
  how hard keyword search is to beat on unfamiliar data. Read the abstract and the main results
  table when you need evidence for hybrid search.
- [NevIR](https://arxiv.org/abs/2305.07614), Weller, Lawrie and Van Durme, 2023. Retrieval
  models against negation: a short paper with a striking result.
- [ANN-Benchmarks](https://ann-benchmarks.com/). Plots of recall against speed for many
  approximate search libraries; one look shows the trade-off described above.

## Try it here

- Once the index is built (`./slop ingest`, as in the first hour), run `./slop search` with a
  question in your own words, then with an exact name that appears in the docs, such as a
  function or setting name. Each hit shows `dense=`, its cosine similarity from the embedding
  search, and its rank in the embedding list (`dense#`) and the keyword list (`sparse#`). A hit
  marked `dense#-` was found by keyword search alone; `sparse#-` by embeddings alone. The
  [`slop search` reference](../cli.md#slop-search) has the details.
- [RAG and vector databases](../field-guide/rag-and-vector-databases.md) in the field guide shows
  how the course's retriever is assembled from these pieces.
- [Lab 39](../labs/39-embedding-model-comparison.md) compares embedding models on the course's
  own questions, [lab 54](../labs/54-vector-index-tuning.md) measures the exact-versus-approximate
  trade, and [lab 03](../labs/03-pgvector-store.md) moves the vectors into Postgres with pgvector.
- The Python snippets in this guide run from the checkout with `uv run python`, once
  `make models` has pulled the embedding model.
