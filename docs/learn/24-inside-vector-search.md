# Inside the index: approximate search, compression and beyond one vector per chunk

About 30 minutes. This guide opens up what earlier guides treated as a black box. The
[embeddings guide](04-embeddings-and-similarity.md) introduced exact and approximate search;
here is how approximate search works and what it costs. The
[hybrid search guide](05-keyword-and-hybrid-search.md) introduced dense and sparse vectors, and
[better retrieval](18-better-retrieval.md) the bi-encoder and the cross-encoder; this guide adds
the designs that sit between them.

## Why this matters

Ask a vector database for the ten chunks nearest to a question, then ask again with its "exact"
switch on. The two lists can differ, and that is not a bug. The index is built to skip
most of the vectors, and now and then it skips one that belonged in the answer. In an
experiment below, a simple graph index found 1,824 of the 2,000 true nearest neighbours of 200
questions while measuring about 5% of the vectors.

Three more facts about what sits below your retrieval code:

- **Vectors take memory.** A million chunks of 768 numbers fill about 3 GB. At one bit per
  number they fill 96 MB, and lose something you can measure and mostly win back.
- **One vector per chunk has a blind spot.** In the embeddings guide, the query `nsmallest`
  found its chunk only at rank 13, because one vector has to sum up a whole chunk. A model that
  keeps one vector per token puts that chunk first.
- **Some chunks do not say what they are about.** "They are kept for one year" does not say
  what "they" are, and no embedding model can recover what the text does not contain.

By the end you will know what each index setting trades, whether your collection needs an index
at all, how to measure one, how to compress vectors, how to compare embedding models, and what
per-token, learned sparse and chunk-context techniques fix and cost.

The snippets run from the checkout with `uv run python`; the ones that embed need Ollama with
the course's models (`make models`). Two download a model the first time: about 130 MB for the
per-token one and about 510 MB for the sparse one.

## Exact search, and when it stops being enough

Exact search compares the question's vector with every stored vector: with N vectors of d
numbers, N times d multiplications and additions per query.

- 10,000 chunks of 768 numbers: 7.7 million operations. Plain numpy does it, sort included, in
  about a millisecond.
- 10 million chunks: 7.7 billion operations, and all 30 GB of vectors read for every query. That
  is on the order of a second per query.

The cost grows in a straight line with the collection. An **approximate nearest-neighbour index**
(ANN index) breaks that line by measuring only a small part of the collection for each query.
The price is that it can miss some of the true nearest neighbours.

### Two different recalls

"Recall" means two different things here, and mixing them up leads to bad decisions.

A made-up but typical case: for one question, the index returns exact search's top 10, except
that exact rank 9 is missing and exact rank 12 took its place. It found 9 of the 10 true
neighbours: its **index recall** at 10 is 0.9. If the chunk that answers the question is exact
rank 2, the index still returned it, and the answer does not change. Turn it around: if the
embedding model put the answering chunk at rank 40, exact search has perfect index recall and
still misses the answer.

| Number | Compares | Needs labelled questions? | Tells you |
|---|---|---|---|
| Index recall at k | the index's top k with exact search's top k | no | what the index loses |
| Retrieval recall at k (or hit rate) | the top k with the chunks that answer the question | yes | what search as a whole loses |
| Answer quality | the final answer with what it should say | yes | what the user sees |

Index recall is cheap because it needs no labels: run the same questions through the index and
through exact search, and compare. pgvector's documentation says to "Monitor recall by comparing
results from approximate search with exact search" (`SET LOCAL enable_indexscan = off` gives
exact search); Qdrant has `exact=True` on its search parameters. Retrieval recall needs the
labelled questions from the [evals guide](08-evals-from-scratch.md). Report both whenever you
change the index.

## A graph you can walk

The most common index today, HNSW, is a graph: every vector is linked to some of its
neighbours, and a search walks along the links. Here first is a version small enough to trace
with a pencil: 30 points on a grid, each new point linked to the two nearest already placed,
and a search for the point nearest a target. It needs only the standard library:

```python
import math
import random

random.seed(184)
names = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcd"
points = {}
while len(points) < 30:  # 30 different points on a 40 x 12 grid
    p = (random.randint(0, 39), random.randint(0, 11))
    if p not in points.values():
        points[names[len(points)]] = p

# Build: add the points in order and link each one to the 2 nearest already in the graph.
links = {n: set() for n in names}
for i, n in enumerate(names[1:], start=1):
    for m in sorted(names[:i], key=lambda m: math.dist(points[n], points[m]))[:2]:
        links[n].add(m)
        links[m].add(n)


def search(query, ef, start="A"):
    """Keep the ef closest points seen; visit the closest unvisited one until none is left."""
    dist = lambda p: (math.dist(points[p], query), p)
    best, visited, scored = [start], [], {start}
    while todo := [p for p in best if p not in visited]:
        here = min(todo, key=dist)
        visited.append(here)
        scored |= links[here]  # measure the distance to every neighbour of `here`
        best = sorted(set(best) | links[here], key=dist)[:ef]
    return best[0], visited, len(scored)


query = (36, 2)
grid = [[" "] * 40 for _ in range(12)]
for n, (x, y) in points.items():
    grid[y][x] = n
grid[query[1]][query[0]] = "*"
print("\n".join("|" + "".join(row) + "|" for row in grid))
for n in "AJKcV":
    print(n, "links to", " ".join(sorted(links[n])))
print("true nearest:", min(names, key=lambda p: math.dist(points[p], query)))
for ef in (1, 2):
    found, visited, scored = search(query, ef)
    print(f"ef={ef}: found {found}, visited {' '.join(visited)}, measured {scored} of 30")
```

```text
|                 A  P                   |
|         a     Z                      R |
|H                   MJ              *   |
|                      K                 |
|             b           c      I       |
| T                  C                X  |
|                    Q                   |
|             F                          |
|    O N           S   U   V            E|
|                             d          |
|    L       Y                        G  |
|      W        B     D                  |
A links to B C H J Z
J links to A C K M P
K links to C J M Q c
c links to K V
V links to D U c d
true nearest: R
ef=1: found c, visited A J K c, measured 12 of 30
ef=2: found R, visited A J K c V d I R X, measured 20 of 30
```

The target is the `*` near the top right. Distances are in grid squares (a terminal squashes
the map sideways).

Trace the first search, `ef=1`, by hand. It starts at A, 19.1 squares from the target. Of A's
neighbours, J is closest to the target (15.0), so it moves there; then to K (14.0), then to c
(11.2). Now c's only neighbours are K (14.0) and V (11.7), both farther from the target than c,
so the search stops and answers c. The true nearest point is R, 2.2 squares away. The way there
goes through V, which first leads *away* from the target, and a walk that only moves closer can
never take that step.

A point where every neighbour is farther away, but that is not the true answer, is called a
**local minimum**. It is like walking downhill in fog to find the bottom of a valley: you can
stop in a hollow halfway down, every direction leading up, and believe you have arrived. Where
the analogy breaks: on a hillside you could feel your way around the rim, while the graph walk
sees nothing but its current point's links.

The second search, `ef=2`, keeps the two closest points it has seen instead of one. When c is a
dead end, V is still on its list, so it visits V, then d (9.9), then I (4.5), then R. It measured
20 points instead of 12 and found the right answer. That list is the whole trick. Its length is
called **ef** (the HNSW paper's name), and the search is a **beam search**: it follows the best
few paths at once instead of only the best one. A longer list escapes more dead ends and
measures more points. On 30 points nothing is saved; the savings come with size.

## HNSW: the same walk, with express lanes

A flat graph like the one above has a problem at scale: a search that starts far from the
target needs many short hops to get there. **HNSW** (hierarchical navigable small world, from a
[2016 paper by Malkov and Yashunin](https://arxiv.org/abs/1603.09320)) adds layers on top.

- **Layer 0** holds every vector, linked to near neighbours, much like the graph above.
- **Each layer above** holds a random sample of the layer below, so its links are longer. With
  the usual setting about 1 vector in 16 reaches layer 1 and 1 in 256 reaches layer 2; with a
  million vectors the top layer is about five levels up and holds a handful.
- **A search** starts at the top, walks greedily (always to the closest neighbour, like
  `ef=1`) to the point nearest the query on that layer, drops a layer from there, and repeats.
  On layer 0 it runs the beam search with ef.

```text
layer 2   A ----------------------------------- R          few vectors, long links
          |                                     |
layer 1   A ------------ K ---------- I ------- R          more vectors, shorter links
          |              |            |         |
layer 0   A -- J -- K -- c -- V -- d -- I -- X -- R ...    every vector, short links
```

The picture is a sketch: real layers are much wider, and every vector has many links on each
layer it appears in.

It works like driving to an address in another city: the motorway to the nearest exit, then
main roads, then streets, each level getting you close enough for the next to finish quickly.
Where the analogy breaks: nobody plans these roads. Which vectors reach the upper layers is a
random draw when each one is inserted, with the chance shrinking fast for each layer up. In
the paper's experiments this makes search cost grow roughly with the logarithm of the
collection's size, not in proportion to it: a thousand times the vectors costs a few times the
work, not a thousand times.

Building the graph is itself a search: each new vector searches the graph so far for its
nearest neighbours and links to the best of them, preferring neighbours in different directions
over a tight cluster on one side (a rule the paper says "significantly increases performance at
high recall").

### The three settings

Every HNSW implementation exposes the same three numbers, under slightly different names:

| What it is | pgvector (default) | Qdrant (default) | Raising it buys | Raising it costs |
|---|---|---|---|---|
| **M**: links per vector | `m` (16) | `m` (16) | recall, most on hard data | memory, build time, some query time |
| Candidate list while building | `ef_construction` (64) | `ef_construct` (100) | a better graph: more recall for the same search effort | build time only |
| Candidate list while searching | `hnsw.ef_search` (40) | `hnsw_ef` (same as `ef_construct` unless set) | recall | query time |

Three practical points follow:

- **The search-time list is the knob you turn in production.** It is set per query or per
  session, without rebuilding anything. Changing M or the build-time list means a rebuild.
- **The graph costs memory beside the vectors.** The guidelines of FAISS, a widely used
  vector search library, give HNSW's memory as `d * 4 + M * 2 * 4` bytes per vector (layer 0
  keeps up to twice M links of 4 bytes each). At 768 numbers and M = 16, that is 3,072 bytes
  of vector and 128 of links: about 4% on top.
- **Filters and graphs do not mix easily.** A filter such as "only the HR handbook" applied
  after the walk can leave fewer than k results, and skipping filtered-out vectors during the
  walk can cut the graph into pieces. Qdrant adds extra links for indexed metadata fields, and
  pgvector offers iterative index scans. If you filter heavily, read your engine's notes.

## Measuring the trade: one setting moves

Now the same idea on real vectors: every sentence in the standard library's docstrings, about
11,000 of them, embedded once with the course's embedding model and saved to `vectors.npy`. The
script takes a minute or two; expand it to see it.

<details><summary>Embed the corpus once</summary>

```python
import importlib
import inspect
import re
import sys
import warnings

import numpy as np
import ollama

warnings.filterwarnings("ignore")
sentences = set()
SKIP = {"__main__", "antigravity", "this", "idlelib", "tkinter", "turtle", "turtledemo"}
for name in sorted(sys.stdlib_module_names - SKIP):
    try:
        module = importlib.import_module(name)
    except Exception:
        continue
    objs = [module, *vars(module).values()]
    objs += [m for c in objs if inspect.isclass(c) for m in vars(c).values()]
    for obj in objs:
        doc = inspect.getdoc(obj) if callable(obj) or inspect.ismodule(obj) else None
        for s in re.split(r"(?<=[.!?])\s+", " ".join((doc or "").split())):
            if 40 <= len(s) <= 300:
                sentences.add(s)
texts = sorted(sentences)
print(len(texts), "sentences")

vecs = []
for i in range(0, len(texts), 256):
    batch = ["search_document: " + t for t in texts[i : i + 256]]
    vecs += ollama.embed(model="slop-nomic-embed-text", input=batch).embeddings
np.save("vectors.npy", np.array(vecs, dtype=np.float32))
```

```text
11114 sentences
```

Your count will differ a little with your Python version. The skip list leaves out the running
script and modules with side effects on import, such as `antigravity`, which opens a browser.

</details>

Next, a graph index over those vectors, and the same search as before with similarity in place
of distance (the dot product, which for these unit-length vectors is the cosine similarity from
the embeddings guide). It is a simplified HNSW: one layer, no limit on links per vector, and
each new vector linked to its exact 16 nearest. Then it searches 200 held-back sentences with
several values of ef and counts how many of each query's true 10 nearest neighbours it found:

```python
import time

import numpy as np

X = np.load("vectors.npy")
order = np.random.default_rng(0).permutation(len(X))
queries, X = X[order[:200]], X[order[200:]]  # hold 200 back to search with

# Build: insert the vectors in order; link each to the M most similar already inserted.
M = 16
links = [[] for _ in X]
for i in range(1, len(X)):
    for j in np.argsort(-(X[:i] @ X[i]))[:M]:
        links[i].append(j)
        links[j].append(i)


def search(q, ef, k=10):
    """The tiny-graph search again, on vectors: higher similarity means closer."""
    score = {0: X[0] @ q}  # every vector measured so far, with its similarity to q
    best, visited = [0], set()
    while todo := [p for p in best if p not in visited]:
        here = max(todo, key=score.get)
        visited.add(here)
        new = [m for m in links[here] if m not in score]
        score.update(zip(new, X[new] @ q))
        best = sorted(set(best) | set(links[here]), key=score.get, reverse=True)[:ef]
    return best[:k], len(score)


start = time.perf_counter()
exact = [set(np.argsort(-(X @ q))[:10]) for q in queries]
ms = (time.perf_counter() - start) * 1000 / len(queries)
print(f"exact: found all 2000 true neighbours, measured {len(X)} vectors, {ms:.2f} ms a query")
for ef in (10, 20, 40, 80, 160):
    results = [search(q, ef) for q in queries]
    hits = sum(len(ex & set(found)) for ex, (found, _) in zip(exact, results))
    measured = np.mean([n for _, n in results])
    print(f"ef={ef:<4} found {hits:4d} of 2000, measured {measured:4.0f} vectors on average")
```

```text
exact: found all 2000 true neighbours, measured 10914 vectors, 0.44 ms a query
ef=10   found 1824 of 2000, measured  584 vectors on average
ef=20   found 1905 of 2000, measured  780 vectors on average
ef=40   found 1956 of 2000, measured 1156 vectors on average
ef=80   found 1987 of 2000, measured 1866 vectors on average
ef=160  found 1999 of 2000, measured 3020 vectors on average
```

Your timing will differ. Four things to read from this:

1. **Recall climbs fast, then flattens**: 91% of the true neighbours at ef = 10, over 99% at
   ef = 80. The last fraction of a percent is the most expensive.
2. **Cost climbs steadily**: each doubling of ef measures 1.3 to 1.6 times as many vectors.
3. **At this size, the index is not worth having.** Exact search took under a millisecond a
   query. The graph search is plain Python and slower than that, even while measuring about 5%
   of the vectors; real libraries run the walk in compiled code, which is why "vectors
   measured" is the fair comparison here.
4. **The saving grows with size.** Add `X = X[:1000]` after the line that holds back the
   queries, then try 3,000: at ef = 10 the search measures 362, 475 and 584 vectors for 1,000,
   3,000 and 10,914. Eleven times the vectors, 1.6 times the work. The real HNSW's layers are
   there to make that growth slower still.

[ANN-Benchmarks](https://ann-benchmarks.com/) draws the same curve for real libraries on real
datasets: recall on one axis, queries per second on the other, one line per library and setting.

## Compressing the vectors

Here are the first four numbers of one of those vectors, and two smaller ways to store them:

```text
float32 (4 bytes each):   0.050   0.046  -0.148  -0.002
int8 (1 byte each):         28      26     -84      -1
binary (1 bit each):         1       1       0       0
```

**Scalar quantization** to int8 maps every number to a whole number from -127 to 127: here the
largest absolute value in the collection, 0.223, becomes 127, so 0.050 becomes 28. **Binary
quantization** keeps only the sign: 1 for positive, 0 for negative. A 768-number vector shrinks
from 3,072 bytes to 768 or to 96. It is the idea from the
[guide on running models locally](12-running-models-locally.md), fewer bits per number, applied
to stored vectors instead of model weights.

Binary vectors are compared by **Hamming distance**: the number of bit positions where they
differ. A processor computes it with two cheap instructions per 64 bits (exclusive-or, then
count the 1 bits), so binary search is fast as well as small.

How much does each lose? Same vectors, same 200 queries, compared with exact search on the
originals:

```python
import numpy as np

X = np.load("vectors.npy")
order = np.random.default_rng(0).permutation(len(X))
queries, X = X[order[:200]], X[order[200:]]
exact = [set(np.argsort(-(X @ q))[:10]) for q in queries]

# int8: one scale for the whole collection maps each number to a whole number in -127..127.
scale = np.abs(X).max()
X8 = np.round(X / scale * 127).astype(np.int8)
# binary: keep only the sign of each number, packed 8 to a byte.
Xb = np.packbits(X > 0, axis=1)

v = X[1, :4]
print("one vector, first 4:", v.round(3), "int8:", X8[1, :4], "bits:", (v > 0) * 1)
print("bytes per vector:", X[0].nbytes, "float32,", X8[0].nbytes, "int8,", Xb[0].nbytes, "binary")


def int8_search(q, k):
    q8 = np.round(q / scale * 127).astype(np.int32)
    return np.argsort(-(X8.astype(np.int32) @ q8))[:k]


def binary_search(q, k):
    differing_bits = np.bitwise_count(Xb ^ np.packbits(q > 0)).sum(axis=1)  # Hamming distance
    return np.argsort(differing_bits, kind="stable")[:k]


def rescored(q, k, factor):
    candidates = binary_search(q, k * factor)  # oversample with the cheap copy...
    return candidates[np.argsort(-(X[candidates] @ q))][:k]  # ...re-rank with the originals


def found(search):
    return sum(len(ex & set(search(q))) for ex, q in zip(exact, queries))


print("int8:", found(lambda q: int8_search(q, 10)), "of 2000")
print("binary:", found(lambda q: binary_search(q, 10)), "of 2000")
for factor in (2, 4, 10):
    hits = found(lambda q: rescored(q, 10, factor))
    print(f"binary, {factor * 10} candidates rescored:", hits, "of 2000")
```

```text
one vector, first 4: [ 0.05   0.046 -0.148 -0.002] int8: [ 28  26 -84  -1] bits: [1 1 0 0]
bytes per vector: 3072 float32, 768 int8, 96 binary
int8: 1980 of 2000
binary: 1222 of 2000
binary, 20 candidates rescored: 1544 of 2000
binary, 40 candidates rescored: 1756 of 2000
binary, 100 candidates rescored: 1898 of 2000
```

int8 keeps 99% of the true neighbours at a quarter of the memory. Binary alone keeps only 61%.
The last three lines show the standard fix:

1. **Oversample**: fetch more candidates than you need with the cheap compressed vectors, say
   40 instead of 10.
2. **Rescore**: compute exact similarities for just those candidates with the full vectors, and
   keep the top 10.

With 40 candidates, binary plus rescoring finds 88% of the true neighbours; with 100, 95%. Only
the shortlist touches the full vectors, so they can live on disk while the small copy sits in
memory. Qdrant has both as settings (`rescore` and `oversampling`), and pgvector does the same
in SQL: search a `binary_quantize(...)` index, then "Re-rank by the original vectors for
better recall".

Binary did badly alone partly because these vectors are short for it. Qdrant's
[quantization guide](https://qdrant.tech/documentation/guides/quantization/) says binary
quantization "is only efficient for high-dimensional vectors and requires a centered
distribution of vector components". In its own test, binary alone kept 76 to 77% of the true
neighbours with a 3,072-number model and 53 to 55% with a 512-number one. These have 768, and
their numbers are not centred on zero. (Subtracting each dimension's average before taking the
sign, which centres them, raised binary alone to 70% and 40-candidate rescoring to 94%.) On a
1,024-number model, Hugging Face's
[quantization study](https://huggingface.co/blog/embedding-quantization) found binary kept
about 92.5% of retrieval quality, and about 96% with rescoring. That measures how well the
relevant documents still rank, not how many exact neighbours survive; both are worth knowing
for your own data.

Two more facts. **Product quantization** splits each vector into pieces and replaces each piece
with the nearest of a small set of learned prototypes; Qdrant offers up to 64 times compression
this way, with more loss. And with 96-byte binary vectors, the 128 bytes of HNSW links per
vector become the bigger part of the memory.

## Choosing an embedding model

One number first. When OpenAI released its third-generation embedding models, it reported that
on the MTEB benchmark "a `text-embedding-3-large` embedding can be shortened to a size of 256
while still outperforming an unshortened `text-embedding-ada-002` embedding with a size of
1536" ([announcement](https://openai.com/index/new-embedding-models-and-api-updates/)). A
vector a sixth of the size, and better.

The number of dimensions is not quality; training is. Dimensions decide cost: storage, memory
and exact-search time all grow in a straight line with them. Some models, that one and
nomic-embed-text v1.5 among them, are trained so that the first part of the vector works on its
own, which is compression by dropping dimensions instead of bits. The name to search for is
**Matryoshka embeddings**, after the nested dolls. Cutting an ordinary model's vectors the
same way damages them.

When you compare models, put these side by side:

- **Retrieval quality on your own questions**: retrieval recall at k and hit rate on a labelled
  set, for the new model and the one you have on the same questions, so you can compare them
  question by question (the paired comparison of the
  [statistics guide](09-statistics-for-evals.md)).
- **Dimensions**: memory and search cost.
- **Model size**: how long ingest takes, how long each query's embedding takes, and how much
  GPU memory it needs.
- **Maximum input length**: text past it is usually cut off without a warning, so the end of
  a long chunk never reaches the vector.
- **Fit**: languages, your domain (code, legal text, product names), the query and document
  prefixes it expects, and its licence.

### What a leaderboard does not tell you

**MTEB** (Massive Text Embedding Benchmark) is the standard public comparison. The
[original paper](https://arxiv.org/abs/2210.07316) covered 8 kinds of task over 58 datasets,
and found that "no particular text embedding method dominates across all tasks". Three cautions
when you read its leaderboard:

- **The overall average mixes tasks you do not care about.** Classification and clustering sit
  beside retrieval. For RAG, look at the retrieval columns.
- **Some models have seen the test.** Hugging Face's
  [RTEB announcement](https://huggingface.co/blog/rteb) says: "When training data sources
  overlap with evaluation datasets, a model's score can become inflated." RTEB answers this
  with datasets kept private.
- **Your documents are not in it.** Internal jargon, product names, error codes and your users'
  phrasing look like none of the public datasets.

Use the leaderboard to make a shortlist of three or four models that fit your budget, then
decide on your own questions.

### What no model can fix

A better model ranks the same text better. It cannot add what the text lacks. If a chunk says
"They are kept for one year" and nothing else, no model can know that "they" are audit logs; if
the answer is split across two chunks, no model can put it back together. Those are chunking
problems, and the last section comes back to them.

## Beyond one vector per chunk

[Better retrieval](18-better-retrieval.md) contrasted two designs. A **bi-encoder** (an ordinary
embedding model) turns the question and each chunk into one vector each, separately, so chunk
vectors can be stored ahead of time. A **cross-encoder** reads the question and a chunk
together, which is far more precise and far too slow for a whole collection. Two designs sit
between them.

### One vector per token: late interaction

Remember `nsmallest` at rank 13 from the embeddings guide. Here is that experiment again: the
full docstrings of some standard modules packed into chunks of up to 1,200 characters, searched
with one vector per chunk and with one vector per token:

```python
import importlib
import inspect

import numpy as np
import ollama
from fastembed import LateInteractionTextEmbedding

# Long chunks: full docstrings of some standard modules, packed into up to 1,200 characters.
docs = []
for name in ["os", "shutil", "json", "re", "itertools", "functools", "textwrap", "random",
             "statistics", "math", "glob", "fnmatch", "tempfile", "hashlib", "base64", "zlib",
             "time", "calendar", "heapq", "bisect", "copy", "difflib", "shlex", "subprocess"]:
    for fname, obj in sorted(vars(importlib.import_module(name)).items()):
        if not fname.startswith("_") and inspect.isroutine(obj) and inspect.getdoc(obj):
            docs.append(f"{fname}(): {inspect.getdoc(obj)}")
chunks = [""]
for doc in docs:
    if len(chunks[-1]) + len(doc) > 1200:
        chunks.append("")
    chunks[-1] += doc[:1200] + "\n\n"

# One vector per chunk, from the course's embedding model.
dense = np.array(ollama.embed(model="slop-nomic-embed-text",
                              input=["search_document: " + c for c in chunks]).embeddings)
# One small vector per token, from a ColBERT model (33M parameters, runs on the CPU).
colbert = LateInteractionTextEmbedding("answerdotai/answerai-colbert-small-v1")
per_token = list(colbert.embed(chunks))
print(len(chunks), "chunks; a chunk has", per_token[0].shape, "per-token vectors, not (768,)")


def maxsim(Q, D):
    """For each query token, the best match among the chunk's tokens; add those up."""
    return (Q @ D.T).max(axis=1).sum()


def rank_of(scores, name):
    order = np.argsort(-np.array(scores))
    return 1 + next(r for r, i in enumerate(order) if name + "()" in chunks[i])


for query, name in [("nsmallest", "nsmallest"), ("getrandbits", "getrandbits"),
                    ("crc32", "crc32"), ("a CRC checksum of some bytes", "crc32"),
                    ("the n lowest values in a collection", "nsmallest"),
                    ("a whole number made of k random bits", "getrandbits")]:
    q = ollama.embed(model="slop-nomic-embed-text",
                     input=["search_query: " + query]).embeddings[0]
    Q = next(colbert.query_embed(query))
    print(f"{query!r:40} one vector: rank {rank_of(dense @ q, name):2}   "
          f"per token: rank {rank_of([maxsim(Q, D) for D in per_token], name)}")
```

```text
127 chunks; a chunk has (171, 96) per-token vectors, not (768,)
'nsmallest'                              one vector: rank 13   per token: rank 1
'getrandbits'                            one vector: rank  9   per token: rank 1
'crc32'                                  one vector: rank  3   per token: rank 1
'a CRC checksum of some bytes'           one vector: rank  5   per token: rank 1
'the n lowest values in a collection'    one vector: rank  2   per token: rank 4
'a whole number made of k random bits'   one vector: rank 23   per token: rank 5
```

The per-token model is a **ColBERT** model, from the
[2020 paper by Khattab and Zaharia](https://arxiv.org/abs/2004.12832). It turns the first chunk
into 171 vectors of 96 numbers, one for each of its tokens, instead of one vector of 768. The
question gets a vector per token too. The score is called **MaxSim**: for each question token,
find its single best match among the chunk's tokens, then add up those best matches.

Look at what that does for `nsmallest`. The model's vocabulary has no such word, so the question
splits into four word pieces: `ns`, `mal`, `les`, `t`. Printing each one's best match in the right
chunk shows each finding the same piece there, with similarities of 0.86 to 0.91. One vector
for the whole chunk averaged that match away among everything else the chunk says; per-token
vectors keep it. The vectors are contextual, too: each token's vector depends on the words
around it, so "bank" in "river bank" and in "bank account" get different vectors, and matches
are by meaning in context, not by spelling.

It is called **late interaction** because the question and the chunk are encoded separately,
like a bi-encoder, so chunk vectors are computed once and stored; they meet only late, at
search time, token by token. The paper found it competitive with the cross-encoders of the time
"while executing two orders-of-magnitude faster".

| Design | Stored per chunk | Where question meets chunk | Cost per query |
|---|---|---|---|
| Bi-encoder | one vector | after encoding: one similarity | lowest |
| Late interaction | one vector per token | after encoding: every question token against every chunk token | more storage and arithmetic |
| Cross-encoder | only the text | inside the model, reading both | one model run per chunk |

An analogy: one vector per chunk is the blurb on the back of a book; per-token vectors are the
index at the back, every term with where it appears. Where it breaks: a book's index lists exact
words, while these entries carry meaning in context, so near-synonyms match too.

The costs are real. That first chunk takes 171 × 96 × 4 bytes, about 66 KB, against 3 KB for one
768-number vector: some twenty times the storage. ColBERTv2's compression cut that six to ten
times ([paper](https://arxiv.org/abs/2112.01488)), and a common pattern skips indexing token
vectors altogether: fetch a pool with ordinary search, then rescore only the pool with MaxSim.
And on the paraphrased questions in the last two rows, the single vector won one of the two:
per-token matching shines on names and rare terms, and is not better everywhere.

### Learned sparse vectors: SPLADE

The hybrid search guide showed keyword search as a **sparse vector**: one slot per word of the
vocabulary, almost all zero, each slot a word you can read. **SPLADE**
([Formal and others, 2021](https://arxiv.org/abs/2107.05720)) keeps that shape but has a neural
network choose the weights, and lets it switch on words the text does not contain:

```python
from fastembed import SparseTextEmbedding
from tokenizers import Tokenizer

splade = SparseTextEmbedding("prithivida/Splade_PP_en_v1")
vocab = Tokenizer.from_pretrained("Qdrant/Splade_PP_en_v1")  # slot number -> word piece


def weights(vec):
    return {vocab.id_to_token(int(i)): float(w) for i, w in zip(vec.indices, vec.values)}


doc = weights(next(splade.embed(["Deleted files stay in the trash for 30 days, "
                                 "then are removed for good."])))
query = weights(next(splade.query_embed("how long until deleted files are gone")))
for name, w in [("document", doc), ("query", query)]:
    top = sorted(w.items(), key=lambda kv: -kv[1])[:12]
    print(f"{name}: {len(w)} of {vocab.get_vocab_size()} slots non-zero;",
          ", ".join(f"{t} {v:.2f}" for t, v in top))
shared = {t: doc[t] * query[t] for t in doc.keys() & query.keys()}
print("score", round(sum(shared.values()), 2), "from",
      ", ".join(f"{t} {v:.2f}" for t, v in sorted(shared.items(), key=lambda kv: -kv[1])))
```

```text
document: 56 of 30522 slots non-zero; trash 1.99, deleted 1.98, long 1.81, garbage 1.51, files 1.28, remove 1.27, file 1.25, time 1.17, removal 1.16, last 1.09, waste 0.80, good 0.75
query: 19 of 30522 slots non-zero; long 2.57, deleted 2.01, time 1.76, gone 1.48, last 1.34, file 1.10, files 1.02, until 0.96, remove 0.84, retired 0.65, removal 0.62, expired 0.32
score 16.8 from long 4.65, deleted 3.97, time 2.06, last 1.45, file 1.37, files 1.30, remove 1.07, removal 0.72, gone 0.11, expired 0.06, old 0.01, later 0.01
```

The sentence never says "long", "time", "garbage" or "removal"; the model added them, because a
sentence about files staying 30 days is about how long things last. The two texts share only
"deleted" and "files" as written words, yet most of the score of 16.8 comes from slots the model
switched on: "long" alone gives 4.65. Keyword search would have scored only the literal overlap.

Why this shape is attractive:

- It runs on an **inverted index**, the structure behind keyword search: a map from each word
  to the chunks that contain it, so a search touches only chunks that share a slot with the
  query.
- It keeps exact terms. In the 127-chunk test above, SPLADE also put `nsmallest`,
  `getrandbits` and `crc32` first.
- You can read why a chunk matched, as in the last line of the output.

And its limits: the expansions are learned, so they can be wrong (in another test, ".bat files"
switched on "batman"); this model reads English and at most 512 tokens of a chunk; and on "the
n lowest values in a collection" it put the right chunk 18th, where one dense vector had it
second.

Both designs earn their place where single vectors are weak: identifiers, rare terms, long
chunks. But a hybrid of keyword and dense search already catches many of those, so the real
question is whether either beats the hybrid pair you have, on your questions, for its cost.

## Giving chunks back their context

A help centre has a page called "Admin console" with sections on audit logs. One of its
sections, "Retention", says only: "They are kept for one year, then deleted." Other pages have
retention sections too. Here are twelve such chunks, embedded two ways: with the heading path
in front of each chunk (the fix from [the RAG guide](03-what-rag-is.md)), and with a line of
context that a local model writes for each chunk after reading the whole page:

```python
import numpy as np
import ollama

pages = {
    "Admin console": {
        "Overview": "Business plan admins manage members, single sign-on and audit logs here.",
        "Audit logs": "Audit logs record every view, download, share and deletion in the team, "
                      "with who did it and when.",
        "Turning them on": "They are off by default. An admin turns them on under Security.",
        "Retention": "They are kept for one year, then deleted. Export them as a CSV file first "
                     "if you need them for longer.",
    },
    "Trash": {"Overview": "Deleted files go to the trash, and you can restore them from there.",
              "Retention": "Items stay there for 30 days, then they are deleted for good."},
    "Version history": {"Overview": "Every time a file changes, the previous version is saved.",
                        "Retention": "Older ones are kept for 90 days on the Personal plan and "
                                     "for a year on Business."},
    "Activity feed": {"Overview": "The activity feed shows recent changes to the files you can see.",
                      "Retention": "Entries are kept for 30 days. Admins see entries for the "
                                   "whole team."},
    "Shared links": {"Overview": "Anyone with a share link can view the file.",
                     "Expiry": "They keep working until you remove them, unless you set an end "
                               "date."},
}
# The prompt from Anthropic's "Introducing Contextual Retrieval".
PROMPT = """<document>
{document}
</document>
Here is the chunk we want to situate within the whole document
<chunk>
{chunk}
</chunk>
Please give a short succinct context to situate this chunk within the overall document for \
the purposes of improving search retrieval of the chunk. Answer only with the succinct \
context and nothing else."""

paths, plain, contextual = [], [], []
for page, sections in pages.items():
    document = f"# {page}\n\n" + "\n\n".join(f"## {h}\n{t}" for h, t in sections.items())
    for heading, text in sections.items():
        reply = ollama.chat(model="slop-qwen3-4b-instruct", options={"temperature": 0},
                            messages=[{"role": "user", "content": PROMPT.format(
                                document=document, chunk=text)}])
        context = reply.message.content.strip()
        paths.append(f"{page} > {heading}")
        plain.append(f"{page} > {heading}\n{text}")  # the heading path, as a splitter gives it
        contextual.append(f"{context}\n{page} > {heading}\n{text}")
        if heading == "Retention" and page == "Admin console":
            print("context written for the chunk:", context)


def embed(texts, prefix="search_document: "):
    return np.array(ollama.embed(model="slop-nomic-embed-text",
                                 input=[prefix + t for t in texts]).embeddings)


P, C = embed(plain), embed(contextual)
checks = [("How long are audit logs kept?", "Admin console > Retention"),
          ("Are audit logs on by default?", "Admin console > Turning them on"),
          ("How long are old versions of a file kept?", "Version history > Retention")]
for question, target in checks:
    q = embed([question], "search_query: ")[0]
    t = paths.index(target)
    ranks = [int((M @ q > (M @ q)[t]).sum()) + 1 for M in (P, C)]
    print(f"{question:42} heading path only: rank {ranks[0]}   with context: rank {ranks[1]}")
```

```text
context written for the chunk: This sentence explains the retention policy for audit logs, specifying that logs are stored for one year before deletion and advising exporting them as a CSV for longer-term preservation.
How long are audit logs kept?              heading path only: rank 3   with context: rank 1
Are audit logs on by default?              heading path only: rank 2   with context: rank 1
How long are old versions of a file kept?  heading path only: rank 1   with context: rank 1
```

The line the model writes can change from run to run, even at temperature 0. Another run wrote
"This chunk explains the retention policy and export recommendation for audit logs, which are
detailed in the Audit Logs section of the Admin Console." and gave the same ranks.

Read the three rows together. The heading path "Version history > Retention" names its subject,
so it is enough on its own, and the generated line adds nothing there. "Admin console >
Retention" does not say audit logs, and with only the heading path the chunk came third, behind
the activity feed's "Entries are kept for 30 days". The generated line names audit logs, and the
chunk comes first. (With no heading path at all, it came fifth.)

The rule: the cheap fix, the heading path, works when the heading names the subject; a
generated line earns its cost when the subject is named somewhere else in the document.

### Contextual retrieval

That technique is Anthropic's
[contextual retrieval](https://www.anthropic.com/news/contextual-retrieval): before indexing, a
model reads the whole document and writes 50 to 100 tokens of context for each chunk, which is
embedded and keyword-indexed with it. On their test sets, the share of questions whose relevant
chunks were missing from the top 20 fell from 5.7% to 3.7% with contextual embeddings (35% fewer
failures), to 2.9% with contextual keyword search added (49%), and to 1.9% with a reranker on
top (67%).

The cost is one model call per chunk, each carrying the whole document. Prompt caching (reusing
the processed document across the calls for its chunks) keeps that affordable with a paid API:
Anthropic estimated $1.02 per million document tokens in 2024. With a local model the cost is
time, growing with the number of chunks times the length of their documents. Two cautions: a
small model writes uneven context (print every line in the run above and some are long and
generic, one saying its chunk "should be prioritized in search results"), so read a sample
before indexing thousands; and the context must be written again whenever its document changes.

### Late chunking

**Late chunking** ([Günther and others, 2024](https://arxiv.org/abs/2409.04701)) gets context
without a chat model. Jina's example is a text whose first sentence names Berlin, followed by
chunks that say only "Its more than 3.85 million inhabitants..." and "The city is also...".
Embedded on its own, the "Its" chunk scored 0.708 against the query "Berlin"; with late
chunking, 0.825.

An embedding model normally produces a vector for every token and averages them into one vector
for the text (**mean pooling**). Late chunking runs the *whole document* through a long-context
embedding model once, then averages each chunk's own stretch of token vectors. Each token's
vector was computed while the model could see the whole document, so the "Its" chunk already
carries "Berlin". It needs no extra training, but it does need a model with a long input limit
and access to per-token vectors, which most embedding APIs, Ollama's included, do not return:
they give one finished vector per input.

### Summary trees

Some questions are about a whole document: "What are the main changes in this release?" No
single chunk answers that. **RAPTOR** ([Sarthi and others, 2024](https://arxiv.org/abs/2401.18059))
builds a tree: group similar chunks, have a model summarize each group, then group and summarize
the summaries, up to a few levels. All levels are indexed together, so a broad question can
match a summary and a specific one a leaf chunk. With GPT-4, the paper reports improving the best
result on the QuALITY long-document benchmark "by 20% in absolute accuracy". The cost is summary
calls at every level, again whenever the documents change.

### Pictures and page images

There are two ways to make images and scanned pages findable. The first turns them into text: a
small vision-language model (a chat model that accepts images as well as text) describes each
image, and the description is indexed like any chunk.
It fits the pipeline you have, and finds only what the description mentions. The second embeds
the page image itself. **ColPali** ([Faysse and others, 2024](https://arxiv.org/abs/2407.01449))
cuts a page image into patches and produces one vector per patch, about 1,030 vectors of 128
numbers for a page, then scores a question with the same MaxSim as ColBERT. Tables, charts and
layout count without any text extraction, at the cost of many vectors per page and a GPU to
index.

## When to bother

Roughly in the order the problems show up:

| Symptom | Try first | What it costs |
|---|---|---|
| A collection of thousands or tens of thousands of chunks | exact search, and no tuning | nothing |
| Search too slow at millions of vectors | HNSW; raise the search-time list until index recall stops improving | memory for the graph, a rebuild for other settings |
| Vectors do not fit in memory | int8; binary with oversampling and rescoring if the model has many dimensions | a little recall, measured |
| Identifiers and rare names missed | hybrid search first; then per-token or learned sparse vectors | storage, ingest time, another index |
| Chunks that do not name their subject | the heading path; then generated context | one model call per chunk |
| Broad questions over long documents | a summary tree | summary calls at every level |

Qdrant agrees about the first row. It builds no HNSW graph for a segment until its vectors pass
a size threshold (10,000 KB by default in current versions, which is about 3,300 vectors of
768 numbers), because "While a segment is small, a full scan is fast, and building an index would
cost more than it saves."

## Common misconceptions

**"The vector database always returns the true nearest neighbours."** With an approximate index
it returns most of them. In this guide's experiment the graph found 1,824 of 2,000 with a short
search-time list and 1,999 with a long one. Engines have an exact switch so you can measure the
difference on your own questions.

**"Higher-dimensional embeddings are better."** A 256-number cut of a newer model beat an older
model's 1,536 numbers on MTEB. Dimensions decide storage and search cost; training decides
quality. Compare models on your questions and treat dimensions as a cost.

**"Index tuning matters at a few thousand chunks."** Exact search over 11,000 vectors took under
a millisecond, and Qdrant does not even build a graph for small segments. At that size your time
goes further on chunking, the embedding model and hybrid search.

**"A better embedding model fixes bad chunks."** A model ranks the text it is given. "They are
kept for one year" does not contain "audit logs", and no model can find that in it. Fix the
chunk: a heading path, generated context or late chunking.

**"Compressing vectors ruins search."** int8 kept 99% of the true neighbours at a quarter of the
size. Binary alone lost a lot on 768-number vectors, and oversampling with rescoring won most of
it back. Measure it for your model; do not assume either way.

## Check yourself

1. Your team moves from exact search to HNSW. Index recall at 10 is 0.95, and the hit rate on
   your labelled questions did not change. How can both be true?

   <details><summary>Answer</summary>

   Index recall counts every true neighbour in the top 10, including near-ties at ranks 9 and
   10 that get swapped for almost-as-close chunks. The hit rate asks only whether the chunk
   that answers each question is there, and that chunk is usually near the top, where the index
   rarely misses. Track both: a falling index recall warns you before the hit rate moves.

   </details>

2. In the 30-point graph, why did the search with `ef=1` stop at c, and what did `ef=2` change?

   <details><summary>Answer</summary>

   c was a local minimum: both its neighbours, K and V, were farther from the target than c, so
   a walk that only moves closer had nowhere to go. With a list of two, V stayed on the list as
   the second-best point seen, so the search visited it and found the path through d and I to
   R, at the cost of 20 measurements instead of 12.

   </details>

3. Which HNSW setting can you change without rebuilding the index, and what do you watch while
   raising it?

   <details><summary>Answer</summary>

   The search-time candidate list (`hnsw.ef_search` in pgvector, `hnsw_ef` in Qdrant). Watch
   index recall against exact search on real questions, and latency; stop when recall stops
   improving. M and the build-time list need a rebuild.

   </details>

4. You have 50 million vectors of 1,024 numbers and memory for about a quarter of them as
   float32. What do you try, and what do you measure?

   <details><summary>Answer</summary>

   int8 needs exactly a quarter, leaving nothing for the graph. Binary is a thirty-second of
   the size and suits vectors this long: keep binary vectors in memory and the originals on
   disk, and rescore an oversampled shortlist. Measure index recall against exact search and
   latency for a few oversampling factors, then the hit rate on labelled questions for the
   settings worth keeping.

   </details>

5. Model A has 3,072 dimensions and scores one point higher on the MTEB average than model B,
   which has 768. Which do you choose?

   <details><summary>Answer</summary>

   Neither, on that evidence. One point of an average over many task types and public datasets,
   some of which models may have trained on, says little about your documents, and B costs a
   quarter of the storage and search time. Run both on your labelled questions and choose on
   quality next to cost.

   </details>

6. Why does a ColBERT model find `nsmallest` in a long chunk when one vector per chunk does not,
   and what does it cost?

   <details><summary>Answer</summary>

   It keeps one vector per token, and MaxSim lets each question token find its best match
   anywhere in the chunk, so the pieces of `nsmallest` each find their twins. One vector has to
   sum up the whole chunk, and one name among a dozen functions' worth of text barely moves it.
   The cost is storage (171 vectors instead of one, about twenty times the bytes) and more
   arithmetic per chunk.

   </details>

7. A chunk reads: "This setting is ignored when the second option is on." Which of these help:
   a better embedding model, the heading path, generated context, late chunking?

   <details><summary>Answer</summary>

   A better embedding model does not: the chunk never says which setting or which option. The
   heading path helps only if the heading names them. Generated context and late chunking both
   bring in the rest of the document, which is where the names are.

   </details>

## Go deeper

- [Efficient and robust approximate nearest neighbor search using Hierarchical Navigable Small
  World graphs](https://arxiv.org/abs/1603.09320) (Malkov and Yashunin): the HNSW paper, with
  the layer construction and the neighbour-selection rule. For readers comfortable with
  papers who want the algorithm exactly.
- [Hierarchical Navigable Small Worlds (HNSW)](https://www.pinecone.io/learn/series/faiss/hnsw/)
  (Pinecone): a visual walk through layers, insertion and the three settings, with FAISS code.
  The best first read after this guide.
- [ANN-Benchmarks](https://ann-benchmarks.com/): recall against queries per second for many
  libraries on real datasets. For when you choose a library or want to see the curve at scale.
- [Binary and Scalar Embedding Quantization](https://huggingface.co/blog/embedding-quantization)
  (Hugging Face): int8 and binary embeddings with rescoring, measured, with code. For anyone
  sizing memory.
- [An Overview of Late Interaction Retrieval Models](https://weaviate.io/blog/late-interaction-overview)
  (Weaviate): ColBERT, ColPali and their storage costs, with diagrams. For deciding whether
  per-token vectors are worth it.
- [SPLADE for Sparse Vector Search Explained](https://www.pinecone.io/learn/splade/) (Pinecone):
  how the sparse vector is built from the model's output, step by step. For the mechanism
  behind the SPLADE example.
- [Late Chunking in Long-Context Embedding Models](https://jina.ai/news/late-chunking-in-long-context-embedding-models/)
  (Jina): the Berlin example and the method, with code. For anyone with a long-context
  embedding model.
- [Introducing RTEB](https://huggingface.co/blog/rteb) (Hugging Face): why public embedding
  scores can be inflated and how private datasets help. Read before trusting a leaderboard.

## Try it here

- [Lab 54](../labs/54-vector-index-tuning.md) puts the course's index on a Qdrant server and
  measures HNSW settings and quantization: index recall against exact search, latency and
  memory, then retrieval quality for the settings worth keeping.
- [Lab 39](../labs/39-embedding-model-comparison.md) compares embedding models on the course's
  own questions, with their costs next to the scores.
- [Lab 59](../labs/59-multi-vector-and-learned-sparse-retrieval.md) adds per-token and learned
  sparse vectors beside the hybrid pair, and [lab 60](../labs/60-chunk-context.md) builds
  contextual retrieval, late chunking and a summary tree. [Lab 56](../labs/56-multimodal-retrieval.md)
  makes screenshots and diagrams findable.
- `./slop search "<a function name from the docs>"` shows where a rare name lands in the
  course's own index. The [RAG and vector databases](../field-guide/rag-and-vector-databases.md#vector-index-tuning)
  page of the field guide describes how that index is configured.
