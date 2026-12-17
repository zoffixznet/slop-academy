# Keyword search, hybrid search and how two rankings become one

About 20 minutes. [Embeddings: turning meaning into numbers you can search](04-embeddings-and-similarity.md)
showed what embedding search is good at and where it misses. This guide covers the other kind
of search, and how real systems run both and merge the results.

## Why this matters

Ask a help centre two questions:

> Can I upload an exe file?
>
> Why does the app log me out when I come back from lunch?

The first hinges on one rare, exact word, "exe". The second shares no word with the page that
answers it ("Sessions end after 30 minutes of inactivity"). Below, keyword search gets the
first right and finds nothing for the second; embedding search gets the second right and puts
the answer to the first in third place.

So most RAG systems run both and merge the two lists. The merge is easy to get wrong, and how
many results you keep costs you on every question. By the end you will be able to read a
result line like this and recompute its score by hand:

```text
1. 6499edefdaa4 rrf=0.0325 dense=0.741 (dense#1 sparse#2)
```

## Keyword search by hand

Here is a tiny help centre, written as the start of a Python script. Every example in this
guide uses it.

```python
docs = {
    "A": "Error E1042 means the file is larger than the 2 GB upload limit.",
    "B": "Error E1402 means the file type is not allowed, for example an .exe file.",
    "C": "Large files upload in parts, so if your connection drops, only the failed part "
         "is sent again.",
    "D": "Sessions end after 30 minutes of inactivity. Sign in again to continue.",
    "E": "Release notes for version 4.2: a faster upload page, dark mode, a new sharing "
         "dialog, keyboard shortcuts in the editor, folder colours, better search, and "
         "many smaller fixes to how files are sorted, listed, previewed and shared.",
}
```

**Keyword search** (also called **lexical search**) matches the words themselves. It lowercases
the question and each document, splits them into words, and drops very common words such as
"can", "I" and "an" (**stop words**). "Can I upload an exe file?" becomes `upload`, `exe`,
`file`. Then it scores each document by the question words it contains.

Simply counting matches has three flaws. **BM25** ("best matching", from the Okapi search
system of the 1980s and 1990s), the default scoring in most text search engines, fixes each
one.

**Rare words count more.** `upload` is in three of the five documents, so matching it says
little; `exe` is in one, so matching it says a lot. Each word gets a weight called **IDF**
(inverse document frequency) that rises as fewer documents contain it: 0.54 for `upload`
(3 of 5), 0.88 for `file` (2 of 5), 1.39 for `exe` (1 of 5). A word found everywhere, like
"the", gets almost nothing.

**Repeats count less each time.** A page that says "file" ten times is not ten times as
relevant. In B, one "file" would be worth 1.12 times the word's weight; two are worth 1.49
times, not 2.24. No number of repeats takes the multiplier past 2.2.

**Long documents are discounted.** One match in a short document is stronger evidence than one
match in a long one that covers many things. E mentions "upload" once in 28 words, A once in
10 (the average is 13.6), so "upload" is worth 0.60 in A but only 0.38 in E.

B's score is a sum with one term per question word:

| Question word | In B? | IDF | × repeat and length factor | = |
|---|---|---|---|---|
| upload | no | | | 0 |
| exe | once | 1.386 | 1.121 | 1.555 |
| file | twice | 0.875 | 1.486 | 1.301 |
| **Total** | | | | **2.856** |

Two settings shape the factor, `k1` (how fast repeats stop counting) and `b` (how much length
matters); 1.2 and 0.75 are the usual values, and the defaults in Lucene, the library under
Elasticsearch. The whole method in standard-library Python, after the documents in one file:

```python
import math
import re
from collections import Counter

STOP = {"a", "an", "and", "are", "be", "can", "do", "does", "for", "how", "i", "if", "in",
        "is", "it", "me", "my", "of", "on", "or", "so", "the", "to", "what", "when", "why",
        "you", "your"}


def words(text):
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP]


doc_words = {name: words(text) for name, text in docs.items()}
N = len(docs)
avg_len = sum(len(ws) for ws in doc_words.values()) / N
doc_freq = Counter(w for ws in doc_words.values() for w in set(ws))


def idf(word):  # rare words count more
    n = doc_freq[word]
    return math.log(1 + (N - n + 0.5) / (n + 0.5))


def bm25(query, name, k1=1.2, b=0.75):
    counts = Counter(doc_words[name])
    length = 1 - b + b * len(doc_words[name]) / avg_len  # long documents count less
    score = 0.0
    for word in words(query):
        tf = counts[word]
        if tf:  # each repeat adds less: this fraction never reaches k1 + 1
            score += idf(word) * tf * (k1 + 1) / (tf + k1 * length)
    return score


def keyword_search(query):
    scores = {name: bm25(query, name) for name in docs}
    return sorted((n for n in scores if scores[n] > 0), key=lambda n: -scores[n]), scores


ranking, scores = keyword_search("Can I upload an exe file?")
for name in ranking:
    print(name, round(scores[name], 2))
```

```text
B 2.86
A 1.59
C 0.58
E 0.38
```

D is not last; it is absent, because it shares no word with the question. Real engines usually
also reduce words to a stem, so "files" would match "file", and keep an **inverted index**:
like the index at the back of a book, it maps each word to the documents containing it, so a
query touches only those. That is why keyword search over millions of documents takes
milliseconds and needs no GPU.

## Dense and sparse: two shapes of vector

Embedding search is also called **dense retrieval**, and keyword search **sparse retrieval**.
The words describe the vectors.

The course's embedding model turns B into 768 numbers, all of them in use, none meaning
anything you could name. That is **dense**:

```text
[0.021, 0.023, -0.121, -0.023, ... 764 more]
```

Keyword search sees B as one slot for every distinct word in the whole collection (its
**vocabulary**), holding that word's weight in B, or zero if B lacks the word. Our documents
use 59 distinct words and B uses 9, so 50 slots are zero. A real collection has
hundreds of thousands of words and a document uses a few hundred, so nearly every slot is
zero. That is **sparse**, stored as just the non-zero entries, each a word you can read:

```text
{"error": 0.98, "e1402": 1.55, "means": 0.98, "file": 1.30, "type": 1.55,
 "not": 1.55, "allowed": 1.55, "example": 1.55, "exe": 1.55}
```

The question is a sparse vector too: `{"upload": 1, "exe": 1, "file": 1}`. Multiply the slots
they share and add: 1.55 + 1.30, B's score of 2.86 up to rounding. Both searches compare
vectors and sort; they differ in what the slots hold. **Learned sparse** models such as
[SPLADE](https://arxiv.org/abs/2107.05720) sit in between: a neural network picks the word
weights and can add related words absent from the text.

## Each search fails where the other works

Append this to the script to rank the same documents by embedding and compare. It needs Ollama
and the course's embedding model, and uses the `embed()` helper from the embeddings guide:

```python
import numpy as np
import ollama


def embed(texts, prefix):
    resp = ollama.embed(model="slop-nomic-embed-text", input=[prefix + t for t in texts])
    return np.array(resp.embeddings)


names = list(docs)
doc_vecs = embed(list(docs.values()), "search_document: ")


def dense_search(query):
    scores = doc_vecs @ embed([query], "search_query: ")[0]  # cosine: the vectors have length 1
    ranking = [names[i] for i in np.argsort(-scores)]
    return ranking, dict(zip(names, scores))


def compare(query):
    kw, kw_scores = keyword_search(query)
    dense, dense_scores = dense_search(query)
    print(query)
    print("  keyword:", ", ".join(f"{n} {kw_scores[n]:.2f}" for n in kw) or "(no shared words)")
    print("  dense:  ", ", ".join(f"{n} {dense_scores[n]:.3f}" for n in dense))


compare("Can I upload an exe file?")
compare("Why does the app log me out when I come back from lunch?")
compare("How big can a file be?")
```

```text
Can I upload an exe file?
  keyword: B 2.86, A 1.59, C 0.58, E 0.38
  dense:   C 0.665, A 0.663, B 0.646, E 0.593, D 0.522
Why does the app log me out when I come back from lunch?
  keyword: (no shared words)
  dense:   D 0.608, C 0.542, E 0.503, A 0.479, B 0.465
How big can a file be?
  keyword: B 1.30, A 0.98
  dense:   A 0.722, C 0.643, B 0.612, E 0.524, D 0.478
```

Embedding search ranks all five documents every time; it has no notion of "no match". The
first two questions:

| | "Can I upload an exe file?" | "...log me out when I come back from lunch?" |
|---|---|---|
| Right document | B (file types) | D (sessions) |
| Keyword search | B first: rare "exe" outweighs the rest | nothing: no shared word |
| Embedding search | B third, behind two pages on uploading large files | D first |

The first is the typical keyword win. An embedding holds the gist, and "a question about
uploading a file" fits A, B and C alike. Identifiers (error codes, ticket numbers, function
names) are the extreme case: in the embeddings guide a
[search for one ticket number](04-embeddings-and-similarity.md#what-semantic-search-is-good-at-and-what-it-misses)
put the right ticket fourth, behind tickets whose numbers merely looked alike. The second is
the typical embedding win: the same meaning in different words. Keyword search cannot match
words that are not there.

| | Keyword search (BM25) | Embedding search |
|---|---|---|
| Strong on | identifiers, names, rare and new words | paraphrases, synonyms, the user's own wording |
| Weak on | different words for the same thing | exact tokens, rare words, negation |
| Explains a hit | yes: these words matched | not really: the vectors were close |

You cannot know in advance which kind of question a user will ask, so the default is to run
both and merge the lists. That is **hybrid search**.

## Why you cannot average the scores

"How big can a file be?" The answer is A, the 2 GB limit. No document contains "big", so
keyword search ranks by "file" alone, and B, which says it twice, wins. Embedding search puts A
first. Now average the scores:

| | BM25 | Cosine | Average |
|---|---|---|---|
| A | 0.98 | 0.722 | 0.851 |
| B | 1.30 | 0.612 | 0.956 |
| C | none (0) | 0.643 | 0.322 |

B wins, and not on merit. Cosine similarity runs from -1 to 1, and here even the unrelated D
scores 0.478, so the useful differences are hundredths. BM25 has no fixed range: it grows with
how many question words match and how rare they are, so longer questions produce bigger
numbers. In an average, whichever score has bigger numbers on this question decides, and that
changes from question to question.

Rescaling each list to 0 to 1 and taking a weighted sum does work, but the weight must be tuned
on questions with known answers, and Elastic's engineers
[found](https://www.elastic.co/search-labs/blog/improving-information-retrieval-elastic-stack-hybrid)
that the best weight changed between datasets and models. The usual default sidesteps scales
altogether.

## Reciprocal rank fusion

Two judges at a baking contest: one marks out of 10, the other out of 100. Add raw marks and
the second counts ten times as much; compare places instead and both count equally. The catch:
places throw away margins. A cake that won by a mile and one that won by a crumb are both just
"first".

**Reciprocal rank fusion** (RRF) works on places. For each document, take its position
(**rank**, from 1) in each list and add up 1 / (60 + rank). A list that lacks the document adds
nothing. Sort by the total. By hand, for "How big can a file be?":

| | Keyword rank | Dense rank | From keyword | From dense | RRF score |
|---|---|---|---|---|---|
| A | 2 | 1 | 1/62 = 0.01613 | 1/61 = 0.01639 | 0.03252 |
| B | 1 | 3 | 1/61 = 0.01639 | 1/63 = 0.01587 | 0.03227 |
| C | none | 2 | 0 | 1/62 = 0.01613 | 0.01613 |

A wins: second and first beats first and third. C was second in the dense list, but keyword
search never found it, so it falls far behind.

The 60 is a constant, often written k (no relation to the top k below), from the
[2009 paper](https://cormack.uwaterloo.ca/cormacksigir09-rrf.pdf) that introduced RRF, whose
authors found it "near-optimal, but that the choice was not critical". It flattens the curve:
without it, first place would score 1/1 and second 1/2, and one list's favourite would
dominate. With 60, first and second differ by little, so agreement between the lists matters
most. Elasticsearch defaults to 60 too. In code (append):

```python
def rrf(rankings, k=60):
    scores = {}
    for ranking in rankings:
        for rank, name in enumerate(ranking, start=1):
            scores[name] = scores.get(name, 0) + 1 / (k + rank)
    return sorted(scores.items(), key=lambda item: -item[1])


for query in ["How big can a file be?", "Can I upload an exe file?"]:
    fused = rrf([keyword_search(query)[0], dense_search(query)[0]])
    print(query, " ".join(f"{name} {score:.4f}" for name, score in fused))
```

```text
How big can a file be? A 0.0325 B 0.0323 C 0.0161 E 0.0156 D 0.0154
Can I upload an exe file? B 0.0323 C 0.0323 A 0.0323 E 0.0312 D 0.0154
```

The second line shows the limit. B was first and third, C third and first, A second and second:
B and C tie exactly, A is about 0.00001 behind, and B leads only because of how the tie breaks. RRF
sees positions, never text, so it cannot settle a sharp disagreement. That takes a
**reranker**, a model that reads the question and each candidate together, covered in a later
guide.

Three properties to remember:

1. **Agreement wins.** A document at rank 61 or better in both lists beats any document that
   is in only one list, even in first place there (2/121 is more than 1/61). That is usually
   right, but it has a cost: when the answer is a page that only keyword search can find, say
   by its error code, that page lands below every document both searches returned.
2. **The score is not relevance.** It depends only on positions. Whatever both searches put
   first scores 0.0328 (1/61 + 1/61), whether it answers the question or is merely the least
   bad of a hopeless lot. Never threshold it; to detect "nothing relevant", use something like
   the best cosine similarity, tested on real questions.
3. **It needs no tuning**, hence the default. A [2023 study](https://arxiv.org/abs/2210.11934)
   found a well-tuned weighted sum can beat it: a strong default, not the last word.

Now the line from the start: `dense#1 sparse#2` means first in the embedding list and second
in the keyword list, so `rrf` = 1/61 + 1/62 = 0.03252, the same as A. `dense=0.741` is the
cosine similarity. A hit marked `dense#-` came from keyword search alone, so it scores at most
1/61 = 0.0164 and, by the first property, sits below the hits both searches found.

## How many to fetch, how many to keep

Two numbers control a hybrid search:

- The **candidate pool**: how many results each search returns before fusion, say 20 each.
- **top k**: how many fused results go into the prompt, say 5
  ([RAG from first principles](03-what-rag-is.md) introduced it).

```mermaid
flowchart LR
    Q[Question] --> K["Keyword search<br/>top 20"]
    Q --> D["Embedding search<br/>top 20"]
    K --> F["Fuse the ranks (RRF)"]
    D --> F
    F --> T["Keep top k = 5"]
    T --> P["Prompt"]
```

Fetch more than you keep, because fusion promotes documents neither search put near the top.
Eighth in both lists scores 2/68 = 0.0294, ahead of first in one list and 30th in the other
(1/61 + 1/90 = 0.0275). With pools of 5, fusion would never see it. The pool is cheap:
milliseconds of search, and none of it reaches the model.

top k is not cheap. With chunks of about 300 tokens, k = 5 adds about 1,500 tokens to every
question and k = 20 about 6,000: money with a paid API, time with any model. It also adds
distraction: the extra chunks are mostly less relevant, and models use the middle of a long
prompt less reliably than its start and end
([Lost in the Middle](https://arxiv.org/abs/2307.03172), 2023).

A bigger k does raise **recall at k**, the share of test questions whose right chunk makes the
top k. Anthropic's [contextual retrieval](https://www.anthropic.com/news/contextual-retrieval)
tests found 20 chunks beat 5 and 10 for their setup, adding that "more information can be
distracting for models so there's a limit to this". Measure recall at k and answer quality
together, and keep the smallest k beyond which answers stop improving.

## Common misconceptions

- **"Hybrid means averaging the two scores."** The scales differ, so the average is decided by
  whichever has bigger numbers on that question. Hybrid search merges ranks, or rescales scores
  and weights them with a weight tuned on your own data.
- **"BM25 is obsolete now that embeddings exist."** It is fast, needs no model, says why it
  matched, and catches what embeddings fumble: identifiers, rare and new words. In 2024
  Anthropic added BM25 to an already improved embedding search and cut failed retrievals from
  3.7% to 2.9%.
- **"A larger k is free."** The candidate pool nearly is; k is not. Every extra chunk costs
  tokens, latency and attention on every question.
- **"Keyword search is just grep."** It ranks rather than filters, and matches whole words, not
  substrings: `E104` does not find `E1042`.

## Check yourself

1. After stop words, a question is `upload`, `limit`, `E1042`. Which word adds most to a
   matching document's BM25 score?

   <details><summary>Answer</summary>

   Usually `E1042`: an error code appears on few pages, and IDF rises as fewer documents
   contain a word. "upload" appears on many pages, so a match on it says little.

   </details>

2. Two documents of average length mention "upload" once and five times. Does the second score
   five times as much for that word?

   <details><summary>Answer</summary>

   No. With the usual settings, one occurrence gives a multiplier of 1.0 and five give about
   1.77; no number of repeats reaches 2.2.

   </details>

3. Keyword search returns `[P, Q]`, embedding search `[Q, R, P]`. Fuse them with RRF, k = 60.

   <details><summary>Answer</summary>

   P: 1/61 + 1/63 = 0.03227. Q: 1/62 + 1/61 = 0.03252. R: 1/62 = 0.01613. Order: Q, P, R.

   </details>

4. A teammate proposes `final = 0.5 * cosine + 0.5 * bm25`. What goes wrong?

   <details><summary>Answer</summary>

   Cosine differs by hundredths between candidates; BM25 has no fixed range and grows with
   longer questions, so the BM25 term mostly decides alone. Use RRF, or rescale both and tune
   the weight on questions with known answers.

   </details>

5. A hit shows `rrf=0.0164 (dense#- sparse#1)`. What happened, and can it rank above a hit
   with `(dense#15 sparse#18)`?

   <details><summary>Answer</summary>

   Only keyword search found it, first (1/61 = 0.0164), often a sign of a rare term or exact
   name. It cannot outrank the other hit, which scores 1/75 + 1/78 = 0.0262.

   </details>

6. You raise top k from 5 to 20. What improves, what does it cost, how do you decide?

   <details><summary>Answer</summary>

   Recall at k improves. The cost is four times the retrieved context on every question, more
   latency and more distraction. Measure recall and answer quality on test questions; keep the
   smallest k past which answers stop improving.

   </details>

## Go deeper

- [Practical BM25, part 2](https://www.elastic.co/blog/practical-bm25-part-2-the-bm25-algorithm-and-its-variables),
  Shane Connelly, Elastic, 2018. Each part of BM25 explained with examples; the next read on
  BM25.
- [What AI Engineers Should Know about Search](https://softwaredoug.com/blog/2024/06/25/what-ai-engineers-need-to-know-search),
  Doug Turnbull, 2024. Short lessons from a search veteran for engineers new to search.
- [The RRF paper](https://cormack.uwaterloo.ca/cormacksigir09-rrf.pdf), Cormack, Clarke and
  Büttcher, 2009. Two pages; the first has the formula and the choice of k = 60.
- [Hybrid retrieval in the Elastic Stack](https://www.elastic.co/search-labs/blog/improving-information-retrieval-elastic-stack-hybrid),
  Herreros and Veasey, 2023. RRF against tuned weighted sums across datasets, with numbers.
- [Hybrid Search Explained](https://weaviate.io/blog/hybrid-search-explained), Weaviate, 2025.
  Sparse and dense vectors, and rank versus score fusion, as a database exposes them.
- [Introducing Contextual Retrieval](https://www.anthropic.com/news/contextual-retrieval),
  Anthropic, 2024. Embeddings, BM25, fusion and reranking in one RAG pipeline, measured step by
  step.
- [An Analysis of Fusion Functions for Hybrid Retrieval](https://arxiv.org/abs/2210.11934),
  Bruch, Gai and Ingber, 2023. The research case for tuned weighted sums over RRF.
- [The Probabilistic Relevance Framework: BM25 and Beyond](https://www.staff.city.ac.uk/~sbrp622/papers/foundations_bm25_review.pdf),
  Robertson and Zaragoza, 2009. The theory from one of BM25's authors; heavy on probability.

## Try it here

- With the index built (`./slop ingest`), run `./slop search` with an exact name from the
  docs, such as a function or setting, then with a question in your own words. Compare `dense#`
  and `sparse#`, recompute a few `rrf=` scores, and try `-k 10`
  ([reference](../cli.md#slop-search)).
- [RAG and vector databases](../field-guide/rag-and-vector-databases.md) in the field guide
  shows how the course's retriever puts the two searches and the fusion together.
- [Lab 01](../labs/01-tune-chunking-and-recall.md) measures recall at k,
  [lab 02](../labs/02-cross-encoder-reranker.md) adds a reranker over the fused candidates, and
  [lab 59](../labs/59-multi-vector-and-learned-sparse-retrieval.md) tries learned sparse
  retrieval.
- The keyword snippet runs with plain `python3`; the rest need Ollama and the embedding model
  (`make models`) and run from the checkout with `uv run python`.
