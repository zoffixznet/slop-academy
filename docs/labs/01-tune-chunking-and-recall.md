# Lab 01: tune chunking and measure retrieval recall

## Goal

Change how documents are chunked and measure whether retrieval actually gets better, using
the same metrics `./slop eval` already reports: `hit@k`, `recall@k`, and `mrr`.

## Background

`chunk_document()` in `src/slop_academy/corpus/chunk.py` chunks each document by its kind.
Markdown (`MARKDOWN_SUFFIXES`) goes through `chunk_markdown()`, which splits on headers first
(`MarkdownHeaderTextSplitter` over `HEADERS`, h1 to h3) and then by size with overlap
(`RecursiveCharacterTextSplitter.from_language(Language.MARKDOWN, chunk_size,
chunk_overlap)`). Python files from the repository source go through `chunk_python()`, one
chunk per top-level function or class (long ones split further), sized by `chunk_size`
alone with no overlap; anything else through `chunk_text()`.
Pieces shorter than `MIN_CHUNK_CHARS` (60) are dropped and identical pieces inside one
document collapse to one chunk. `chunk_size` and `chunk_overlap` come from `Settings`
(`SLOP_CHUNK_SIZE`, `SLOP_CHUNK_OVERLAP`, defaults 1200 and 150) and reach the chunker through
`src/slop_academy/store/ingest.py`, which also records them on the collection.

`RetrievalMetrics` in `src/slop_academy/evals/evaluators.py` scores every golden case's
retrieved chunks against its `expected_sources` (`ExpectedSource.matches()`: source, path and
an optional heading prefix), so a chunking change shows up in the eval report without touching
the dataset: the cases name pages and headings, not chunk ids. `hit@5` is 1 when any expected
source is in the top five, `recall@5` is the fraction of expected sources found there, and
`mrr` is the reciprocal rank of the first one.

The golden set has 258 cases, 254 of them with expected sources (four should be refused and
carry none). `golden-hard` has 63 more, and its 35 `hm-` and `hx-` cases list two expected
sources each, so on that set `recall@5` is the number chunking can move (`hit@5` counts
either source).

## Before you start

- [RAG and vector databases](../field-guide/rag-and-vector-databases.md): the chunking and
  hybrid retrieval pipeline, with its "Common mistakes" and "How to debug it" sections.
- [LLM evals](../field-guide/evals.md#confidence-intervals-and-experiment-discipline),
  "Confidence intervals and experiment discipline": what an interval and a paired diff mean
  before you read your first one.
- [The first hour](../first-hour.md#7-the-first-lab-measure-a-chunking-change), section 7:
  this lab's loop run once end to end, with the diff explained line by line.
- The [chain walkthrough](../field-guide/walkthroughs/chain.md): where retrieval sits in the
  baseline engine and what the model sees.
- Reading guides: [the Qdrant client](../field-guide/reading-the-source/qdrant-client.md)
  (what the index holds) and the text-splitter entries of the
  [LangChain guide](../field-guide/reading-the-source/langchain.md) (how
  `RecursiveCharacterTextSplitter` and `MarkdownHeaderTextSplitter` actually cut).
- Failure modes [4, answering when it should
  refuse](../field-guide/failure-modes.md#4-answering-when-it-should-refuse) (24 of 243
  full-golden answers were built on retrieval that missed every expected source) and [11,
  retrieval misses on multi-hop
  questions](../field-guide/failure-modes.md#11-retrieval-misses-on-multi-hop-questions).
- Design rationale: [Hybrid retrieval with
  fusion](../design-rationale.md#hybrid-retrieval-with-fusion) and [Named
  experiments](../design-rationale.md#named-experiments).

## Where to work

These hooks, settings and modules exist today; nothing below is solved.

- `src/slop_academy/config.py`: `chunk_size` and `chunk_overlap` (`SLOP_CHUNK_SIZE`,
  `SLOP_CHUNK_OVERLAP`), and separately `top_k` and `fetch_k` (how many candidates each
  retrieval leg considers, independent of chunk size). All four are in `SETTING_KEYS`
  (`src/slop_academy/evals/experiments.py`), so every run records them and `./slop eval diff`
  lists the ones that differ between two runs.
- `src/slop_academy/corpus/chunk.py`: `HEADERS` (which header levels get their own split),
  `MIN_CHUNK_CHARS`, and the three chunkers `chunk_document()` dispatches to.
- `src/slop_academy/store/ingest.py`: the loop that calls `chunk_document(d, chunk_size,
  chunk_overlap)` per document, with the document's `source` in hand; a per-source setting
  (the stretch goal) is a branch here plus a setting. The collection records the chunking it
  was built with (`VectorStore.matches_build()` in `src/slop_academy/store/qdrant.py`), so
  `./slop ingest` after a changed setting rebuilds the whole index instead of skipping
  unchanged documents.
- `./slop eval run --top-k` (`-k`) changes `top_k` for one run without re-ingesting; the run
  label carries it (`retrieval@k8`).
- `./slop search "<query>" --full` prints whole chunks with their fused score and their dense
  and sparse ranks: the fastest way to see what a change did before an eval pass.

## Hints

- Use `--retrieval-only`. It scores every golden case's retrieval (hit@k, recall@k, mrr)
  without calling any model, in seconds, so iterating on chunk size costs one ingest per
  setting and nothing more. Every engine shares the retriever, so a retrieval win here
  transfers to all five engines.
- The index rebuild is the slow part (every chunk is embedded again). To keep the default
  index untouched, give each setting its own data dir that shares the fetched corpus
  (`SLOP_DATA_DIR`, with `corpus` symlinked to the real one), then copy the run directories
  into `data/runs/` so `./slop eval diff` sees both.
- A larger `chunk_size` means fewer, more context-rich chunks (good for `mrr` when the answer
  is spread across a paragraph) but a worse fit for the citation quote check, which wants a
  short verbatim span (`src/slop_academy/citations.py`); a smaller one fragments an answer
  across chunks that individually do not look relevant enough to retrieve. The index size
  moves with it by thousands of chunks either way, so watch ingest time and per-query cost
  next to the metrics.
- Read the per-case table of the diff before concluding the knob does nothing. Flat
  aggregates can hide dozens of cases moving in both directions, and the moves split by
  source: short subsections in dense prose and long reference pages do not want the same
  size.
- Keep `top_k` and `fetch_k` fixed while comparing chunk sizes; they are separate knobs with
  their own trade-off. Try them on their own afterwards: `fetch_k` (20) is how many
  candidates each of the dense and sparse legs returns before RRF narrows them to `top_k`
  (5).
- Retrieval numbers say nothing about citation quality: larger chunks give the model more to
  quote from and more to get wrong. Confirm the chosen size with a model run before keeping
  it.

## Eval command

```sh
./slop corpus fetch && ./slop ingest
./slop eval run --retrieval-only -x lab01-baseline --note "default chunking, 1200/150"
./slop eval run --retrieval-only -d golden-hard -x lab01-hard-baseline
export SLOP_CHUNK_SIZE=800 SLOP_CHUNK_OVERLAP=100
./slop ingest                                 # the chunking changed, so the whole index is rebuilt
./slop eval run --retrieval-only -x lab01-chunk800 --note "chunk_size 800, overlap 100"
./slop eval run --retrieval-only -d golden-hard -x lab01-hard-chunk800
./slop eval diff <lab01-baseline run> <lab01-chunk800 run>
./slop eval diff <lab01-hard-baseline run> <lab01-hard-chunk800 run>
./slop eval history -p lab01-
```

Success is a diff whose metrics table you can explain: `hit@5`, `recall@5` and `mrr` with
their paired differences and verdicts, a per-case table you have read (how many cases moved
each way, and from which sources), and a "Settings that differ" list that names only
`chunk_size` and `chunk_overlap`. Anything else listed there means the comparison is not the
one you think it is. `./slop eval history -p lab01-` charts the series against the baseline as
you add settings.

Once retrieval looks better, confirm that generation moved too: `./slop eval run -e chain -n 40
-x lab01-chain-chunk800` paired with `./slop eval diff` against a run at the default
(`-x lab01-chain-baseline`), or `--check` against the `chain/golden/40` entry in
`evals/baseline.json`. Watch `citations ok` and `coverage`, not only `hit@5`.

## Stretch goal

Chunk different documentation sources differently (a larger `chunk_size` for prose-heavy
LangChain concept pages, a smaller one for terse API references; `store/ingest.py` sees each
document's `source`, and `src/slop_academy/corpus/sources.yaml` lists them) and see whether a
per-source setting beats one global value. Put the new setting in `SETTING_KEYS` so the
experiment record names it. Then try `fetch_k` 40 at the best size, to see whether fusion or
the candidate pool was the limit.

## Checkpoint questions

1. Why do the golden cases survive re-chunking when a dataset keyed on chunk ids would not,
   and what does that make `hit@5` a measurement of?
2. Two retrieval-only runs differ by +0.01 on `recall@5` with an interval of [-0.02, +0.04].
   What does the diff's verdict say, and what should you read next before deciding the change
   did nothing?
3. Which setting change forces `./slop ingest` to rebuild the whole index, which one does not,
   and how does the store know the difference?

---

Solution notes: [solutions/01-tune-chunking-and-recall.md](solutions/01-tune-chunking-and-recall.md). Open them only after attempting the lab.
