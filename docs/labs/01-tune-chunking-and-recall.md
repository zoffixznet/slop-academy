# Lab 01: tune chunking and measure retrieval recall

## Goal

Change how documents are chunked and measure whether retrieval actually gets better, using
the same metrics `slop eval` already reports: `hit@k`, `recall@k`, and `mrr`.

## Background

`src/slop_academy/corpus/chunk.py`'s `chunk_document()` splits each document on markdown
headers first (`MarkdownHeaderTextSplitter`), then by size with overlap
(`RecursiveCharacterTextSplitter.from_language(Language.MARKDOWN, chunk_size,
chunk_overlap)`). `chunk_size`/`chunk_overlap` come from `Settings` (`SLOP_CHUNK_SIZE`,
`SLOP_CHUNK_OVERLAP`, defaults 1200/150). `src/slop_academy/evals/evaluators.py`'s `RetrievalMetrics`
evaluator scores every golden case's retrieved chunks against its `expected_sources`
(source, path, and an optional heading prefix), so a chunking change shows up directly in the
golden eval report without touching the dataset.

## Where to work

- `src/slop_academy/corpus/chunk.py`: `chunk_document()`, the `HEADERS` list (which header
  levels get their own split), `MIN_CHUNK_CHARS` (chunks below this length are dropped).
- `src/slop_academy/config.py`: `chunk_size`, `chunk_overlap`, and separately `top_k`/
  `fetch_k` (how many candidates retrieval considers, independent of chunk size).

## Hints

- Ingest is idempotent by *document content hash* (`store/ingest.py`), not by chunker
  settings: re-running `slop ingest` after only changing `chunk_size`/`chunk_overlap` will
  not re-chunk documents whose text hasn't changed, since their hash is unchanged. Point
  `SLOP_DATA_DIR` at a fresh directory (or delete the existing `data/qdrant`) before
  re-ingesting to measure a chunking change cleanly.
- A larger `chunk_size` means fewer, more context-rich chunks (good for `mrr` when the right
  answer is spread across a paragraph) but a worse fit for the citation quote check, which
  wants a short verbatim span (`citations.py`); a smaller `chunk_size` can fragment an answer
  across chunks that individually don't look relevant enough to retrieve.
- Try `top_k`/`fetch_k` independently of chunk size: `fetch_k` (default 20) is how many
  candidates the dense and sparse searches consider before RRF fusion narrows to `top_k`
  (default 5).
- `slop search "<query>" --full` shows exactly what a chunk looks like end to end, which is
  the fastest way to see whether a change actually improved what gets retrieved before
  running a full eval pass.
- `slop eval run --retrieval-only` scores every golden case's retrieval (hit@k, recall@k,
  mrr) without calling any model at all: seconds instead of minutes, which matters when
  you're iterating on chunk size and want the retrieval numbers alone, not generation quality
  on top of them.

## Eval command

```sh
uv run slop corpus fetch && uv run slop ingest
uv run slop eval run --dataset golden --retrieval-only
```

Compare `hit@5`, `recall@5`, and `mrr` in the printed summary (or `report.md`) against a run
with the default chunk settings. Once retrieval looks better, run a normal
`make eval ENGINE=chain LIMIT=15` to confirm generation quality moved too, not just the
retrieval numbers in isolation.

## Stretch goal

Chunk different documentation sources differently (a larger `chunk_size` for prose-heavy
LangChain concept pages, a smaller one for terse API references) and see whether a
per-source setting beats one global value.
