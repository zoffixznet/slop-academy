# Lab 01 solution notes: chunk size and retrieval recall

Open this only after attempting [the lab](../01-tune-chunking-and-recall.md).

## Approach

The question is empirical, so the solution is a procedure rather than code: index the same
corpus at three chunk sizes, score retrieval on the full golden set with no model calls, and
read the paired differences. `./slop eval run --retrieval-only` takes seconds per setting
because only the query embeddings and the sparse encoding run; the index build is the slow
part (every chunk is embedded again).

Settings compared, with the overlap scaled to about an eighth of the size:

| name | `SLOP_CHUNK_SIZE` | `SLOP_CHUNK_OVERLAP` |
|---|---|---|
| chunk600 | 600 | 75 |
| chunk1200 (the default) | 1200 | 150 |
| chunk2000 | 2000 | 250 |

In place, the loop is:

```sh
export SLOP_CHUNK_SIZE=600 SLOP_CHUNK_OVERLAP=75
./slop ingest                                 # the collection records its chunking; a change rebuilds it
./slop eval run --retrieval-only -x lab01-chunk600 --note "chunk_size=600 overlap=75"
# ... the same for 1200/150 and 2000/250, then
./slop eval list
./slop eval diff <chunk1200 run> <chunk600 run>
./slop eval diff <chunk1200 run> <chunk2000 run>
```

To keep the default index untouched, give each setting its own data dir that shares the
fetched corpus (`SLOP_DATA_DIR=./data-chunk600`, with `corpus` symlinked to the real one) and
copy the run directories into `data/runs/` afterwards so `./slop eval diff` sees both. That is
what the measurement below did.

## Measurement

Three retrieval-only runs over the full golden set (254 cases with expected sources; the four
refusal cases have none), top-k 5, fetch-k 20, the default embedding model, recorded as the
experiments `lab01-chunk600`, `lab01-chunk1200` and `lab01-chunk2000`. The index size is the
first thing that changes:

| setting | chunks in the index | hit@5 | recall@5 | MRR |
|---|---|---|---|---|
| chunk600 | 10401 | 0.88 [0.84, 0.92] | 0.87 [0.83, 0.91] | 0.73 [0.69, 0.78] |
| chunk1200 (default) | 6038 | 0.88 [0.84, 0.92] | 0.88 [0.84, 0.91] | 0.73 [0.69, 0.78] |
| chunk2000 | 4565 | 0.89 [0.85, 0.93] | 0.88 [0.84, 0.92] | 0.72 [0.68, 0.77] |

Paired against the default (`./slop eval diff <chunk1200 run> <other run>`, B minus A):

| metric | chunk600 | chunk2000 |
|---|---|---|
| hit@5 | +0.00 [-0.03, +0.03], no detectable difference | +0.01 [-0.02, +0.04], no detectable difference |
| recall@5 | -0.00 [-0.03, +0.03], no detectable difference | +0.01 [-0.02, +0.04], no detectable difference |
| MRR | -0.00 [-0.03, +0.03], no detectable difference | -0.01 [-0.04, +0.02], no detectable difference |

The aggregates are flat, and the per-case table of the diff says why that is not the whole
story: against the default, 81 cases moved by 0.25 or more at chunk600 (40 up, 41 down) and
67 at chunk2000 (33 up, 34 down). Chunk size reshuffles which pages win, case by case, in
roughly equal numbers each way. On this corpus and this golden set, the default is as good
as either neighbour; what the knob changes is the index size (10401 chunks against 4565) and
therefore ingest time and per-query cost, with no retrieval quality to buy at either end.

Read the per-case moves before concluding the knob does nothing. Most of them are MRR rank
shifts (52 of the 81 at chunk600), not hits appearing or vanishing, and they split by source:
at chunk600 the field-guide cases gain (15 up, 2 down) while the ADK and PydanticAI cases lose
(4 up against 10 down, and 3 against 8); at chunk2000 the PydanticAI cases gain (10 up, 6
down) and the field-guide cases lose (6 up, 9 down). Short subsections in dense prose want
smaller chunks; the longer reference pages want bigger ones. That is the per-source chunk
size the lab's stretch goal describes, and it is the only version of this change likely to
show a paired gain over the whole set.

## Gotchas

- `VectorStore.matches_build()` compares the chunking settings the collection was built with
  against the current ones, so `./slop ingest` after a change rebuilds everything rather than
  skipping "unchanged" documents whose chunks would otherwise be stale. Budget a full re-embed
  per setting.
- The golden cases name a page and a heading, not a chunk, so the metrics survive re-chunking;
  what changes is how many chunks of the right page compete for the `top_k` slots.
- `--retrieval-only` scores the first retriever call only, and every engine shares it, so a
  retrieval win here transfers to all five engines. It says nothing about citation quality:
  larger chunks give the model more to quote from but also more to get wrong, which only a run
  with the model shows (`./slop eval run -e chain -n 40` at the chosen size).
- Keep `top_k` and `fetch_k` fixed while comparing chunk sizes; they are separate knobs with
  their own trade-off (the lab's stretch goal).

## What to try next

- A per-source chunk size (prose-heavy LangChain concept pages versus terse API references),
  since the three sources behave differently in the per-case table of the diff.
- `fetch_k` 40 at the best size, to see whether fusion or the candidate pool was the limit.
- The reranker from lab 02 on top of the best size; the two improvements may not add up.

## Changelog

- 2026-10-22: corrected the chunk1200 recall@5 and MRR intervals to what the `lab01-chunk1200`
  run records ([0.84, 0.91] and [0.69, 0.78]), and named the three experiments the table comes
  from.
- 2026-10-22: the separate data dir example uses a path relative to the checkout.
- 2026-10-22: the runs predate the golden set's second pass (`fg-16`'s expected source
  changed; see `docs/evals/dataset-changelog.md`), so a re-run against the current file can
  differ on that one case.
