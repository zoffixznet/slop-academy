# Review 02: Cache embeddings across requests

Diff: `scripts/exercises/review/02-query-embedding-cache.diff`
(`src/slop_academy/store/embeddings.py`, a new test file, `test_embed_cache.py`).

## The pull request

> **Cache embeddings across requests**
>
> Every engine in `./slop compare` embeds the same question again, so does every eval run over the
> same dataset, and the web app re-embeds a question each time you re-ask it from the history.
> One embedding call is cheap, but on a busy GPU they queue behind generation.
>
> This adds a process-wide cache in `OllamaEncoder`, keyed by the exact text sent to the model.
> It is module level on purpose: the web app builds a fresh runtime for every job, so a cache on
> the encoder instance would always start empty. Documents go through the same path, so
> re-ingesting content that did not change does not call the model again.
>
> With this, a five-engine `./slop compare` over 20 golden cases made about 20 query embedding
> calls instead of about 100.

## Check it out

```bash
git switch -c review-02
git apply --index scripts/exercises/review/02-query-embedding-cache.diff
git commit -qm "Review 02"
uv run pytest -q tests/test_embed_cache.py
```

The tests pass. Read the description, then the diff, then the code around it.

## Reviewer worksheet

Do a first pass on your own and note what you find. Then, if you want them, the prompts below
point at places to look (not at answers; not every one of them leads to a problem).

<details><summary>Prompts</summary>

1. What identifies an embedding? List everything that decides which vector comes back for a text, and compare that with the cache key.
2. How long does the cache live, and which processes live long enough for that to matter?
3. What did `embed_documents` do before, and how many requests does it make now for an ingest of a few thousand chunks?
4. Read `src/slop_academy/store/ingest.py`. Does the stated benefit for re-ingesting actually happen?
5. `Retriever` checks the vector size on its first search (`check_dim`). What does that check see once the cache is warm?
6. What would a test have to construct to catch a problem with the key?

</details>

Your findings:

| # | File and line | Blocking, should-fix or nit | What goes wrong, and for whom | Suggested fix |
| --- | --- | --- | --- | --- |
| 1 | | | | |
| 2 | | | | |
| 3 | | | | |
| 4 | | | | |

Then the verdict (approve, or request changes) and the summary comment you would post on the
pull request, in a short paragraph the author can act on.

The [solution note](solutions/02-query-embedding-cache.md) lists the planted problems. Open it
after you have written your review.