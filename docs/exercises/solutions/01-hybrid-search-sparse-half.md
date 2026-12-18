# Solution 01: the sparse half of hybrid search was silently dropped

## Diagnosis path

1. **Look at the ranks, not just the order.** `./slop search` prints `(dense#N sparse#M)` for
   every hit. With the defect every hit reads `sparse#-`, for every query, including queries
   that are nothing but an identifier. Hybrid retrieval is RRF over two lists (dense and BM25);
   one of the two is empty every time. That explains the report: dense embeddings are weak on
   exact identifiers, which is precisely what the keyword half is for.
2. **Ask the logs.** `./slop --debug search "interrupt_before"` prints a DEBUG record from
   `slop.retrieval`: `sparse search unavailable, using dense only: '<' not supported between
   instances of 'NoneType' and 'int'` (with a Qdrant server the error text differs, the record
   does not). The same line is in `logs/slop.log` under the data dir, once per search, but at
   DEBUG level among the routine records, and nothing at WARNING or above ever mentions it.
3. **Read the guarded call.** `Retriever._sparse_search` in `src/slop_academy/store/retriever.py`
   wraps the call in `try/except Exception` and returns `[]` on any error. The call is
   `self.store.sparse_search(vec, flt, self.fetch_k)`, while the signature is
   `sparse_search(vec, limit, flt=None)`: the filter lands in `limit` and the limit lands in
   `flt`. Qdrant rejects that on every call, and the `except` turns the rejection into an empty
   list.
4. **Confirm.** Call `rt.store.sparse_search(...)` directly with the arguments the retriever
   passes and watch it raise.

With history available, `git log -p src/slop_academy/store/retriever.py` (or `git bisect` with
the retrieval-only eval as the test) finds the change in minutes; the ranks in step 1 find it
without history.

## Root cause

Two defects stacked. An argument-order slip in a positional call, which on its own would have
crashed every search and been caught by every test, and a blanket `except Exception` added for
"resilience", which turned that crash into a silent, permanent downgrade to dense-only search.
The except also hid the failure from the trace: the retrieval span carries no sign that half
the search did not run.

## Fix

Call with keywords and let real failures surface:

```python
sparse_hits = self.store.sparse_search(
    self.sparse.encode_query(query), limit=self.fetch_k, flt=flt
)
```

Drop `_sparse_search` and its `except`. The failure it was meant to absorb (the BM25 model not
downloaded) is already handled where it belongs: `FastEmbedBM25` raises a one-line
`ConfigError` at startup (`test_sparse_model_load_failure_is_a_one_line_error`). If you do want a
dense-only fallback, catch the specific error, log it at warning level once, and record it on the
retrieval span (`tracing.set_attributes(span, sparse_error=...)`) so traces and eval reports
show the degraded mode.

## Why the suite missed it

The fixture corpus is small and the test dense encoder (`HashEmbedder`) is a hashed bag of
words, so dense search alone already behaves like keyword search and finds the right fixture
chunk. Outcome tests passed because, with these fakes, the sparse half was redundant. The
regression test, `test_hybrid_search_fuses_dense_and_sparse_rankings` in
`tests/test_invariants.py`, asserts on the mechanism instead: some hit must carry a sparse rank.

## Takeaways

- When a fake makes one path redundant, assert that the path ran, not only that the result
  looks right.
- A broad `except` around a call is a decision to accept every bug in that call as "unavailable".
  Log what you swallow at a level someone will see, and count it.
- Positional calls with several same-looking parameters (`limit`, `flt`) are worth keywords.
