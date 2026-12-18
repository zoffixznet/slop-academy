# Solution 13: staleness decided by chunk ids the index never had

## Diagnosis path

1. **Find the flag.** The note prints when `Explanation.stale` is true. `explain()` in
   `src/slop_academy/explain.py` sets it from
   `len(rt.store.get_chunks([c.id for c in picked])) < len(picked)`: stale when any target
   chunk is missing from the index.
2. **Ask the index.** `./slop search "class CorpusError" -s repo` never returns a chunk
   headed `CorpusError`. `class CorpusError(SlopError):` plus
   `exit_code = 5` is under `MIN_CHUNK_CHARS` (60), and `chunk_python()` in
   `src/slop_academy/corpus/chunk.py` drops pieces that short at ingest. For such a target,
   `select_target()` builds a chunk on the fly with `_tiny_chunk()`, whose id the index has
   never held, so the check reports it as changed every time.
3. **Read the failing tests' names.** `test_a_short_definition_in_an_unchanged_file_is_not_stale`
   and `test_a_file_with_nothing_long_enough_to_index_is_never_stale` describe the report almost
   word for word.

With history, `git log -p -S _indexed_hash -- src/slop_academy/explain.py` shows the helper
that was removed and the docstring that explained why it existed.

## Root cause

Presence of a chunk id was used as a proxy for "this file is unchanged since the last ingest".
Chunk ids hash the text, so a changed definition does get a new id, which is why the edited-file
case still works. But the proxy also has false positives: anything ingest never stores
(definitions under the minimum size, files with nothing long enough to index) is missing for a
reason that has nothing to do with change. The replaced code asked the right question: what
hash does the index hold for this file?

## Fix

Compare the file's hash with the `doc_hash` stored on its chunks, and treat a file with nothing
indexable as never stale:

```python
def _indexed_hash(rt: Runtime, doc: Document) -> str | None:
    flt = models.Filter(
        must=[
            models.FieldCondition(key="source", match=models.MatchValue(value=doc.source)),
            models.FieldCondition(key="path", match=models.MatchValue(value=doc.path)),
        ]
    )
    return next((p.get("doc_hash") for p in rt.store.iter_payloads(["doc_hash"], flt)), None)


stale = bool(chunks) and _indexed_hash(rt, doc) != doc.hash
```

The scroll stops at the first payload, so it costs about as much as the lookup by id it
replaced.

## What the suite said

Both checks failed with the change. The positive test,
`test_edited_file_is_explained_as_it_is_now_and_flagged_stale`, kept passing, because an
edited definition really does get a new id: a staleness check needs tests for both answers,
and here only the "not stale" ones could tell the two implementations apart.

## Takeaways

- A proxy signal is right only where its absence and the real condition coincide; list the
  other reasons it can be absent.
- When an optimization deletes a helper, read the helper's docstring first. This one said why
  the cheaper check was wrong.
