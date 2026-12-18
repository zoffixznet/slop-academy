# Exercise 13: slop explain says a file changed when it did not

## The report

> I re-ingested the repo source and ran `./slop explain src/slop_academy/errors.py:CorpusError`.
> The explanation is fine, but it ends with "note: src/slop_academy/errors.py changed since the
> last ingest". I have not touched that file. `./slop explain src/slop_academy/errors.py:SlopError`,
> same file, has no note. Same pattern in `tracing.py`: `enabled` gets the note,
> `configure_tracing` does not. Re-ingesting again changes nothing.

## Reproduce

```bash
git switch -c hunt-13
git apply scripts/exercises/13-explain-staleness.patch
git commit -qam "Exercise 13"
```

With the chat model and an index that has the repo source:

```bash
./slop ingest -s repo
./slop explain src/slop_academy/errors.py:CorpusError
./slop explain src/slop_academy/errors.py:SlopError
./slop explain --json src/slop_academy/tracing.py:enabled
```

Offline check (fails until fixed):

```bash
uv run pytest -q tests/test_explain.py::test_a_short_definition_in_an_unchanged_file_is_not_stale tests/test_explain.py::test_a_file_with_nothing_long_enough_to_index_is_never_stale
```

## Hints

<details><summary>Hint 1</summary>

The note is the `stale` field of the explanation. Find what sets it, then ask the index what it
holds for `CorpusError`: `./slop search "class CorpusError" -s repo`.

</details>

<details><summary>Hint 2</summary>

What does ingest do with a piece of code shorter than the chunker's minimum?

</details>

## Done when

- the offline check and `make test` pass;
- after a fresh ingest none of the commands above prints the note, and editing `errors.py`
  makes all of them print it;
- you can say why `test_edited_file_is_explained_as_it_is_now_and_flagged_stale` kept passing.
