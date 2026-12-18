# Exercise 01: exact-name searches stopped finding the page

## The report

> Since I pulled this morning, searches for exact API names come back with loosely related pages.
> `./slop search "interrupt_before"` used to lead with the LangGraph page that documents it; now the
> top results are general pages about human-in-the-loop, and answers about specific parameters
> got vaguer. Questions phrased in plain words still look fine. Nothing errors and there are no
> warnings.

## Reproduce

```bash
git switch -c hunt-01
git apply scripts/exercises/01-hybrid-search-sparse-half.patch
git commit -qam "Exercise 01"
```

With the embedding model available (no chat model needed):

```bash
./slop search -k 10 "interrupt_before"
./slop search -k 10 "ToolOutput NativeOutput PromptedOutput"
./slop eval run --retrieval-only -d golden-hard -x hunt-01
./slop eval diff hunt-ref-run-name hunt-01-run-name  # names from `./slop eval list`
```

Take the `hunt-ref` run on the clean checkout first (see the [README](README.md#record-a-reference-first)).

Offline check (fails until fixed):

```bash
uv run pytest -q tests/test_invariants.py::test_hybrid_search_fuses_dense_and_sparse_rankings
```

## Hints

<details><summary>Hint 1</summary>

`./slop search` prints more than the ranking: every hit carries the rank it had in each of the
lists that were fused. Compare a few queries with what you would expect from a hybrid search.

</details>

<details><summary>Hint 2</summary>

Warnings are not the only thing logged. `./slop --debug search ...` shows every record each stage
writes, and the log file under the data dir keeps them too.

</details>

<details><summary>Hint 3</summary>

Code that "degrades gracefully" can degrade on every single call. Check the arguments of the
call it guards against the signature of the function it calls.

</details>

## Done when

- the offline check and `make test` pass;
- `./slop search` shows sparse ranks again and the retrieval-only eval is back at the reference;
- you can say why `test_retrieval_finds_relevant_fixture_chunk` kept passing.
