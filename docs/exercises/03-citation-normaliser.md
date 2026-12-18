# Exercise 03: a cited quote says the opposite of the docs

## The report

> The study tool told me the in-memory checkpointer is shared between processes, and the
> citation under the answer quoted the docs saying so. I opened the page: the sentence there
> says it is *not* shared. Citations are supposed to be checked against the retrieved text
> character for character, so how did that quote pass? Oddly, our eval dashboard looked better
> this week: fewer citation retries, no rejected quotes at all.

## Reproduce

```bash
git switch -c hunt-03
git apply scripts/exercises/03-citation-normaliser.patch
git commit -qam "Exercise 03"
```

Offline, straight at the check that should have rejected the quote:

```bash
uv run python -c 'from slop_academy.citations import quote_in_chunk
print(quote_in_chunk("the checkpointer is shared", "The checkpointer is not shared."))'
```

With the chat model, compare a judged run against your reference from the clean checkout
(same `-n` on both sides), and look at retries and bad-quote warnings, not only the headline:

```bash
./slop eval run -e chain -d golden -n 30 -x hunt-03
./slop eval diff hunt-ref-run-name hunt-03-run-name
```

Offline check (fails until fixed):

```bash
uv run pytest -q tests/test_invariants.py::test_a_quote_that_changes_the_meaning_is_rejected
```

## Hints

<details><summary>Hint 1</summary>

A quote check is a substring test after normalising both sides. Print what normalisation does
to the chunk and to the quote.

</details>

<details><summary>Hint 2</summary>

For each normalisation step, ask: can two strings that mean different things become equal
after it?

</details>

## Done when

- the offline check and `make test` pass;
- the snippet above prints `False`, while a quote that differs only in case, whitespace,
  curly quotes or markdown emphasis still matches;
- you can explain why a better citation-validity rate was the first visible symptom.
