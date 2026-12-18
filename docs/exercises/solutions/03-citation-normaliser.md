# Solution 03: the citation normaliser removed words, including "not"

## Diagnosis path

1. **Reproduce at the smallest level.** The check behind every citation is `quote_in_chunk()`
   in `src/slop_academy/citations.py`: normalise both strings, then test for a substring.
   `quote_in_chunk("the checkpointer is shared", "The checkpointer is not shared.")` returns
   `True`.
2. **Look at the normalised text.** `normalise_text("The checkpointer is not shared.")` returns
   `checkpointer shared.`, and the quote normalises to `checkpointer shared` as well. A
   `_FILLER` pattern strips short function words (`a`, `the`, `is`, `to`, ...) and its list
   includes `not` and `no`.
3. **Read the reason.** The comment says the words were dropped so that near-verbatim quotes
   match instead of costing a retry. That explains the dashboard: fewer quotes were rejected,
   so fewer retries, and the citation-validity rate went up. The check got more lenient, and the
   metric that measures the check reported the leniency as an improvement.
4. **Confirm in an eval.** With the defect, expect `./slop eval diff` against the reference to show
   fewer retries and fewer `citations` warnings without a matching rise in faithfulness: more
   quotes are accepted, but the judge reads the actual excerpts and is not fooled by them.

## Root cause

Normalisation for a verbatim check may only remove differences that cannot change meaning:
case, whitespace, typographic quotes and dashes, markdown syntax around the same words.
Removing words turns "is this span in the chunk?" into "are these content words in the chunk,
in this order?", and removing negations turns it into a check that accepts the opposite claim.

## Fix

Delete `_FILLER` and its substitution; `normalise_text` goes back to case, whitespace,
quotes, dashes and markdown only.

If near-miss quotes really cost too many retries, deal with that without loosening acceptance:

- put the closest matching span from the chunk into the retry message (a fuzzy match used to
  *suggest*, never to *accept*), so the retry copies the right text;
- or accept the citation but drop the quote with a warning, which
  `check_citations` in `src/slop_academy/guardrails/checks.py` already does for bad quotes at
  the output guard.

## Why the suite missed it (partly)

`test_normalise_text` failed, but only because `the` disappeared from its expected output. A
fix that "updates the expected string" makes it pass and leaves the hole open, which is how
this kind of change gets merged. The regression test,
`test_a_quote_that_changes_the_meaning_is_rejected` in `tests/test_invariants.py`, states the
property instead of an exact output: a quote that drops a negation, or changes a verb, must be
rejected.

## Takeaways

- A metric that measures a check gets better when the check gets weaker. When a quality metric
  jumps without a model or prompt change, suspect the measuring code first.
- Test validators with adversarial near-misses (negations, swapped numbers), not only with the
  happy path and obvious garbage.
