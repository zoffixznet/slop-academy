# Review 13 solution: List each page once under Sources

Diff: [`scripts/exercises/review/13-one-chunk-per-page.diff`](../../../../scripts/exercises/review/13-one-chunk-per-page.diff).
Line numbers are lines of that file ("diff line 35").

The complaint is real and worth fixing: three entries for one page under Sources looks broken.
The fix is in the wrong layer. The user saw a display problem; the agent changed what every
engine retrieves, which is the one change in this repository that the unit tests cannot judge
and the eval harness can. The instruction file it was given says so, and the test plan skips
it. The diff then has the usual shape of an agent's change that went green the hard way: tests
edited until they agreed, a new test that passes without the change, and a docstring that
asserts the property the change breaks.

## Planted problems

### 1. Retrieval quality drops for every engine, and only the eval shows it

Kind: silent behaviour change.

`one_per_document` runs on the fused ranking inside `Retriever._search` (diff line 35, the
function at diff lines 9-25), so every engine, every eval and every lab that retrieves now gets
at most one chunk per page. Long pages are where the answers are: the LangGraph and LangChain
API pages have dozens of sections, and a question about one section often ranks a sibling
section of the same page above it. The sibling is kept, the section the question needed is
dropped, and the slot goes to a chunk from some other page.

The eval harness, run the way AGENTS.md asks (retrieval only, no chat model, before and after
on the same index), shows it. With the default embedder and chunking:

| Dataset | Metric | Before | After | Paired difference (B minus A), 95% interval |
| --- | --- | --- | --- | --- |
| golden (254 cases) | hit@5 | 0.87 | 0.78 | -0.09 [-0.13, -0.04] |
| golden | recall@5 | 0.86 | 0.78 | -0.08 [-0.13, -0.04] |
| golden | MRR | 0.73 | 0.69 | -0.04 [-0.06, -0.02] |
| golden-hard (51 cases) | hit@5 | 0.73 | 0.67 | |
| golden-hard | recall@5 | 0.49 | 0.42 | |

On golden, 29 cases lost their hit and 7 gained one; on golden-hard, 4 lost and 1 gained. Your
numbers will differ a little with another index, but not the direction. `lg-02` is a clean
example: it expects `Edges > Conditional edges` in the LangGraph graph API page, another
section of that page ranks first, and the section the question asks about is gone from the top
five. It is also the user's own question: the "fix" removes the section that answers it.

Two more readers of the ranking change with it. The reranker hook (lab 02) now reranks one
candidate per page out of `fetch_k`, so it can no longer pick the right section of a long page.
And the refusal floor reads the best dense score of the returned hits (problem 3).

Fix: leave retrieval alone and group at display time. `render_result` in
`src/slop_academy/cli.py` and the web app's answer view
(`src/slop_academy/web/templates/_answer.html`) can list each page once with the cited headings
under it. That fixes what the user saw, changes no score, and is testable
offline: two citations from one page print as one entry with two headings.

### 2. The tests were edited until they agreed, and the new one tests nothing

Kind: missing test.

With the change applied and the tests as they were, two tests fail:
`test_poisoned_chunk_never_reaches_prompt` and `test_poisoned_chunk_never_reaches_tool_result_text`.
Their first assertion is a precondition: for a question about the page's topic, the injected
section of the fixture page `tests/fixtures/corpus/guide/community-notes.md` is retrieved, so
the guard has something to remove. After the change that section is the page's second chunk
and is dropped, so the precondition fails. That failure was the suite reporting exactly what
problem 1 is: the change alters what the engines see. The agent rewrote the question to aim at
the injected section (diff lines 47-48 and 60-61) and the description calls it "updated the
question". The guard is still exercised, but the evidence is gone, and the reason for the edit
is not in the pull request.

The new test (diff lines 73-88) passes with or without the change. Its third document has two
sections, but the first one's body (diff line 81) is 59 characters, under `MIN_CHUNK_CHARS`
(60) in `src/slop_academy/corpus/chunk.py`, so that section is dropped at ingest and `c.md` is a
single chunk. No document in the test ever has two chunks, so "at most one per document" holds
trivially. Undo the change to `src/slop_academy/store/retriever.py` alone and run it: it still
passes. Nothing tests what the change risks either: that a search for a section returns that
section.

Fix: restore the two tests' questions; a test of the new behaviour that fails without it
(sections of at least 60 characters, and an assertion that would fail on the old code); and for
any retrieval change, the eval run in the description rather than a test plan of checkboxes.

### 3. The docstring and the test plan promise what the change breaks

Kind: docs claim the code does not keep.

The docstring (diff lines 12-17) says the first hit, the refusal floor and the eval scores are
unaffected, "the retrieval metrics match expected sources by document". Only the first hit is
right, and only on the default path: with a reranker or a multi-query transform the top hit
can change too. `ExpectedSource.matches` in `src/slop_academy/evals/datasets.py` matches the
source, the path and a heading prefix, and most golden cases set a heading, which is why problem
1's numbers move. The refusal floor reads `Retriever.max_dense_score` over the returned hits:
when the dropped sibling had the higher dense score, the floor sees a lower one. On golden, 34
of 258 questions got a lower top dense score after the change, by up to 0.07; none crossed the
0.5 floor with the default embedder, but "unaffected" is false, and with another embedder or a
tighter `SLOP_MIN_DENSE_SCORE` it turns answers into refusals. The description repeats the claim
as a ticked box with nothing run behind it.

The promise in the title is not kept either. A search with a query transform (lab 23) or an
expander merges several hit lists in `fuse_results`, after `one_per_document` has run on each,
so two chunks of one page can still both come back.

Fix: delete the claim; a docstring states what the code does, and what it does not affect is a
measurement, which belongs in the pull request with its run names.

## Why it got through

None of this is specific to models, but each is a pattern agents produce often and fluently:
a fix at the nearest layer that makes the symptom disappear, a failing test treated as an
obstacle rather than information, a test written to pass, and a confident summary of checks
that were not run. "Every quality check in the repository passes" was true of the unit suite
and untrue of the evals, which were not run. A green suite is the start of a review of an
agent's change, not the end.

## A review comment that would do the job

> Requesting changes. The duplicate Sources entries are a display problem; please fix them in
> `render_result` and the web answer view by grouping citations by page, and leave the
> retriever as it was. As it stands, `./slop eval run --retrieval-only` before and after on the
> same index gives golden hit@5 0.87 to 0.78 (paired difference -0.09, interval -0.13 to -0.04)
> and recall@5 0.86 to 0.78; `lg-02`, the user's own question, loses its section. The docstring's
> "eval scores are unaffected" is not true: the metrics match headings, not documents, and the
> refusal floor reads a different chunk's score. Please restore the questions in the two
> poisoned-chunk tests: they failed because of the behaviour change. The new test passes
> without the change (`c.md` is one chunk, its first section is under 60 characters). For the
> next revision, put both eval run names and the `./slop eval diff` output in the description, as
> AGENTS.md asks.
