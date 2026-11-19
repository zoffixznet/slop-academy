# Error analysis: the two baselines, dev cases only

Runs: lab68-chain-baseline (20261119-191455-chain-capstone-golden) and lab68-lca-baseline
(20261119-192627-lc-agent-capstone-golden), golden set capstone-golden. Holdout cases
(`provenance.split: holdout`) were not read.

A case-run fails when `citations_valid` or `refusal_correct` is false, coverage is 0.5 or
less, or faithfulness is under 0.75. Each failure got a one-line note from reading the
answer, the retrieved excerpts and the judge's reasons, then a category.

A run record keeps the answer after the output guard, and the guard blanks a quote it cannot
find in its chunk. So the rejected quotes themselves were read from a rerun of the chain
engine on the 14 chain cases with the citation check logged (`scripts/lab68_capstone.py
quotes`). The quotes in a rerun are not the baseline's own, but 13 of the 14 failed again,
and the notes below are from those reruns.

## The sheet

| case | engine | fails | note | category |
|---|---|---|---|---|
| hw-01 | chain | citations | quote joins two sentences that are not adjacent | quote rejected |
| hw-05 | chain | citations | prose sentence followed by the code block under it, fence tag `pycon` skipped | quote rejected |
| hw-10 | chain | citations | "using `pip`:" joined to the shell line under it, fence tag `shell` skipped | quote rejected |
| hw-13 | chain | citations | prose, "...", then a line of the code block | quote rejected |
| hw-14 | chain | citations | prose plus the code block, line breaks written as `\n` escapes | quote rejected |
| hw-15 | chain | citations | two spans stitched with "..." | quote rejected |
| hw-18 | chain | citations | prose plus the Flask example, `\n` escapes and "..." | quote rejected |
| hw-25 | chain | citations | quote taken from another excerpt than the id it cites | quote rejected |
| syn-02 | chain | citations | passed on the rerun; not read further | quote rejected |
| syn-06 | chain | citations | prose plus the `>>> r.content` line, fence tag skipped | quote rejected |
| syn-07 | chain | citations | prose plus two `>>>` lines, fence tag skipped | quote rejected |
| syn-11 | chain | citations | paraphrase; a code comment split over two lines quoted without its `#` | quote rejected |
| syn-14 | chain | citations | prose plus the code block, `\n` escapes | quote rejected |
| syn-15 | chain | citations | heading and a bullet list stitched with "..." | quote rejected |
| hw-03 | chain | coverage 0.5 | the answer gives `httpx.Timeout(10.0, connect=60.0)` passed as timeout; the judge says it is missing | judge misreads |
| hw-18 | chain | faithfulness 0.5 | adds raise_app_exceptions=False, which none of the five retrieved chunks contains | unsupported claim |
| hw-25 | chain | coverage 0.0 | states utf-8 and default_encoding; the judge marks all three points missed (the callable is missing) | judge misreads |
| hw-11 | chain | coverage 0.33 | mounts answer only; the right pages came back but not the NO_PROXY sections (hit@5 0, the set's one retrieval miss) | retrieval miss |
| syn-01 | chain | coverage 0.5 | covers setting cookies, not reading `r.cookies` or the per-domain sending | partial answer |
| syn-02 | chain | coverage 0.5 | names the dict interface, not the response extraction or `.jar` | partial answer |
| hw-17 | chain | coverage 0.0 | answers with MockTransport; the ASGI section was retrieved and ignored | wrong feature |
| hw-02 | lc-agent | citations | (not probed) | quote rejected |
| hw-05 | lc-agent | citations | (not probed) | quote rejected |
| hw-09 | lc-agent | citations | (not probed) | quote rejected |
| hw-15 | lc-agent | citations | (not probed) | quote rejected |
| hw-21 | lc-agent | citations | (not probed) | quote rejected |
| syn-06 | lc-agent | citations | (not probed) | quote rejected |
| syn-07 | lc-agent | citations | (not probed) | quote rejected |
| syn-09 | lc-agent | citations | (not probed) | quote rejected |
| syn-11 | lc-agent | citations | (not probed) | quote rejected |
| syn-14 | lc-agent | citations | (not probed) | quote rejected |
| hw-15 | lc-agent | coverage 0.33 | the answer opens with `async with client.stream(...)`; the judge says it is missing | judge misreads |
| hw-11 | lc-agent | coverage 0.33 | as chain: the NO_PROXY sections were not retrieved | retrieval miss |
| syn-01 | lc-agent | coverage 0.25 | as chain | partial answer |
| hw-07 | lc-agent | refusal | refuses with three chunks of the progress-bar section retrieved | refuses answerable |
| hw-18 | lc-agent | refusal | refuses: "the excerpts do not address Flask", with the WSGI section retrieved | refuses answerable |
| un-03 | lc-agent | refusal | answers "HTTPX does not support pipelining" from the docs not mentioning it | answers unanswerable |

## Counts

33 failing case-runs (chain 18, lc-agent 15) and 37 notes: four case-runs fail in two ways
(hw-18, hw-25 and syn-02 on chain, hw-15 on lc-agent) and have a row for each.

| category | chain | lc-agent | total |
|---|---|---|---|
| quote rejected | 14 | 10 | 24 |
| partial answer | 2 | 1 | 3 |
| judge misreads | 2 | 1 | 3 |
| retrieval miss | 1 | 1 | 2 |
| unsupported claim | 1 | 0 | 1 |
| refuses answerable | 0 | 2 | 2 |
| wrong feature | 1 | 0 | 1 |
| answers unanswerable | 0 | 1 | 1 |

Of the 13 chain quotes the rerun rejected again, 11 are one span made of two: a prose
sentence and the code block under it (the fence's language tag skipped, or line breaks
written as `\n`), or two spans joined with "...". The HTTPX pages put a code block under
nearly every sentence that introduces one. The weakness is the model's and not only this
corpus's: on the course's own pages the same engine and model have citations_valid 0.76
[0.71, 0.81] on the 258-case golden set and 0.59 [0.41, 0.74] on a 40-case subset of it (the
repository's evals/baseline.json). The HTTPX figure sits at the low end of that range, which
fits its layout: the corpus makes a habit the model already has more frequent. The two
figures come from different corpora and eval sets, so the gap between them is not a measured
difference. Each rejected quote also costs up to two retries: the guard sends the answer
back, and the model returns the same quote.

## The change, and why this one

Quote rejected is the largest category by a factor of five, it sits behind both engines, and
it is fixable without touching the system's code: the answer prompt says how to quote. It is a
guardrail metric, not the primary one (coverage), and that is the reason to fix it first: the
user pastes code from an answer, and a citation whose quote was blanked gives them nothing to
check it against. Partial answers (3) and the retrieval miss (2, one question) would move the primary metric,
but together they are three questions, and judge misreads (3) are a measurement problem, not a
system one: they go into the report's limitations.

Two prompt drafts were tried on 8 of the dev cases above before the full run (`lab68_capstone.py
quotes` with `SLOP_ANSWER_PROMPT` set):

- Draft A kept the old rule and added one ("a quote is one unbroken span ... never let a quote
  run from prose into a code block"): 1 of 8 passed after retries. The model kept joining.
- Draft B, which became `answer-prompt-v2.md`, replaces the rule: the quote is one sentence of
  prose, at most 20 words, no code or `>>>` lines, no joins, no "...": 3 of 8 passed.

Eight cases cannot tell the drafts apart with any confidence; B went to the full run because it
removes the rule it contradicts instead of adding a second one. The full run decides.
