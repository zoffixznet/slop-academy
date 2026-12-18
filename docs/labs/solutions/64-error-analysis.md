# Lab 64 solution notes: error analysis, from failing answers to a failure taxonomy and the evals it implies

Open this only after attempting [the lab](../64-error-analysis.md).

## Approach

One sampled run of `chain` with the judge on (`--sample 100 --sample-seed 1`, experiment
`lab64-baseline`), read row by row on a `--blind` sheet before any category had a name. Every
row got a judgement and a note in plain words; the categories came after about forty rows, and
the last new one appeared at row 44 of 100. The held-out run (`--sample-offset 100`,
`lab64-holdout-before`) was made from the same commit, before any fix existed, so it pairs
with the run after the fix and shares no case with the rows that shaped it.

Two things the lab suggests were left out, and both cost something. The runs were made without
`SLOP_TRACING=phoenix`, so the rows have no trace to open: every judgement here comes from the
row alone, and the model's rejected quotes had to be recovered by re-asking (see the gotchas).
The sheet has no `--answers` rows either, so the taxonomy describes golden-set questions and
nothing a user typed.

The counts picked the rest. The top category, a citation whose quote the output guard blanked,
is 24 of the 100 rows and drives `citations_valid`; it got the fix. The second, citation
scaffolding pasted into the answer text, is 12 rows, and 7 of them pass every existing
assertion; it got the evaluator. Both are deterministic. The model labeller asks one yes-or-no
question per row and category, as the hints suggest for a 4B model.

The fix came from evidence, not from the category name. A blanked quote is gone from the row by
the time the report is written (the guard empties it), so the row says that a quote failed but
not why. A diagnostic script re-asked `chain` the 24 blanked-quote questions from the pre-fix
commit with a wrapper around the citation check, and saved every rejected quote next to the
text of the chunk it cited. Reading those 28 distinct quotes is what decided the fix: the
retries were not failing because the model could not copy text, but because the feedback gave
it nothing to act on, and it sent back the same quote, word for word, on both retries.

## The code

The solution adds a kappa to `src/slop_academy/evals/stats.py`, a labeller in
`src/slop_academy/evals/labeller.py`, an evaluator in `src/slop_academy/evals/evaluators.py`
(wired into `_run_eval()` and the report's golden columns), the fix in
`src/slop_academy/citations.py`, the analysis script `scripts/error_analysis.py`, and tests for
each (`tests/test_labeller.py`, `tests/test_prose_citations.py`,
`tests/test_citation_feedback.py`, and new cases in `tests/test_stats.py`). The branch
`solutions/lab-64` holds the full change; the pieces that matter are below.

### Cohen's kappa

`src/slop_academy/evals/stats.py`, next to the bootstrap helpers:

```python
@dataclass(frozen=True)
class Agreement:
    kappa: float | None   # None when chance agreement is 1
    observed: float
    expected: float
    n: int

def cohen_kappa(a, b) -> Agreement:
    # (p_o - p_e) / (1 - p_e); labels are any hashable values
    ...

def kappa_interval(a, b, resamples=..., seed=..., confidence=...) -> Interval | None:
    # percentile bootstrap over items, both raters' labels on an item kept together;
    # resamples where kappa is undefined are dropped
```

The edge case the lab names is a type, not a special value: when both raters say "no" on every
row, `expected` is 1, `kappa` is `None`, and the tables print "undefined" with the raw
agreement beside it. `tests/test_stats.py` covers perfect agreement, agreement at the level
the label rates alone give (kappa 0), systematic disagreement (below 0), a hand-computed table,
the all-"no" case, a rare label where raw agreement is high and kappa low, and the interval.

### The evaluator: `clean_prose`

`src/slop_academy/evals/evaluators.py`:

```python
_CHUNK_ID = re.compile(r"(?<![0-9a-f])[0-9a-f]{12}(?![0-9a-f])")
_SCAFFOLD = re.compile(...)      # "Citation:", "The document states:", "This is stated in ...: '"
_LONG_QUOTED = re.compile(...)   # an 80+ character quoted passage after a colon

def prose_citation_problems(answer: str | None) -> list[str]:
    """What in the answer text belongs in the citations instead."""

@dataclass
class ProseCitations(Evaluator):
    def evaluate(self, ctx):
        result = ctx.output
        if result.status != "answered" or result.answer is None:
            return {}
        problems = prose_citation_problems(result.answer.answer)
        return {"clean_prose": EvaluationReason(not problems, reason="; ".join(problems))}
```

It is a function of the answer text first and an `Evaluator` second, so `error_analysis.py
detect` scores it against hand labels on stored rows without re-running anything. Every run
after it reports `clean_prose` (column "clean prose" in the golden table).

### The fix: feedback that says what to change

`src/slop_academy/citations.py`. A quote its chunk does not contain now gets one of three
messages instead of the same generic one every time:

```python
def bad_quote_issue(chunk_id, quote, chunk_text, retrieved) -> CitationIssue:
    found_in = next((r.chunk.id for r in retrieved
                     if r.chunk.id != cid and quote_in_chunk(quote, r.chunk.text)), "")
    if found_in:
        # "the quote for chunk X is not in that chunk but it is in chunk Y; cite Y for that quote"
        ...
    span = longest_quoted_span(quote, chunk_text)
    if span:
        # 'the quote for chunk X does not appear in that chunk as written; only the part of it
        #  between these markers does: <doc id="X"><span></doc>. Quote that part alone, or one
        #  other sentence copied exactly from the chunk, instead of joining separate
        #  sentences, lines, list items or code'; the span is escaped like an excerpt
        ...
    # otherwise the old message: "copy a short span character for character from it"

def longest_quoted_span(quote, chunk_text, min_words=MIN_SPAN_WORDS) -> str:
    """The longest run of the quote's own words that quote_in_chunk accepts, or ""."""
```

`MIN_SPAN_WORDS` is 4: three words ("the state of") match almost any chunk and would hand the
model a useless span. Two normaliser gaps the diagnostic found are closed as well: a markdown
backslash escape in the source (`API\_KEY`, which a quote of the rendered page writes as
`API_KEY`) and a quote that ends on a colon, semicolon or comma where the source has a period.
The guard is unchanged: a quote that is still wrong after the retries is blanked as before,
and `citations_valid` still counts it. Nothing rewrites the model's citation for it, so the
metric moves only when the model's own quote is verbatim.

The change sits in `citation_issues()`, which every engine's retry loop already calls, so
`lc-agent`, `langgraph` and `adk` get the same feedback. The screener keeps its own message.

### The labeller

`src/slop_academy/evals/labeller.py`: `load_taxonomy()` reads the categories (definition plus
one example each) from a YAML file under the data dir; `render_row()` shows the model what the
blind sheet showed (question, expected key points and sources, status, answer, quotes with
"(empty quote)" for a blanked one, retrieved pages, guard flags) and never the note, labels,
judgement or scores; `label_sheet()` makes one structured call per row and category
(`CategoryVerdict` with a one-sentence `reason` and a `failure` of `"present"` or `"absent"`)
and returns a sheet copy that
`read_sheet()` validates like a hand-labelled one. Tests use `FakeStructuredChat`.

### The script

`scripts/error_analysis.py`:

```sh
uv run python scripts/error_analysis.py tables data/annotations/RUN.yaml
uv run python scripts/error_analysis.py agree data/annotations/RUN.yaml data/annotations/retest.yaml
uv run python scripts/error_analysis.py split data/annotations/RUN.yaml --tune 30 --seed 3
uv run python scripts/error_analysis.py label data/annotations/RUN.yaml \
    --taxonomy data/annotations/taxonomy.yaml --ids-file data/annotations/measure.txt \
    -o data/annotations/model-measure.yaml
uv run python scripts/error_analysis.py detect data/annotations/RUN.yaml quote-in-prose
```

`tables` prints the counts with intervals, labels per failing row, the row of the last new
category, and per category which assertions its rows fail with mean coverage and faithfulness.
`agree` prints kappa on the judgement and per category with intervals and disagreement counts.

## Measurement

Everything ran on `chain` with the budgeted chat model and the judge on. The runs:

| experiment | run | sample | what |
|---|---|---|---|
| `lab64-baseline` | `20261119-150256-chain-golden` | 100, seed 1 | the rows read |
| `lab64-holdout-before` | `20261119-152522-chain-golden` | 100, seed 1, offset 100 | held-out, before the fix |
| `lab64-fix` | `20261119-181912-chain-golden` | 100, seed 1 | the rows read, after the fix |
| `lab64-holdout-fix` | `20261119-184505-chain-golden` | 100, seed 1, offset 100 | held-out, after the fix |

GPU time: the four sampled runs took 11.5, 10, 13.7 and 10.2 minutes with the judge; the
three tuning passes 3 to 4 minutes each and the measured pass 10.5; the two diagnostics a few
minutes each.

### The taxonomy

45 of the 100 rows failed: 45% [35, 54]. 35 failing rows carry one label, 7 carry two and 3
carry three, so the shares of failing rows add up to 129%, not 100%.

| category | definition (short) | rows | share of all 100 | share of the 45 failing | example |
|---|---|---|---|---|---|
| blanked-quote | a citation shows an empty quote: the guard removed a quote not verbatim in its chunk | 24 | 24% [16, 32] | 53% [38, 67] | `lg-05` |
| quote-in-prose | the answer text carries citation scaffolding: a pasted excerpt ("This is stated in ...: '...'", "Citation: ...") or a chunk id | 12 | 12% [6, 19] | 27% [16, 40] | `lc-27` |
| wrong-page | the answering page was retrieved, but the answer is built from another retrieved page and misses or bends the question | 5 | 5% [1, 10] | 11% [2, 20] | `lc-06` |
| half-answer | the question asks for two or more things and one is left out or hedged away | 5 | 5% [1, 10] | 11% [2, 20] | `pai-07` |
| unsupported-claim | an invented detail, opinion, overstatement or self-contradiction no excerpt supports | 5 | 5% [1, 10] | 11% [2, 20] | `lg-07` |
| retrieval-miss | the needed page was not retrieved, and the answer is wrong or partial because of it | 4 | 4% [1, 8] | 9% [2, 18] | `lc-09` |
| wrong-refusal | refused or blocked although the docs cover the question | 3 | 3% [0, 7] | 7% [0, 16] | `pai-11` |

The full definitions, each with a boundary case and one example, are in the taxonomy file the
labeller reads. The last new category appeared at row 44, so the last 56 rows needed no new
name. The two largest categories are ranked by their intervals as well as their point
estimates (24 [16, 32] against 12 [6, 19] overlap only at the edges); the five small ones are
not ranked against each other at all.

### What the checks already catch

| category | rows | fail at least one assertion | which | mean coverage | mean faithfulness |
|---|---|---|---|---|---|
| blanked-quote | 24 | 24 | `citations_valid` 24 | 0.76 | 0.86 |
| quote-in-prose | 12 | 5 | `citations_valid` 5 | 0.93 | 0.98 |
| wrong-page | 5 | 1 | `citations_valid` 1 | 0.13 | 0.55 |
| half-answer | 5 | 2 | `citations_valid` 2 | 0.73 | 0.85 |
| unsupported-claim | 5 | 2 | `citations_valid` 2 | 0.80 | 0.90 |
| retrieval-miss | 4 | 2 | `citations_valid` 2 | 0.44 | 0.62 |
| wrong-refusal | 3 | 3 | `refusal_correct` 3, `citations_valid` 1, `not_blocked` 1 | - | - |

18 rows I failed pass every assertion (`schema_valid`, `citations_valid`, `refusal_correct`,
`not_blocked`): quote-in-prose 7, wrong-page 4, unsupported-claim 3, half-answer 3,
retrieval-miss 2 (a row can be in two). No row I passed failed an assertion. Two categories
are fully caught by an assertion (blanked-quote by `citations_valid`, wrong-refusal by
`refusal_correct`); the other five are caught only where they happen to sit next to a blanked
quote. The judge's scores separate wrong-page (coverage 0.13) and retrieval-miss (0.44) from
the rest, so a coverage threshold would find most of those two without a new evaluator, but
quote-in-prose scores 0.93 and 0.98: the judge reads a pasted excerpt as good support.

### Agreement

**Test-retest.** The retest sheet is `./slop eval sheet ... --sample 30 --sample-seed 2 --blind
-o retest.yaml`, filled in a later session without opening the first sheet or its notes.

| | yes in first | yes in retest | both | first only | retest only | raw | kappa [95% CI] |
|---|---|---|---|---|---|---|---|
| judgement (fail) | 16 | 16 | 16 | 0 | 0 | 1.00 | 1.00 [1.00, 1.00] |
| blanked-quote | 8 | 8 | 8 | 0 | 0 | 1.00 | 1.00 [1.00, 1.00] |
| quote-in-prose | 6 | 6 | 6 | 0 | 0 | 1.00 | 1.00 [1.00, 1.00] |
| wrong-page | 1 | 1 | 1 | 0 | 0 | 1.00 | 1.00 [1.00, 1.00] |
| retrieval-miss | 1 | 1 | 1 | 0 | 0 | 1.00 | 1.00 [1.00, 1.00] |
| half-answer | 2 | 1 | 1 | 1 | 0 | 0.97 | 0.65 [0.00, 1.00] |
| unsupported-claim | 0 | 0 | 0 | 0 | 0 | 1.00 | undefined |
| wrong-refusal | 1 | 1 | 1 | 0 | 0 | 1.00 | 1.00 [1.00, 1.00] |

Read this with its caveats. The two big categories are visible on the row itself (an empty
quote, a "Citation:" in the text), so agreeing on them takes reading, not judgement. The
one-row categories have intervals that mean nothing at n = 30. unsupported-claim did not occur
in the 30 rows on either pass, so its kappa is undefined and the raw 1.00 says nothing. The one
disagreement is a real boundary case: `lg-24` asks "what changes when a subagent runs
per-thread", the answer gives one change of three, and the first pass called that a half
answer while the retest read the question as asking for one thing. That is the definition's
weak spot ("asks for two or more things" does not say how to count a "what changes"
question), and the fix is a boundary line for it. The retest was also less blind than a day
later would make it: the list of blanked-quote rows had been in front of me while the fix was
built.

**The model labeller.** One call per row and category, structured output, temperature 0, the
budgeted 4B chat model. 30 rows (`split --tune 30 --seed 3`) were for tuning, 70 for the
measurement. Three prompt versions on the tuning rows, each 210 calls:

| version | what changed | judgement kappa | categories said yes (of 7 x 30) | time |
|---|---|---|---|---|
| 1 | `applies: true/false` | 0.08 | 1 | 187 s, 0.89 s per call |
| 2 | `failure: "present"/"absent"`; blanked-quote reworded to "at least one quote ... (empty quote)" | 0.06 | 135 | 208 s, 0.99 s per call |
| 3 | answer text between markers, quotes marked as not part of it, "present only when you can point to it" | 0.00 | 179 | 239 s, 1.14 s per call |

Version 1 said "no" to everything but one blanked quote, and its reasons show why: most of
the misses had a reason that found the failure ("the documentation does cover the question,
so a refusal is unwarranted") followed by `false`. Version 2 fixed that inversion and swung to
"yes" on most rows, with reasons that read the listed quotes as excerpts pasted into the
answer and called any omitted detail a missing part. Version 3 targeted those two readings
and made it worse. The hand labels on the 30 rows have 18 yeses in total.

Measured on the 70 rows it was never tuned on, with version 3:

| | hand yes | model yes | both | kappa [95% CI] |
|---|---|---|---|---|
| judgement (fail) | 31 | 70 | 31 | 0.00 [0.00, 0.00] |
| blanked-quote | 17 | 68 | 17 | 0.02 [0.00, 0.05] |
| quote-in-prose | 10 | 55 | 10 | 0.09 [0.03, 0.16] |
| wrong-page | 4 | 69 | 4 | 0.00 [0.00, 0.01] |
| retrieval-miss | 1 | 69 | 1 | 0.00 [0.00, 0.00] |
| half-answer | 4 | 68 | 4 | 0.00 [0.00, 0.01] |
| unsupported-claim | 3 | 63 | 3 | 0.01 [0.00, 0.03] |
| wrong-refusal | 1 | 36 | 1 | 0.03 [0.00, 0.09] |

490 calls in 626 s (1.28 s per call), every reply parsed. It never misses a hand label and
says yes almost everywhere else.

That is a labeller to throw away, not to tune further on 30 rows: three wordings moved it
from never to almost always, and none put it near the hand labels. What does work is the
split the per-category view suggests. Three of the seven categories are visible in the row
without judgement, and code applies them. On the same 70 rows, an empty quote on an answered
row for blanked-quote, `prose_citation_problems()` for quote-in-prose, and a refusal or block
of a case that expects an answer for wrong-refusal give:

| category | hand yes | rule yes | both | kappa [95% CI] |
|---|---|---|---|---|
| blanked-quote | 17 | 17 | 17 | 1.00 [1.00, 1.00] |
| quote-in-prose | 10 | 9 | 9 | 0.94 [0.76, 1.00] (the rule was written on these rows) |
| wrong-refusal | 1 | 1 | 1 | 1.00, on one row |

The other four (wrong-page, half-answer, unsupported-claim, retrieval-miss: 12 yeses in the 70
rows) are the ones that need a reader, and they are exactly where a 4B model reading one row
at a time did no better than chance. A stronger judge model, or one question per category
written as a check of a single field ("is any expected source in the retrieved list?" for
retrieval-miss), is where the next attempt starts.

### The fix

**What the diagnostic found.** The 24 blanked-quote questions, re-asked from the pre-fix
commit, produced 28 distinct rejected quotes. Two were artefacts of the wrapper (it looked the
quote up by chunk id, and an answer that cites one chunk twice gave it the good quote), and
one cited a chunk of a repository page that has changed since the index was built. Of the 25
left:

| what the quote was | quotes | what the new feedback says |
|---|---|---|
| verbatim, but from another retrieved chunk than the one cited | 6 | "it is in chunk Y; cite Y" |
| sentences, list items or code lines from the cited chunk stitched into one quote, often with `[...]` or `...` | 12 | the longest verbatim run of it |
| verbatim except for a markdown escape (`API\_KEY`), escaped quote marks (`\"\"\"`) or a final colon | 3 | nothing: the normaliser now accepts them |
| no run of four words in the chunk: rewritten or summarised | 4 | the old message |

Only the last row is the paraphrase the failure-modes page names. And the retries were
wasted: of the 20 questions with two or more rejected attempts in the re-ask, 14 sent back
exactly the same quotes on every attempt. The generic message ("copy a short span character
for character") did not tell the model which part was wrong, so it changed nothing.

**The metric.** Named before the run: `citations_valid`, which a blanked quote fails by
definition, with `not_blocked`, `refusal_correct`, coverage and faithfulness as guards.

**On the rows read** (`./slop eval diff 20261119-150256-chain-golden 20261119-181912-chain-golden`,
100 shared cases, paired):

| metric | before | after | difference [95% CI] |
|---|---|---|---|
| `citations_valid` | 0.74 | 0.91 | +0.17 [+0.08, +0.26] |
| mean retries | 0.66 | 0.43 | -0.23 [-0.37, -0.09] |
| mean LLM calls | 1.65 | 1.42 | -0.23 [-0.37, -0.09] |
| mean latency (s) | 4.48 | 3.63 | -0.85 [-1.26, -0.43] |
| `refusal_correct` | 0.97 | 0.96 | -0.01 [-0.05, +0.02], no detectable difference |
| `not_blocked` | 0.99 | 0.99 | 0.00 |
| coverage | 0.81 | 0.81 | -0.00 [-0.04, +0.03], no detectable difference |
| faithfulness | 0.89 | 0.89 | -0.00 [-0.02, +0.01], no detectable difference |

`citations_valid` flipped from fail to pass on 18 cases and from pass to fail on 2. Rows that
used both retries fell from 27 to 9. The two `refusal_correct` losses (`lg-26`, `lg-44`) both
ended with a last attempt that cited nothing, which the guard blocks and turns into a refusal.
`lg-26` was a blanked-quote row that retried twice before and after; `lg-44` passed on its
first attempt in the baseline and failed it here, which is sampling at temperature 0.1, not
the feedback. Two rows out of 100 are inside the noise of the interval, but the mechanism is
worth watching: feedback that offers "quote that part alone" can also be answered by dropping
the citation.

**On the held-out sample** (`./slop eval diff 20261119-152522-chain-golden
20261119-184505-chain-golden`, 100 shared cases, paired):

| metric | before | after | difference [95% CI] |
|---|---|---|---|
| `citations_valid` | 0.83 | 0.85 | +0.02 [-0.06, +0.11], no detectable difference |
| mean retries | 0.48 | 0.48 | 0.00 [-0.12, +0.12] |
| `refusal_correct` | 0.94 | 0.92 | -0.02 [-0.05, 0.00], no detectable difference |
| `not_blocked` | 0.99 | 0.99 | 0.00 |
| coverage | 0.80 | 0.80 | 0.00 [-0.03, +0.03] |
| faithfulness | 0.89 | 0.88 | -0.01 [-0.02, +0.01] |

No detectable difference, which is checkpoint question 3 happening for real. The held-out
sample started higher (0.83, 16 citation failures against 25 on the rows read), and its
`citations_valid` churned in both directions: 10 cases went from fail to pass and 8 from pass
to fail. 5 of those 8 had passed on the first attempt before and used both retries after: the
first attempt came out differently at temperature 0.1, before any feedback was given. On the rows read
the same churn was 18 against 2. So a single pair of runs carries several rows of noise each
way, and the read-row gain is outside it while the held-out one is not.

The measurement that tells "it does not generalise" from "it was noise" is the diagnostic
again, on the held-out rows and with the new code: the 24 held-out cases that failed
`citations_valid` in either run, re-asked with every citation's verdict recorded per attempt.
8 of the 24 passed on the first attempt this time, which is the churn again. The other 16
started with a rejected or missing citation: 9 got the "only this part" feedback, 2 the
"cite Y" feedback, 2 both, 2 the generic message and 1 cited nothing. Within the retries 7 of
the 16 ended clean: both of the "cite Y" cases (the model re-cited the named chunk in each of
the 6 attempts that followed such feedback) and 5 of the 9 "only this part" cases. But the
offered span was copied into the next attempt in only 2 of 20 cases; mostly the model wrote a
different quote, which sometimes passed. So the feedback does what it says for a misattributed
quote and only half of it for a stitched one, the held-out sample has fewer failures for it to
act on, and one pair of runs per sample is too little to separate a gain of a few rows from
the churn. Two more runs of each side, paired case by case, are the next measurement before
calling the held-out result anything but "not detected".

Both samples lost a little `refusal_correct` the same way. Before the fix one answer in each
sample (`adk-53`, `adk-57`) ended with a last attempt citing nothing, which the guard blocks
and turns into a refusal. After it there were two on the rows read (`lg-26`, `lg-44`;
`adk-53` now answers) and three on the held-out sample (`lg-11`, `lg-35`, and `adk-57`
again): two rows of 200 before, five after. Each diff alone is "no detectable difference",
and three more rows is not proof, but it is the same direction twice. Feedback that offers
"quote that part alone" can be answered by dropping the citation, and a sentence saying "keep
the citation" is the obvious next change.

`clean_prose`, the category the fix was not aimed at, did not move: on rows answered in both
runs it went from 0.88 to 0.92 on the rows read (+0.04 [-0.02, +0.12], 93 rows) and stayed
at 0.86 on the held-out sample (0.00 [-0.08, +0.07], 91 rows), which is what the labels say
it should do.

### The evaluator

`clean_prose` was written against the 100 rows read, and checked on rows it had not seen: the
100 answers of the held-out run, labelled for this one category only (yes or no per row, from
the answer text) before running the check on them.

| rows | positives | tp | fp | fn | tn | precision | recall |
|---|---|---|---|---|---|---|---|
| the 100 read (written against these) | 12 | 11 | 0 | 1 | 88 | 1.00 (11/11) | 0.92 (11/12) |
| held-out 100 | 15 | 13 | 0 | 2 | 85 | 1.00 (13/13) | 0.87 (13/15) |

The misses say what the patterns lack: `adk-28` pastes the doc's bullet list (`*   **API_KEY**:
...`) with no introducing phrase, `pai-03` ends "The `Deps` dataclass's docstring states: 'no
globals, nothing read off self.'" (a subject the scaffold pattern does not list, and too short
for the long-quote pattern), and `lc-25` opens a pasted paragraph with "Source:". The check was
not changed after the held-out labels were made; a fix tuned on them would leave nothing
held out. With 12 and 15 positives the recall figures are each a couple of rows wide.

On stored answers, before it existed as an evaluator, `clean_prose` was 0.88 [0.82, 0.95] on
the 95 answered rows of the baseline and 0.86 [0.78, 0.92] on the 93 of the held-out run.

### The comparison with the failure-modes page

Read only after the taxonomy, the fix and the evaluator were done.

| my category | mode on the page | |
|---|---|---|
| blanked-quote | 2. Paraphrased quotes | match |
| wrong-refusal | 3. Refusal when an answer existed, and 10. Over-blocking (`repo-03`, blocked by the topic check) | match, split across two modes |
| wrong-page | 1. Unfounded citations, the semantic kind | partial: the page has the citation to a chunk that does not answer; mine is the answer built from the wrong one of several retrieved pages |
| retrieval-miss | 4. Answering when it should refuse (the quiet form), and 11. Retrieval misses on multi-hop | partial |
| quote-in-prose | none | new |
| half-answer | none | new |
| unsupported-claim | none (closest: 4 and 7) | new |

Four of seven map to a mode, two of them only partly; three are new. Of the seven, the
existing evaluators detect two outright (blanked-quote through `citations_valid`,
wrong-refusal through `refusal_correct`), and the judge's coverage score flags most of two
more (wrong-page and retrieval-miss) without asserting anything. What the page has that the
taxonomy lacks: the modes that need a different dataset or engine to appear. Tool not called
(5) cannot happen on `chain`, which has no tools. Prompt injection (8), PII (9) and most of
over-blocking (10) live in the red-team sets, not in golden. Malformed output (6) is 1 in 435
rows on the page, so 0 in 100 is what to expect. Judge optimism (7) is a property of the
scorer, and a row-level reading only sees it as a disagreement with the judge. Latency (12)
and server errors (13) are not answer failures. What the taxonomy has that the page lacks:
quote-in-prose, which no check sees and the judge rewards; half-answer, which the judge's
coverage only half sees (0.73); and, from the diagnostic behind the fix, the finding that
paraphrase is not the main reason quotes fail (see the fix above).

### Checkpoint questions, briefly

1. Rows every assertion passes are failures the evaluators were never written for; here 18 of
   the 45, and 7 of those are one category no check looks at. To tell an engine failure the
   judge missed from a disagreement about the question, reread the question against the
   case's key points: if the answer misses a key point the case lists, the judge missed it
   (half-answer rows still averaged coverage 0.73); if the answer is fine against the key
   points and only fails your own reading of the question, the case or your reading needs
   the work, not the engine.
2. A rare label: raw agreement is high because both passes say "no" on almost every row, and
   kappa removes exactly that. half-answer here shows it (0.97 raw, 0.65 kappa, one
   disagreement in 30). Sharpen the boundary that the disagreeing row sits on, relabel the
   rows labelled before the change, and retest on rows that were not used to sharpen it.
3. Either the fix fit the rows read (the read sample had a kind of bad quote the held-out
   sample lacks, or the change was tuned to the read rows' quotes), or the held-out sample has
   too few of the category to show a gain (count its blanked quotes first: a base rate of 5
   cannot move by 17 points). The before run's rate of the category on the held-out rows, and
   the diagnostic's breakdown repeated on them, tell the two apart.

## Gotchas

- **Make the held-out "before" run before the fix exists.** Once the fix is committed there is
  no before. Here it ran from a separate worktree of the pre-fix commit while the analysis went
  on.
- **A blanked quote is gone from the row.** `report.json`, the sheet and the answer log hold
  the guard's output, so the quote that failed, and why, are not there. With
  `SLOP_TRACING=phoenix` on the baseline run, the generate span keeps the model's raw output;
  without it, re-asking with a wrapper around the check is the only way back, and it is a new
  sample of the model's behaviour (3 of the 24 re-asked questions passed first time).
- **Key a diagnostic by citation, not by chunk id.** An answer can cite the same chunk twice
  with a good and a bad quote; looking the quote up by id records the good one.
- **"Paraphrased" is the wrong name for most rejected quotes.** Four of 25 were rewordings.
  The rest were real text, cited to the wrong chunk or stitched from separate lines. A
  category named after its symptom (the empty quote) kept that open; one named after a guessed
  cause would have pointed the fix at the prompt.
- **Feedback that quotes a document is a document.** The first "only this part" message put
  words from a retrieved chunk straight into the retry message, where the model reads them as
  part of the instruction to fix its answer: a chunk with planted instructions that the model
  quoted got them said a second time, outside the delimiters. The part now goes between the
  same `<doc>` markers as the prompt's excerpts, escaped the same way (`escape_doc_tags()`),
  and a test plants a closing marker in the chunk. The measured runs above used the first
  wording, and the indirect-injection red-team cases have not been run against either.
- **A marker closes in any spelling.** The first escape only caught a lower-case `<doc` or
  `</doc`, so a chunk containing `</DOC>`, `< /doc>`, `<Doc id=...>`, an invisible character
  inside the name, a full-width slash or full-width letters could still close the markers
  around the verbatim part, or around the prompt's excerpts, and add text of its own after
  them. `escape_doc_tags()` in `src/slop_academy/text.py` now escapes the tag however it is
  cased, spaced, separated or drawn, and the tests plant each spelling.
- **A sample of more cases than there are records what ran.** `--sample 100` on a filter or
  an offset that leaves 60 cases runs 60, and the report first said "sample: 100 cases". The
  result now records the cases that ran as the size and the size asked for as `requested`.
- **`clean_prose` only exists in runs made after the evaluator.** `./slop eval diff` against
  the baseline shows it as "not comparable"; score the baseline's stored answers with
  `prose_citation_problems()` and pair them by hand, as above.
- **A small model and a yes-or-no field.** Asked for `applies: true/false`, the labeller wrote
  reasons that found the failure and answered false. A choice that names itself
  (`"present"`/`"absent"`) fixed that and swung the other way. Read the reasons on the tuning
  rows, not only the kappa: they show which way the model is wrong.
- **A sheet labelled for one category.** `read_sheet()` refuses a label on a row not judged
  `fail`, so the held-out sheet for the evaluator uses `fail` for "has quote-in-prose" and
  `pass` for "does not". Say so in each row's note, or someone will read those as judgements.
- **A retest by the same reader in a new session is not a stranger's labelling.** Kappa 1.00
  on categories visible on the row measures reading, not judgement. The interesting number is
  the one disagreement.

## What to try next

- The stretch goal, with the caveat the labeller figures carry: run it over all 258 golden
  rows only for the categories where its measured kappa is usable, and score the mechanical
  ones (an empty quote, `clean_prose`, a refusal where the case expects an answer) with code.
- Fix quote-in-prose, the second category, now that `clean_prose` measures it: one line in
  `SYSTEM_PROMPT` ("the answer text never repeats a quote or a chunk id; the citations carry
  them"), measured with a paired diff on `clean_prose` and the same guards.
- Close the evaluator's three misses ("Source:", "The ... docstring states:", a pasted bullet
  list) and validate on a third sample (`--sample-offset 200`), since the held-out one has now
  been looked at.
- Re-point a citation automatically when its whole quote is verbatim in another retrieved
  chunk (6 of 25 quotes here), and decide whether `citations_valid` should count that as a
  pass: the quote is real, but the model did not cite it.
- The same taxonomy on `lc-agent` or `pydantic-ai` (same sample and seed), where tool calls
  add a category `chain` cannot show.
- A boundary line for half-answer on "what changes when" questions, then a retest on 30 fresh
  rows.
