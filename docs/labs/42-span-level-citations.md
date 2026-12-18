# Lab 42: span-level citations a reader can check

## Goal

Replace "cite a chunk and copy a quote" with citations a reader can check claim by claim: each
sentence of the answer points at the sentence span (or, for code, the line range) of the chunk
that supports it, and the web app shows the marker right after the sentence it belongs to, with
the cited span highlighted when the marker is opened. Measure what the change does to
citation validity, to how much of each answer is attributed at all, and to whether the cited
spans alone support their claims.

## Before you start

- [Structured output validation](../field-guide/structured-output.md): "Where this repo uses
  it" and "Common mistakes", for the `Answer` schema a span citation changes.
- [RAG and vector databases](../field-guide/rag-and-vector-databases.md): "Corpus and
  chunking", for what a chunk's text and line range are.
- [The serving layer](../field-guide/serving-layer.md): "Shape of the app", for the Study
  screen that has to show each marker after its sentence.
- [LLM evals](../field-guide/evals.md): "Evaluators" and "The LLM judge", for
  `citations_valid` and a judge that reads only the cited spans.
- Reading guide: [FastAPI](../field-guide/reading-the-source/fastapi.md), for the templates
  and the routes that render an answer.
- Failure modes [1, unfounded citations](../field-guide/failure-modes.md#1-unfounded-citations)
  and [2, paraphrased quotes](../field-guide/failure-modes.md#2-paraphrased-quotes).
- Design rationale: [mechanically checked citations](../design-rationale.md#mechanically-checked-citations).
- Related labs: [21](21-structured-output-modes.md) for how the answer object is produced and
  [30](30-judge-robustness.md) for a judge that reads only what it is given.

## Background

An `Answer` (`src/slop_academy/schemas.py`) carries `citations`, each a `Citation` with a
`chunk_id` and a `quote`: under 25 words copied from the chunk. `citation_issues()` in
`src/slop_academy/citations.py` checks that each id was retrieved and that each quote appears
in its chunk after `normalise_text()` (case, whitespace, typographic quotes and dashes,
markdown links and emphasis flattened). Every engine retries with that feedback
(`retry_feedback()` in `src/slop_academy/engines/common.py`), and the output guard's
`check_citations()` (`src/slop_academy/guardrails/checks.py`) blocks unknown ids and answers
with no citations, removes quotes it cannot find with a warning, and lets the answer through. `citations_valid` in the
eval report (`StructureChecks` in `src/slop_academy/evals/evaluators.py`) is the share of
answers whose citations all passed.

What a quote does not say is which part of the answer it supports. The Study screen
(`src/slop_academy/web/templates/_answer.html`) renders the answer text and then one chip per
citation at the end; opening a chip shows the chunk with the quote highlighted by `highlight()`
in `src/slop_academy/web/render.py`. A reader who wants to check the third sentence has to
guess which chip covers it, and a quote can be verbatim and still beside the point.

Span-level citation turns the chunk text into addressable units. The prompt numbers the
sentences of each excerpt (every engine builds its excerpts with `format_context()` in
`src/slop_academy/engines/common.py`, the PydanticAI and lc-agent tools included), the model
answers sentence by sentence and cites span ids instead of copying text, and the check
becomes "does this span exist in a retrieved chunk", which cannot be failed by a paraphrase.
That makes validity close to free, so it stops being the interesting number. The interesting
ones are attribution (how many answer sentences cite anything) and support (whether the
cited span alone backs the sentence), and those need a judge that sees only the spans:
`JudgeEvaluator.prompt()` in `src/slop_academy/evals/judge.py` is the place to change what the
judge reads, and `run_eval(..., judge_evaluator=...)` in `src/slop_academy/evals/runner.py`
runs a whole eval with it.

## Where to work

- `Citation` and `Answer` in `src/slop_academy/schemas.py`, the prompt and
  `ANSWER_FORMAT_HINT` in `src/slop_academy/engines/common.py`, and `format_context()` for
  the numbering. One splitter, used by the prompt, the check and the renderer.
- `citation_issues()` and `quote_in_chunk()` in `src/slop_academy/citations.py`, and
  `check_citations()` in `src/slop_academy/guardrails/checks.py`.
- `_answer.html`, the `cite_chip` and `source_card` macros in
  `src/slop_academy/web/templates/macros.html`, `highlight()` in
  `src/slop_academy/web/render.py`, and the citation popover script in
  `src/slop_academy/web/static/app.js`.
- `_summary_row()` in `src/slop_academy/evals/runner.py` stores each citation's quote and
  location on the eval row; store the spans too, so a run can be re-read and re-judged.
- `tests/test_web.py` and `tests/e2e/test_web_e2e.py` for the Study screen,
  `tests/test_property_citations.py` for the properties the old check keeps.

## Hints

- Before changing anything, count how often today's quotes pass only because of the
  normalisation: re-check the quotes on the rows of a stored `golden-hard` run with a
  strict substring test. That number, and the share of answers whose quotes the output guard
  removed, is the problem this lab is meant to fix.
- Sentence splitting is the hard part, and the corpus is not prose only: markdown lists,
  tables, code blocks in the docs, and whole Python functions from the `repo` source (chunks
  with `line_start` and `line_end`). Use line ranges for code and for anything inside a
  fence; test the splitter on the fixture corpus before using it.
- Keep span ids short and local (`c2.s4`, not a chunk id plus offsets) and print them where
  the model can copy them. The numbering costs tokens in an 8K window: compare
  `peak_input_tokens` before and after.
- A schema with a list of sentences, each with a list of span ids, is harder for a 4B model
  to fill than a flat list of citations. Watch `mean_retries` and `schema_valid`, and try the
  structured-output modes from lab 21 if it struggles.
- Keep the quote for one run as a cross-check: a model that cites `c2.s4` and quotes text
  from `c2.s7` tells you how much to trust its span ids.
- Rendering: the marker goes after the sentence it supports, in reading order, and opening it
  highlights exactly the cited sentences, scrolled into view. The Study screen's rules hold:
  keyboard reachable, visible focus, 7:1 contrast for the highlight in both the chunk text
  and the marker, nothing that only works on hover. Refresh the captures with
  `make screenshots` and look at them before calling it done.
- Attribution and support are new metrics: an evaluator that reports the share of answer
  sentences with at least one span, and a judge (a `JudgeEvaluator` subclass) that is shown
  each sentence next to its cited spans only, not the whole chunks, and says whether the span
  supports it. Spot-check twenty of its verdicts by hand before trusting the mean.

## Eval command

```sh
./slop eval run -e chain -d golden-hard -x lab42-quotes
./slop eval run -e chain -d golden-hard -x lab42-spans --note "sentence spans, inline markers"
./slop eval diff <lab42-quotes run> <lab42-spans run>
./slop eval run -e pydantic-ai -d golden-hard -x lab42-pai-spans
./slop eval history -p lab42-
```

Success is a table for `chain` and one tool-calling engine, quotes against spans:
`citations_valid`, the share of answers with a removed or rejected citation, `faithfulness`,
`coverage`, `refusal_correct`, `mean_retries` and the largest `peak_input_tokens` with their
paired differences, plus the two new numbers (attributed sentences and span-supported
sentences) for both runs, re-judged from the stored rows. Add a capture of the Study screen
with inline markers and one sentence on whether a reader can now check an answer faster.

## Stretch goal

Show the reader what is not grounded. Mark answer sentences that cite nothing, or whose spans
the support judge rejected, directly in the Study screen, and let the output guard act on
it: drop an unsupported sentence, or refuse when too little of the answer is attributed. Then
bring the same citations to the screener's feedback card, whose rubric points and model answer
cite chunks the same way (`Grade.citations` in `src/slop_academy/schemas.py`).

## Checkpoint questions

1. Once the model cites span ids instead of copying quotes, `citations_valid` is close to
   free. Which two numbers become the interesting ones, and why does one of them need a
   judge?
2. What does the judge have to be shown, and not shown, to say that a cited span alone
   supports its sentence?
3. A code chunk has no sentences. What does a span mean there, and how does the web app
   highlight it?

---

Solution notes: [solutions/42-span-level-citations.md](solutions/42-span-level-citations.md). Open them only after attempting the lab.
