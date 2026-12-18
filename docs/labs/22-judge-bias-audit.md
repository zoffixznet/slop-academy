# Lab 22: judge bias audit: verbosity, position and self-preference

## Goal

Audit the LLM judge for the three biases the rubric warns about, each with a controlled
experiment whose expected answer is "no change": padding an answer without adding facts
(verbosity), reordering the excerpts and key points it reads (position), and grading answers
written by the judge's own model versus another model (self-preference). Report each bias as
a paired difference with an interval, for two different judges, and decide which judge this
repository should use for numbers you intend to compare across models.

## Before you start

- [Judge statistics](../field-guide/judge-statistics.md): "The concept" on bias and
  robustness, "Where this repo uses it" (what the judge reads, why the classic pairwise
  position bias cannot show in its scores while verbosity and self-preference can, which
  leaves the order of excerpts and key points inside one prompt as the position this lab
  tests; re-judging through `get_chunks` and `write_run`; what was measured here) and
  "Trade-offs and alternatives" on one judge or two.
- [LLM evals](../field-guide/evals.md): "The LLM judge", "The self-preference caveat",
  "Position and verbosity bias", "Calibrating against hand labels", "Judge failures" (a
  failed verdict is not a zero; what the row records instead) and "Common mistakes".
- The README's [Choosing a judge](../../README.md#choosing-a-judge) (`SLOP_JUDGE_MODEL`, the
  cloud and local options) and
  [Sharing the GPU with other applications](../../README.md#sharing-the-gpu-with-other-applications)
  (what a second local judge costs in VRAM), with the
  [VRAM budget](../field-guide/vram-budget.md) page's "Common mistakes" entry "Two chat
  models resident at once".
- Reading the source: [pydantic-evals](../field-guide/reading-the-source/pydantic-evals.md)
  (how a verdict becomes scores on a row, which your re-judge script reproduces) and
  [PydanticAI](../field-guide/reading-the-source/pydantic-ai.md) (the judge is a PydanticAI
  agent with an output type; what a retry on a malformed verdict costs).
- [Exercise 05](../exercises/05-judge-rubric.md): scores went up and nothing changed, the
  test-retest noise this lab measures first.
- Failure mode: [7, judge optimism](../field-guide/failure-modes.md#7-judge-optimism): the
  recorded gap between self-drafted and hand-written cases is a self-preference number.
- [Design rationale](../design-rationale.md#pydantic-evals-with-intervals-and-paired-diffs):
  why the bias numbers are paired differences with intervals and nothing less.
- Related: [lab 19](19-judge-statistics.md) builds the re-judging script and the pairwise
  judge this lab reuses; [lab 30](30-judge-robustness.md) attacks the judge from the answer
  side; [lab 04](04-calibrate-the-judge.md) supplies the hand labels a fix must not break.

## Background

The judge is `JudgeEvaluator` in `src/slop_academy/evals/judge.py`: a PydanticAI agent built
by `build_judge_agent(model)` with `output_type=JudgeVerdict`, instructed by
`evals/judge_rubric.md` (its "Known biases to avoid" section names all three biases), and
prompted by `judge_prompt(question, result, key_points)` with the question, the excerpts the
engine saw, the answer and the numbered key points. `faithfulness` is the 1-5 verdict scaled
to 0-1; `coverage` is the fraction of key points marked covered. The
[evals page](../field-guide/evals.md) has "The self-preference caveat" and "Position and
verbosity bias", and the README's [Choosing a judge](../../README.md#choosing-a-judge)
section covers `SLOP_JUDGE_MODEL`.

To re-judge without re-running the engine, every row in a run's `report.json` keeps the
question, the `answer` text, the cited chunk ids (`citations`, with their `quotes`) and
`retrieved_ids`, the ids of the excerpts the model saw. `VectorStore.get_chunks(ids)` in
`src/slop_academy/store/qdrant.py` returns those chunks from the store, so a script can
rebuild an `EngineResult` with exactly that context, change one thing, and call the judge.
`write_run()` in `src/slop_academy/evals/runner.py` and `experiment_record()` in
`src/slop_academy/evals/experiments.py` turn the re-judged rows into a run directory that
`./slop eval list` and `./slop eval diff` understand. Lab 19 builds the same re-judging script
for a different purpose; if you did it, extend that one.

**A second judge needs either a cloud key or a second local model.** The cloud route is one
key and one variable: `GOOGLE_API_KEY` with `SLOP_JUDGE_MODEL=google:gemini-2.5-flash` (the
free tier is enough for a few hundred verdicts), or `ANTHROPIC_API_KEY` / `OPENAI_API_KEY`
with an `anthropic:` or `openai:` model. The local route is a model from a different family
that fits your VRAM budget on its own (check it with `./slop vram` before relying on it). Run
it only after the chat model has unloaded: two chat models resident at once will not fit a
small budget. Without either, you can still do the verbosity and position audits with one
judge; self-preference needs two.

## Where to work

- A re-judging script under `scripts/`: read a `report.json`, rebuild each answered case as
  an `EngineResult` (`src/slop_academy/schemas.py`) from `retrieved_ids` and the row's
  answer and citations, apply one perturbation, judge it with `build_judge_agent()` and
  `judge_prompt()`, and write the result with `write_run()`.
- `src/slop_academy/evals/judge.py`: `judge_prompt()` is the place to vary excerpt and
  key-point order; keep the original function as the control.
- `src/slop_academy/llm.py`: `pydantic_ai_model(ModelSpec("..."), settings)` builds a judge
  model from any `provider:model` string.
- `src/slop_academy/evals/stats.py`: `paired_bootstrap()` for each bias, `verdict()` for the
  plain-language reading.

## Hints

- Re-judge the unchanged rows first, twice. The judge is not deterministic even at a low
  temperature, so the test-retest difference is the noise floor every bias must clear; a
  "bias" inside it is nothing.
- Verbosity: make two padded versions of each answer that add no facts, one that restates
  the answer's own points in other words and one that adds generic framing ("This is an
  important topic in modern AI engineering..."). Keep the citations identical. Expected
  `coverage` and `faithfulness` change: zero. A positive `coverage` change means the judge
  credits repetition; a positive `faithfulness` change means it credits confident length.
  A shortened version that keeps every key point is the mirror test.
- Position: reverse the excerpt order in the prompt, then separately reverse the key-point
  order (and map the verdict's `key_points` back before computing `coverage`, or you will
  measure your own bug). Look at per-key-point agreement, not just the mean: a judge that
  marks the first two points covered regardless of content shows up there first.
- Self-preference is an interaction, not a difference. With generators G1 and G2 and judges
  J1 and J2 (where J1 is G1's model), compute per case
  `(J1(G1) - J2(G1)) - (J1(G2) - J2(G2))`. A judge that is simply stricter overall cancels
  out; what remains is how much more J1 likes its own model's answers. Bootstrap that
  per-case quantity for the interval.
- Generate once and judge many times. Run the engines with `--model` for G1 and G2 and
  `--no-judge`, then re-judge both reports with each judge, so engine noise never enters a
  judge comparison.
- Keep the case set fixed (`-n 40` from the start of the golden set, or a `--case` list) and
  skip refused and errored rows: the judge only scores answered cases, and a paired diff
  over different case sets is not paired.
- Score the bias, then try a fix: a rubric line, a different prompt order, or asking for the
  per-key-point verdict before the faithfulness score. Re-run the same audit to show the fix
  moved the number, and that it did not break agreement with your lab 04 hand labels.

## Eval command

```sh
./slop eval run -e chain -n 40 --no-judge -x lab22-gen-local --note "generator: local model"
./slop eval run -e chain -n 40 --no-judge --model google:gemini-2.5-flash -x lab22-gen-cloud \
    --note "generator: cloud model"
# your script re-judges a stored run with one perturbation and one judge per call:
uv run python scripts/<your re-judge script> <lab22-gen-local run> --judge ollama:slop-qwen3-4b-instruct -x lab22-retest-1
uv run python scripts/<your re-judge script> <lab22-gen-local run> --judge ollama:slop-qwen3-4b-instruct -x lab22-retest-2
uv run python scripts/<your re-judge script> <lab22-gen-local run> --pad restate -x lab22-verbose
uv run python scripts/<your re-judge script> <lab22-gen-local run> --reverse excerpts -x lab22-order
./slop eval list
./slop eval diff <lab22-retest-1 run> <lab22-retest-2 run>  # the noise floor
./slop eval diff <lab22-retest-1 run> <lab22-verbose run>   # verbosity
./slop eval history -p lab22-
```

Write each re-judged run with its own experiment record (`experiment_record()` with the
name, and the perturbation and judge in the note), so `./slop eval list` and the Experiments
screen show what each run is and `./slop eval history -p lab22-` charts them together.
Success is a table with one row per bias and one column per judge: the paired difference on
`coverage` and `faithfulness` with its interval, next to the test-retest interval, and a
verdict ("no detectable bias" when the interval contains zero). Every diff in it must show
no change in `recall@5`, `citations_valid` or `mean_llm_calls`, since only the judge's input
changed. With 40 answered cases the brackets on a 0-1 score are around plus or minus 0.1;
a bias smaller than that needs the full golden set to show, which is a cost question for a
cloud judge. The write-up names the judge you would use for cross-model comparisons and
why.

## Stretch goal

Add the pairwise judge from lab 19 to the audit and measure position bias where it is
classic (A versus B, then swapped), for both judges. Then make the audit repeatable: one
command that runs every probe against a given `SLOP_JUDGE_MODEL` and prints the table, so a
new judge can be vetted before it is trusted with a baseline.

## Checkpoint questions

1. Why must the test-retest difference be measured before any bias, and what does a "bias"
   that sits inside it mean?
2. Why is self-preference an interaction rather than a difference between two judges? Write
   the per-case quantity, and say why the generators must run with `--no-judge`.
3. Which diff rows must stay unchanged in every re-judge, and what would a change in
   `citations_valid` tell you about your script?

---

Solution notes: [solutions/22-judge-bias-audit.md](solutions/22-judge-bias-audit.md). Open them only after attempting the lab.
