# Solution 05: the judge rubric was rewritten to reward length

## Diagnosis path

1. **Separate judged metrics from computed ones.** Retrieval metrics (`hit@k`, `mrr`) and the
   mechanical checks (`citations_valid`, `refusal_correct`) did not move; only `faithfulness`
   and `coverage` did. Those two come from one place: `JudgeEvaluator` in
   `src/slop_academy/evals/judge.py`.
2. **List the judge's inputs.** The judge model (`SLOP_JUDGE_MODEL`, recorded in the run's
   settings, unchanged), the prompt (`judge_prompt()`: question, excerpts, answer, key points)
   and the instructions (`instructions()`, which falls back to `load_rubric()`, which reads
   `evals/judge_rubric.md`). The settings diff is empty, the prompt code did not change, so read
   the rubric.
3. **Read the rubric as the judge would.** Three edits, each plausible on its own:
   - the opening no longer says "Do not reward length, confident tone or formatting";
   - faithfulness 5 now also requires that "the answer is thorough", and 4 is "brief or leaves
     out detail", so the scale grades length as well as support;
   - coverage now credits "a longer answer that discusses the area of a key point in depth"
     even when the point is not stated, and the length bias was dropped from "Known biases".
4. **Confirm with a controlled probe.** Re-judge the same stored answers twice, once as written
   and once padded with a restatement of their own excerpts (no new facts, no key points). With
   the defect, padding raises both scores; on the clean rubric the difference stays inside the
   judge's retest noise.

With history, `git log -p -- evals/judge_rubric.md` is the first command to run once step 2
points at the rubric.

## Root cause

The rubric is the judge's program. Its edits told the judge to fold thoroughness into
faithfulness and to give coverage credit for discussing a topic rather than stating the point,
which rewards length directly. LLM judges already lean toward longer answers; the old rubric
pushed against that bias, the new one pushed with it.

## Fix

Restore `evals/judge_rubric.md`: faithfulness levels about support only, coverage requiring
that the point is stated ("only hinted at" is not covered), the explicit instruction not to
reward length, tone or formatting, and the length bias listed under "Known biases".

Then make the next rubric change visible: record a hash of the judge's instructions in each
run's experiment record (`experiment_record()` in `src/slop_academy/evals/experiments.py`
already records settings, git state and dataset hashes) and show it in `./slop eval diff`, so a
rubric change appears next to a model change instead of looking like nothing changed.

## Why the suite missed it

No unit test can measure a judge's bias without a model. The regression test,
`test_judge_rubric_does_not_reward_length` in `tests/test_invariants.py`, is a lint: it checks
the rubric still tells the judge not to reward length and that no faithfulness level mentions
thoroughness, detail or length. The measurement itself is the verbosity probe from lab 22, run
whenever the rubric or the judge model changes.

## Takeaways

- A judged metric moves when the judge changes. Treat the rubric and the judge model as part of
  the experiment configuration.
- When every engine improves at once, suspect the ruler.
