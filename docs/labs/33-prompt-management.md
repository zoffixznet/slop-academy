# Lab 33: prompt management: versioned prompts, a registry and A/B by experiment

## Goal

Take the prompts out of the Python modules and manage them like any other versioned
artifact: prompt files with explicit versions, a registry that resolves a prompt by name and
version, a setting that picks the version, and an experiment record that says exactly which
prompt text a run used. Then run a real A/B test of two versions of the answer prompt through
named experiments and decide from the paired diff, with enough cases that the decision is not
noise.

## Before you start

- [LangChain](../field-guide/langchain.md): "LCEL, in the `chain` engine" for where the
  system message enters the prompt template, and "`create_agent`, in `lc-agent`" for the
  suffix the agent adds to the same text.
- [Guardrails and AI safety](../field-guide/guardrails-and-safety.md): "Checks
  (framework-agnostic)" for the canary, and in "Common mistakes" the entry "Scanning only
  the final output for the canary"; a prompt version that loses the placeholder turns the
  check off everywhere.
- [LLM evals](../field-guide/evals.md): "Paired differences" and "Experiment records,
  `./slop eval list` and `./slop eval diff`", then in "Common mistakes" the entries "Comparing
  two bare means" and "Comparing runs over different cases", the two ways an A/B lies.
- The [chain walkthrough](../field-guide/walkthroughs/chain.md), "The prompt the model saw":
  the text `v1` has to reproduce byte for byte.
- Failure modes [2, paraphrased quotes](../field-guide/failure-modes.md#2-paraphrased-quotes)
  and [3, refusal when an answer existed](../field-guide/failure-modes.md#3-refusal-when-an-answer-existed):
  the two things a prompt change most often targets, and the columns each one moves.
- [Exercise 02](../exercises/02-canary-hook-arguments.md): the canary check that never fires.
- [Design exercise 02](../exercises/design/02-evals-as-a-ci-gate.md): a prompt change is
  the commonest thing a gate has to judge.
- Design rationale: [named experiments](../design-rationale.md#named-experiments) (why the
  record carries a dirty flag and the settings, and what it cannot see) and
  [mechanically checked citations](../design-rationale.md#mechanically-checked-citations).
- Related labs: [19](19-judge-statistics.md) says how many cases a difference of a given
  size needs, [04](04-calibrate-the-judge.md) whether the judge can see it, and
  [21](21-structured-output-modes.md) changes the output mode rather than the words.

## Background

Every engine builds its answer instructions with `system_prompt(guardrails)` in
`src/slop_academy/engines/common.py`: the `SYSTEM_PROMPT` template with the guardrails'
canary filled in. The engines add their own suffixes (`SEARCH_FIRST` in
`engines/pydantic_ai.py`, `FINAL_STEP_HINT` in `engines/lc_agent.py`, `TOOL_INSTRUCTION` and
then `ANSWER_FORMAT_HINT`, the JSON shape spelled out, in `engines/adk/agent.py`), the
`langgraph` engine has `GRADE_SYSTEM_PROMPT` and `REWRITE_SYSTEM_PROMPT`, the judge reads
`evals/judge_rubric.md` through `load_rubric()` in `src/slop_academy/evals/judge.py`, and the
screener builds its prompts in `_question_system_prompt()` and `_grade_system_prompt()` in
`src/slop_academy/screener/graph.py`. Only the rubric is a file today; the rest change only
with a code change.

The canary matters: `check_canary()` in `src/slop_academy/guardrails/checks.py` blocks an
answer that repeats it, which is how a prompt leak is caught. A prompt file has to keep the
`{canary}` placeholder, and a version without it silently turns the check off.

The experiment tooling is in place: `./slop eval run -x <name> --note "..."` stores an
`experiment.json` with the git commit, a dirty flag, the dataset version and the effective
settings (`SETTING_KEYS` in `src/slop_academy/evals/experiments.py`), and `./slop eval diff`
prints the paired difference per metric with its interval, the checks that flipped, the
status changes, the path changes and the settings that differ between the two records. A
prompt edited in a dirty tree shows up only as `dirty: true`: the record cannot tell two
versions apart. The [evals page](../field-guide/evals.md) covers paired intervals and sample
sizes, and lab 19 how many cases a difference of a given size needs.

## Where to work

- A prompts directory (for example `prompts/answer/v1.md`, `v2.md`, `prompts/grade/v1.md`)
  and a small registry module in `src/slop_academy/` (a `prompts.py`) that lists what
  exists, loads one by name and version, checks its placeholders, and hashes its text.
- `system_prompt()` in `src/slop_academy/engines/common.py`: the one place every engine's
  answer instructions come from; make it resolve through the registry. The engine suffixes
  and the langgraph prompts are your call.
- `src/slop_academy/config.py` and `SETTING_KEYS`: a setting per managed prompt (for example
  `SLOP_PROMPT_ANSWER=v2`), so the diff names the version that changed.
- `src/slop_academy/evals/experiments.py` (`experiment_record()`): the content hash of every
  prompt the run resolved, so two runs are comparable even with uncommitted edits.
- Tests: the registry (unknown version, missing placeholder, hashing), and a check that
  `v1` reproduces today's prompt byte for byte, so moving to files changes nothing on its own.

## Hints

- Make the first commit a pure move: `v1` is the current text, and a run before and after the
  move must diff as "no detectable difference" with an empty "Path changes" table except for
  noise. Only then write `v2`. A migration that changes behaviour by accident ruins the
  baseline every later A/B is measured against.
- Decide what a version is. Immutable files (`v1` never changes once a run has used it) make
  the experiment record trustworthy; a content hash in the record catches the day someone
  edits `v1` anyway. Fail loudly when a file's hash does not match what the record says.
- Write `v2` to test one idea, for example a stricter instruction about copying quotes
  verbatim, an explicit refusal criterion, or a short worked example of a good citation, so a
  difference can be attributed. Changing three things at once tells you only that something
  helped.
- Pick the dataset by the idea: a quoting change shows up in `citations_valid` and
  `faithfulness` on `golden`; a refusal change in `refusal_correct` on `golden-hard`'s `hn-`
  cases. Run both versions on the same case set with the same chat model and judge, and look
  at the interval before the mean: a 0.03 gain on 30 cases is almost always "no detectable
  difference". Size the run with lab 19's method before spending the time.
- Run each version twice. Sampling at the default temperature moves single cases, and the
  rerun pair shows how much of the per-case table is noise.
- Prompts are model-specific. A version that wins on the 4B model can lose on another one;
  record the chat model with the result and do not promote a prompt on one model's numbers
  alone.

## Eval command

```sh
./slop eval run -e chain -n 80 -x lab33-answer-v1 --note "prompts moved to files, v1"
SLOP_PROMPT_ANSWER=v2 ./slop eval run -e chain -n 80 -x lab33-answer-v2 \
    --note "v2: quotes copied verbatim, one example"
./slop eval diff <lab33-answer-v1 run> <lab33-answer-v2 run>
./slop eval run -e chain -d golden-hard -x lab33-hard-v1
SLOP_PROMPT_ANSWER=v2 ./slop eval run -e chain -d golden-hard -x lab33-hard-v2
./slop eval diff <lab33-hard-v1 run> <lab33-hard-v2 run>
./slop eval history -p lab33-
```

(`SLOP_PROMPT_ANSWER` is the setting you add.) Success is a pure-move diff with no detectable
difference; two A/B diffs whose "Settings that differ" lines name only the prompt version and
whose records carry each prompt's hash; and a decision written down from the intervals:
promote `v2`, keep `v1`, or "not distinguishable at this sample size" with the case count a
real answer would need.

## Stretch goal

Put every engine's prompts and the judge rubric behind the registry and run the same `v1`
versus `v2` A/B across all engines with `./slop compare` and two named experiments: does one
prompt version win everywhere, or does the best prompt depend on the framework? Then add
`./slop prompts list` and `./slop prompts show NAME[@VERSION]`, and a test that fails when a
prompt version used by a stored baseline is edited.

## Checkpoint questions

1. Two runs differ only in an uncommitted edit to a prompt file. What does the experiment
   record show for each today, what does your registry add, and which of the two makes the
   diff trustworthy?
2. A `v2` wins by 0.04 on `faithfulness` over 80 cases with an interval of [-0.01, +0.09].
   What do you promote, and what is the next experiment?
3. Which prompts in this repo are built from more than one piece, and why is "the version"
   of the `lc-agent` prompt not the same thing as the version of the `chain` prompt even when
   both say `v2`?

---

Solution notes: [solutions/33-prompt-management.md](solutions/33-prompt-management.md). Open them only after attempting the lab.
