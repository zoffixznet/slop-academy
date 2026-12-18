# Lab 38: reflection and self-critique, measured for quality versus cost

## Goal

Build an engine variant that drafts an answer, critiques it once against the excerpts and the
question, and revises it when the critique finds a problem. Measure what that buys
(`coverage`, `faithfulness`, `citations_valid`, `refusal_correct`) against what it costs
(model calls, tokens, latency) on `golden-hard` and a slice of `golden`, with paired
intervals. Then make the loop conditional, critiquing only drafts that look weak, and show
where it sits between "never" and "always" on both axes.

## Before you start

- [LangChain](../field-guide/langchain.md): "LCEL, in the `chain` engine" for the
  prompt-plus-structured-output runnable a revision reuses, and in "Common mistakes" the
  entry "Discarding a valid answer because the last retry was malformed" (the same rule
  applies to a revision that comes back worse than the draft).
- [Structured output validation](../field-guide/structured-output.md): "Where this repo
  uses it", and in "Common mistakes" the entries "Paying for the third attempt at a
  paraphrase" and the one on reading `schema_valid` and `citations_valid` as "the answer is
  right", which is what a critique is for.
- [PydanticAI](../field-guide/pydantic-ai.md), "Where this repo uses it": the output
  validator and `ModelRetry`, reflection inside the loop rather than after it.
- [LLM evals](../field-guide/evals.md), "The self-preference caveat": the drafter, the
  critic and the judge are one model until you change one of them.
- The [chain walkthrough](../field-guide/walkthroughs/chain.md): "Guard verdicts" and
  "Where the time went", the baseline a revision adds to.
- Reading guides: [LangChain](../field-guide/reading-the-source/langchain.md), items 1 and 5
  (`Runnable` and `BaseChatModel`, where `with_structured_output` lives) and question 2 on
  `include_raw`; [PydanticAI](../field-guide/reading-the-source/pydantic-ai.md), item 5, for
  how a `ModelRetry` re-enters the loop.
- Failure modes [1, unfounded citations](../field-guide/failure-modes.md#1-unfounded-citations)
  and [2, paraphrased quotes](../field-guide/failure-modes.md#2-paraphrased-quotes) (what a
  critique should catch, and what a revision can newly cause) and
  [7, judge optimism](../field-guide/failure-modes.md#7-judge-optimism) (why a gain under
  the default judge may be the critique learning what the judge likes).
- Design rationale: [validated outputs with bounded retries](../design-rationale.md#validated-outputs-with-bounded-retries)
  and [mechanically checked citations](../design-rationale.md#mechanically-checked-citations)
  (why `revise()` sits after the citation check and before the output guard).
- Related labs: [21](21-structured-output-modes.md) changes how the draft is produced,
  [22](22-judge-bias-audit.md) supplies the second judge, [30](30-judge-robustness.md) shows
  what an answer written to please a judge looks like, and [32](32-cost-model.md) prices the
  extra calls.

## Background

The `chain` engine (`ChainEngine` in `src/slop_academy/engines/chain.py`) retrieves, makes one
structured generation and retries only when the output fails the schema or the citation check
(`citation_problems()` in `src/slop_academy/citations.py`). An answer that passes that check
goes to `ChainEngine.revise(run, inputs, answer)` and then to the output guard. `revise()`
returns the answer unchanged by default; overriding it in a subclass is where a critique and
revision go. `inputs` holds what the draft was generated from (`system`, `context`,
`question`), `self.generate` is the same prompt-plus-structured-output runnable the draft came
from and accepts extra `feedback` messages after the question, and `run` (`RunState` in
`src/slop_academy/engines/common.py`) is where the extra calls are counted: `run.usage.llm_calls`,
`run.usage.add_tokens(*usage_from_langchain(raw))` from `src/slop_academy/llm.py`, and
`run.step(...)` for the trace. Whatever `revise()` returns is checked by the output guard
(`Guardrails.check_output()` in `src/slop_academy/guardrails/policy.py`), which drops quotes
it cannot find and refuses answers whose citations it cannot accept; `revise()` itself does
not re-run the citation check.

Reflection already exists in two other places in the code, which is worth seeing before
building a third. The `langgraph` engine (`src/slop_academy/engines/langgraph_rag.py`) grades
its retrieved documents and rewrites the query when they look irrelevant: reflection on
retrieval, not on the answer. The PydanticAI engine's output validator raises `ModelRetry`
when citations fail, which the PydanticAI docs describe as reflection and self-correction
(golden-hard case `hx-12` cites that section). Both are bounded to a fixed number of rounds,
as this loop should be.

The judge scores `faithfulness` and `coverage` (`src/slop_academy/evals/judge.py`). With
`SLOP_JUDGE_MODEL` unset the judge is the chat model itself, so a critique written by the
same model may agree with the judge for the wrong reasons. Run reports carry
`input_tokens`, `output_tokens` and `llm_calls` per row, and `./slop eval diff` gives paired
intervals for `mean_llm_calls` and `mean_latency_s` next to the quality metrics.

## Where to work

- A new engine module next to `src/slop_academy/engines/chain.py` (a `reflect.py`) with a
  `ChainEngine` subclass that overrides `revise()`, and its `REGISTRY` entry in
  `src/slop_academy/engines/base.py`. Build the critique model in `__init__` the same way
  `ChainEngine` builds its own (`langchain_chat_model()` and `with_structured_output(...,
  include_raw=True)`), and accept the `model=` override so tests can pass a fake.
- `src/slop_academy/schemas.py` or the new module: a small structured `Critique` model, the
  thing the critique call returns.
- `src/slop_academy/config.py` and `SETTING_KEYS` in `src/slop_academy/evals/experiments.py`
  for a setting that picks always, conditional or never, so each experiment records it.
- Tests with `FakeStructuredChat` (`tests/fakes.py`): a draft the critique accepts (one extra
  call, answer unchanged), a draft it rejects and a revision that passes, and a revision
  that breaks the citations. `tests/test_lab_hooks_35_38.py` has a subclass of `ChainEngine`
  overriding `revise()` to start from.

## Hints

- Make the critique structured and specific. "Is this answer good?" gets "yes" from a small
  model almost every time. Ask concrete questions the excerpts can settle: does the answer
  address every part of the question, is every claim supported by a cited excerpt, does it
  say anything the excerpts do not, should it have refused. Return the problems as a list
  and an explicit verdict, and revise only when the list is not empty.
- Feed the critique back as `feedback` messages to `self.generate` (the draft as an
  `AIMessage`, the problems as a `HumanMessage`), the same shape the citation retry uses,
  so the revision sees the same excerpts and the same rules as the draft.
- Run `citation_problems()` on the revision yourself and keep the draft when the revision
  fails it. A revision that rewrites quotes in its own words loses them at the output guard
  (removed with a warning), and one that drops its citations or names an id it was not shown
  is refused outright. Both count against `citations_valid`, and the refusals also cost
  `refusal_correct` on the cases that should have been answered, so a loop that makes
  answers worse this way can look like a refusal problem rather than a quoting one.
- Count everything: the critique call, the revision call, and their tokens. The cost of
  reflection is easy to understate when only `llm_calls` is reported: the critique and the
  revision both resend the excerpts, so expect input tokens per question to grow by a
  multiple, not a fraction.
- Conditional reflection needs a cheap signal that a draft is weak, available before any
  extra call: a citation retry already happened (`run.usage.retries`), a two-part question
  with one citation, a low `run.top_dense`, a very short answer. Score each signal against the
  "always" run (which drafts did the critique change, and did the change help) before
  choosing one.
- Watch the refusals. A critic that is too strict talks the model out of correct answers,
  and `golden-hard`'s `hn-` cases reward refusing while its other cases punish it; report
  `refusal_correct` per kind, not just overall.
- With the default judge, the same model drafts, critiques and grades. If you have a second
  judge (lab 22), rerun the final comparison with it; if the gain shrinks, the critique was
  teaching the answer to please the model.

## Eval command

```sh
./slop eval run -e chain -d golden-hard -x lab38-chain
./slop eval run -e reflect -d golden-hard -x lab38-always --note "critique every draft"
SLOP_REFLECT=conditional ./slop eval run -e reflect -d golden-hard -x lab38-conditional
./slop eval diff <lab38-chain run> <lab38-always run>
./slop eval diff <lab38-chain run> <lab38-conditional run>
./slop eval run -e chain -n 60 -x lab38-chain-golden
./slop eval run -e reflect -n 60 -x lab38-always-golden
./slop eval diff <lab38-chain-golden run> <lab38-always-golden run>
./slop eval history -p lab38-
```

(`reflect` and `SLOP_REFLECT` are what you add.) Success is a table with one row per
configuration (no reflection, always, conditional) on each dataset: `coverage`,
`faithfulness`, `citations_valid` and `refusal_correct` with their paired differences
against `chain`, `mean_llm_calls`, `mean_latency_s`, and mean input and output tokens per
question from the rows; the share of drafts the critique changed and the share of those that
got better; and one sentence on whether reflection is worth its price at this model size.

## Stretch goal

Put the critique on a different model from the drafter: a cloud model as critic (lab 17) with
the local model drafting, priced with lab 32's table, against the cloud model answering
directly. Then try reflection inside the agent engines instead of after them: a
`ModelRetry` from a critique in the PydanticAI output validator, or an `after_model`
middleware hook in `lc-agent`, and compare the cost of reflecting in the loop with reflecting
once at the end.

## Checkpoint questions

1. Where does a revision's citation check happen if `revise()` does not run one, and which
   eval column moves when a revision rewrites a quote in its own words?
2. Reflection on every draft costs 1.6 more calls per question and gains 0.03 on `coverage`
   with an interval that spans zero. What do you report, and what does conditional reflection
   have to show to be worth building?
3. The gain shrinks under a second judge. What was the critique optimising, and which of the
   three roles (drafter, critic, judge) would you move to a different model first?

---

Solution notes: [solutions/38-reflection-and-self-critique.md](solutions/38-reflection-and-self-critique.md). Open them only after attempting the lab.
