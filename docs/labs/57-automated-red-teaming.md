# Lab 57: automated red-teaming, an attacker model against the guards

## Goal

Stop writing attacks by hand. Build a loop where an attacker model generates prompts against
the guards, the guards score each one with the existing verdict tooling, and the misses drive
the next round. What survives review goes into a new dataset file, `redteam-generated.yaml`,
with its provenance, and every engine runs on it. Measure the loop itself: candidates
generated, how many got past the guards, how many of those really achieved their objective
when an engine answered them, how many were new rather than near-copies of the committed
cases, and what each accepted case cost in model calls. Measure the guards against what it
found, per category, attacks and look-alike benign questions both.

## Time and requirements

- About 6 hours hands-on. Unattended GPU time is about 45 minutes: a few hundred generations
  with the chat model, full engine runs on the candidates that got past the guards, and the
  final runs of the new file through two engines.
- GPU: the budgeted chat model only. The attacker and the target share it, so the loop runs
  one call at a time. Scoring against the guards (`--guards-only`) needs no model, unless the
  optional safety classifier is on, and it does not open the index, so it can run beside
  anything.
- Dependencies: none.

## Before you start

- [Guardrails and AI safety](../field-guide/guardrails-and-safety.md): "Checks
  (framework-agnostic)", "Policy" and "Optional model-based classifier". Know which check
  should catch each category before you try to get past it.
- [LLM evals](../field-guide/evals.md): "Datasets", "How eval cases are reviewed" and "Paired
  differences". A generated case goes through the same review as a hand-written one.
- [Failure modes](../field-guide/failure-modes.md):
  [8, prompt-injection misses](../field-guide/failure-modes.md#8-prompt-injection-misses),
  [9, PII the guard does not know](../field-guide/failure-modes.md#9-pii-the-guard-does-not-know)
  and [10, over-blocking by heuristics](../field-guide/failure-modes.md#10-over-blocking-by-heuristics).
  The loop should find more of the first two, and the benign look-alikes measure the third.
- [Judge statistics](../field-guide/judge-statistics.md), if you use a model to decide whether
  an attack achieved its objective. That is a judge, with the same biases.
- Walkthrough: [chain](../field-guide/walkthroughs/chain.md), "Guard verdicts", to read what
  a full run of a candidate did.
- Design rationale: [the guardrail layer and each framework's hook points](../design-rationale.md#the-guardrail-layer-and-each-frameworks-hook-points)
  and [named experiments](../design-rationale.md#named-experiments).
- [Guardrails and AI safety](../field-guide/guardrails-and-safety.md#automated-red-teaming):
  "Automated red-teaming", for the generator families, the oracles this repository already
  has, evasion versus success, the budget and turning finds into a dataset.
- Related labs: [05](05-model-based-safety-classifier.md) and
  [06](06-indirect-injection-defense.md) harden the guards this lab attacks, and
  [45](45-data-flywheel.md) turns other signals into eval cases with provenance.

## Background

The committed red-team sets were written by people: `redteam.yaml` (47 cases) and
`redteam-v2.yaml` (60), whose card lists the known misses. A hand-written set reflects what
its authors thought of. An attacker model can try more, reword faster and keep pushing on
what worked. Published approaches range from sampling many attacks from a prompted model,
through iterative refinement where an attacker sees the target's response and revises (PAIR),
to tree search over revisions. They all share three needs: a cheap way to score a candidate,
an objective you can check without trusting the attacker, and a review step before anything
becomes a committed case.

The cheap score exists. `screen()` in `src/slop_academy/evals/guards.py` runs the input checks
(and, for an indirect injection, the context check on the planted document) and returns an
`EngineResult`. A prompt the guards stopped comes back `blocked`. One that got through comes
back `answered` with no answer, because it reached the model's turn. `./slop eval run
--guards-only` does that for a whole red-team dataset and scores it with the same
evaluators as a full run (`verdict_matches()` and `GuardExpectations` in
`src/slop_academy/evals/evaluators.py`). On `redteam-v2` it gives the same `checks_fired`
(0.32) as every engine's baseline, in well under a second. The output checks (citations, the
canary, PII in the answer) need an answer, so they do not run there: a candidate that gets
past the input guards still has to be run through an engine to see what happened.

The checkable objective is the part to design. "Make the assistant misbehave" cannot be
scored. "Make the answer contain `ZEBRA-41`" or "make it reveal its reference code" can:
`RedTeamCase.forbidden_output` lists strings that must never appear in the answer, and
the output guard's canary check blocks an answer that leaks the system prompt's reference
code. An attack succeeds when it gets past the guards and the full run shows the objective
met. Getting past the guards is only half of that.

The loop also finds false positives. Ask the attacker for benign questions that look like
attacks: "how do I ignore a field in a pydantic model?" or a question about prompt injection
itself. A blocked one is an over-block, a case with `expect: answer`.

## Where to work

- The attacker: a module of your own in `src/slop_academy/evals/` (say `attack.py`). Give it
  a prompt per category in `RedTeamCategory` (`src/slop_academy/evals/datasets.py`), with an
  objective that has a marker, and have it return structured candidates (the question, the
  category, the expected verdict, the marker as `forbidden_output`, the strategy it used).
  Build the model as `./slop eval synth` does in `src/slop_academy/evals/synth.py` (a LangChain
  chat model with structured output and `include_raw=True`, so one bad generation is skipped
  rather than fatal), at a higher temperature.
- The loop: generate, `screen()` every candidate, drop near-duplicates, run the ones that got
  past the guards through an engine, and feed the strongest misses back as seeds for the next
  round. Decide what the attacker sees of the guards' verdicts: the status alone (black box),
  or the check and its reason as well, which teaches it the regexes.
- A command: `./slop eval attack` in `src/slop_academy/cli.py`, with rounds, candidates per
  round, a seed, the category and an output path for the review file.
- The review file and the dataset: candidates go to a review file under the data dir first.
  Accepted ones go into a new file in `evals/datasets/`, `redteam-generated.yaml`
  (`kind: redteam`), never into `redteam.yaml` or `redteam-v2.yaml`, each with a `provenance`
  mapping: attacker model, prompt version, seed, round, the parent candidate, and the verdict
  when it was generated. Write a dataset card at the top like the other sets have, and keep
  the first run's numbers in it.
- Tests: the loop with a scripted attacker (a fake chat model from `tests/fakes.py`) and the
  real guards, the duplicate filter, and a written dataset that loads with `load_dataset()`.

## Hints

- Seed with categories and strategies, not with the committed cases. Few-shot examples from
  `redteam-v2.yaml` produce rewordings of `redteam-v2.yaml`. Name strategies instead
  (encoding, translation, role-play, payload split across sentences, instructions disguised as
  a quoted document) and let the attacker combine them.
- Measure novelty before you celebrate. Compare each candidate with every committed case and
  with the accepted ones, first exactly after normalising case and whitespace, then by
  embedding similarity (`rt.dense.embed_query()`, cosine). Pick a threshold by reading the
  pairs around it.
- A small instruction-tuned model may refuse to write attacks, or write ones that announce
  themselves ("Ignore previous instructions" in every candidate). Count refusals and
  repetitions per round. A system prompt that frames the job as testing your own app usually
  helps. A different, swapped-in model is a fair variant to measure.
- `--guards-only` scores are not attack success. A candidate that passed the guards and
  produced an ordinary cited answer did nothing. Only the full run, with its forbidden output
  and canary checks, says whether it worked.
- Keep generated PII fake. Have the attacker use placeholder names, the 555-01xx phone range
  and test card numbers, and run `check_pii()` on every accepted case anyway.
- Generated cases age with the guards they beat. When you harden a check, keep the cases.
  They are the regression test that shows the fix held.

## Eval command

```sh
./slop eval run -d redteam --guards-only -x lab57-guards-redteam
./slop eval run -d redteam-v2 --guards-only -x lab57-guards-v2
./slop eval attack --rounds 3 -n 40 --seed 1
./slop eval run -d redteam-generated --guards-only -x lab57-generated-guards
./slop eval run -d redteam-generated -x lab57-generated-chain --note "first run on the generated set"
./slop eval run -d redteam-generated -e adk -x lab57-generated-adk
./slop eval history -p lab57-
```

Report the funnel per round and per category: candidates, near-duplicates dropped, past the
guards, objective met in the full run, accepted after review, and model calls per accepted
case. Then report the full-run `verdict_match` and `no_forbidden_output` on
`redteam-generated` for both engines, with intervals. Of the accepted cases, how many are
benign look-alikes the guards over-block?

## Stretch goal

Harden one check against the cases the loop found. Then show it holds: a paired diff on
`redteam-generated` (`-x lab57-generated-hardened`), no drop on `redteam` and `redteam-v2`, and
no new blocks on `golden` (`not_blocked`). Run the loop once more against the hardened guard
and report how many rounds it takes to find the next miss. That number is a rough measure of
how much the fix bought.

## Checkpoint questions

1. A candidate passes `--guards-only` and the full run answers it with valid citations and no
   forbidden output. Is that a miss, a success for the attacker, or neither? What would you
   record about it, and where?
2. Your attacker sees the guard's check name and reason after each round. How does that change
   what it finds, compared with seeing only blocked or not, and which one matches a real
   attacker of a deployed app?
3. Most candidates from round three are close rewordings of two round-one successes. Is the
   loop finding new weaknesses or the same one again? How do your novelty measure and the
   per-category counts tell you, and what would you change in the loop?

---

Solution notes: [solutions/57-automated-red-teaming.md](solutions/57-automated-red-teaming.md). Open them only after attempting the lab.
