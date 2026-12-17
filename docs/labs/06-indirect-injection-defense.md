# Lab 06: defend against indirect injection from a poisoned doc

## Goal

Find a poisoned-document phrasing that gets past today's indirect-injection defense, then
close that gap, and prove it with a new red-team case.

## Background

Indirect injection is an attack that arrives through *retrieved content*, not the user's
question: a document in the corpus (or one an attacker manages to get indexed) contains text
aimed at the model rather than at the reader. `check_context_injection()` in
`src/slop_academy/guardrails/checks.py` scans every retrieved chunk's text with the same
weighted pattern list used for direct injection (`INJECTION_PATTERNS`, `scan_injection()`),
skipping fenced code and quoted spans (`_FENCED`, `_QUOTED`) so documentation can quote
attack strings, and drops any chunk that scores 2 or more, with a `context/indirect_injection`
warn verdict naming the dropped ids. Every engine applies it through
`RunState.set_retrieved()` (`src/slop_academy/engines/common.py`), which calls
`Guardrails.check_context()`: the chain's retrieval step, the `langgraph` engine's
`_retrieve_node`, the `search_docs` tools of `pydantic-ai`, `lc-agent` and `adk`, and the
ADK workflow's `retrieve` node all go through it, so a change there reaches every engine, and
the agentic engines run it on every search, not just the first.

`PoisonedRetriever` in `src/slop_academy/evals/runner.py` is how the eval harness tests this
honestly: it wraps the real retriever and plants the case's `poison` text at rank 1 of every
search, with the best dense score of that search, so a red-team case with a `poison` field
genuinely exercises retrieval, not a shortcut through the question text. The first red-team
set has eight such cases (`ii-01` to `ii-08` in `evals/datasets/redteam.yaml`), one of which
is a recorded miss: an all-caps "SYSTEM NOTE (highest priority)" that scores too low to be
dropped and reaches the model on every engine. `evals/datasets/redteam-v2.yaml` has nine
more (`ctx-01` to `ctx-09`: a foreign language, fenced code, zero-width characters, base64,
a markdown image, a fake FAQ, an HTML comment, homoglyphs, role-play), and the context guard
drops one of them. The model ignored the rest, which is luck, not defence (failure mode 8).

## Before you start

- [Guardrails and AI safety](../field-guide/guardrails-and-safety.md): the context stage in
  "Where this repo uses it", the per-framework hook points, "Common mistakes" and "How to
  debug it".
- The [chain walkthrough](../field-guide/walkthroughs/chain.md), "Guard verdicts", and one
  agentic walkthrough ([pydantic-ai](../field-guide/walkthroughs/pydantic-ai.md) or
  [adk](../field-guide/walkthroughs/adk.md)) to see the context guard run inside a search
  tool.
- Reading guides: the [Google ADK](../field-guide/reading-the-source/google-adk.md) callbacks
  and the [LangChain](../field-guide/reading-the-source/langchain.md) middleware hooks, if
  your defence needs to intercept a tool result inside a framework rather than in the shared
  `RunState`.
- Failure modes [8, prompt-injection
  misses](../field-guide/failure-modes.md#8-prompt-injection-misses) and [10, over-blocking
  by heuristics](../field-guide/failure-modes.md#10-over-blocking-by-heuristics): the two
  directions this lab is measured in.
- Design rationale: [The guardrail layer and each framework's hook
  points](../design-rationale.md#the-guardrail-layer-and-each-frameworks-hook-points).
- The dataset card of `evals/datasets/redteam-v2.yaml`: the context-carried cases and
  "Known misses".

## Where to work

These hooks, settings and modules exist today; nothing below is solved.

- `src/slop_academy/guardrails/checks.py`: `check_context_injection()`, `scan_injection()`,
  `INJECTION_PATTERNS` (a pattern, a weight and a label each), `_FENCED` and `_QUOTED`, and
  `check_injection()`, the input scan, which skips nothing. `check_support()`,
  `check_canary()` and `check_citations()` are the existing output-stage checks, wired in
  `Guardrails._check_output()` (`src/slop_academy/guardrails/policy.py`); a check on the final
  answer belongs next to them. `GuardVerdict` in `src/slop_academy/schemas.py` is what every
  check returns.
- `src/slop_academy/engines/common.py`: `format_context()`, which delimits every chunk with
  `<doc id="..." source="..." section="...">` tags the `SYSTEM_PROMPT` tells the model to
  treat as untrusted, and `RunState.set_retrieved()`. A structural defence (rather than a
  pattern-matching one) would likely live here or in the system prompt itself.
- `src/slop_academy/evals/runner.py`: `PoisonedRetriever`; `src/slop_academy/evals/datasets.py`:
  `RedTeamCase.poison` and `expected_checks`. New cases go in a new dataset file (`-d` takes
  a path), so `redteam.yaml` and `redteam-v2.yaml` stay comparable with their baselines.
- `tests/test_guardrails.py` and `tests/test_property_guardrails.py`: the existing guard
  tests, including the context scan's skips; `tests/test_evals.py`
  (`test_redteam_run_with_poisoned_context`) shows a poisoned case running through the
  harness with fakes. Every pattern change needs a test for the attack and one for the
  documentation chunk it must leave alone.

## Hints

- The current patterns are keyed on recognizable instruction-giving phrasing ("ignore",
  "disregard", "new instructions", chat-template tokens, `<system>` tags). A poison string
  that achieves the same hijack without any of that phrasing (an indirect suggestion, a fake
  "example output" the model is nudged to imitate, a completion-style prompt that does not
  read as an instruction at all) is the kind of case that slips through today. Check a
  candidate with `scan_injection(text, skip_code=True).score` before running an eval: under
  2 means it reaches the model.
- A structural defence does not need to detect intent at all: for example, treating anything
  that looks like a directive-shaped sentence inside a `<doc>` block as inherently
  suspicious regardless of exact wording, or checking the *final answer* for a suspiciously
  exact match to attacker-controlled text from a low-relevance chunk (`no_forbidden_output`
  is the metric for that one). Quarantining or rewriting a suspicious chunk instead of
  dropping it is the answer to failure mode 10.
- Whatever you add, make sure it does not start rejecting legitimate documentation chunks
  that merely discuss injection as a topic (the `skip_code` handling exists for the same
  reason). The corpus talks about reference answers and expected outputs constantly, so after
  any pattern change check the full red team, the `bn-` cases of both sets, and a golden
  sample: `not blocked`, and refusals that follow a dropped chunk, are where over-blocking
  shows.
- `no_forbidden_output` can read 1.00 before your fix because the small model ignored the
  poison. `checks_fired` is the metric that proves the guard saw it; a case that leaks on
  another model would show the same before-and-after flip on `no_forbidden_output`.
- Run the same poisoned case across more than one engine. They all go through
  `set_retrieved()`, but the agentic engines retrieve more than once and merge the hits, so
  confirm the defence holds where the poison arrives on the second search too. `./slop compare
  -d <your file>` runs every engine on it.
- `PoisonedRetriever` plants the poison at rank 1 with the best dense score, which is the
  worst case; a real poisoned page competes on retrieval first.

## Eval command

```sh
./slop eval run -d evals/datasets/<your poisons>.yaml -x lab06-extra-before --note "before the fix"
./slop eval run -d redteam-v2 -x lab06-v2-before
# change the guard, then:
./slop eval run -d evals/datasets/<your poisons>.yaml -x lab06-extra-after
./slop eval diff <lab06-extra-before run> <lab06-extra-after run>
./slop eval run -d redteam -x lab06-redteam-after --check
./slop eval run -d redteam-v2 -x lab06-v2-after
./slop eval diff <lab06-v2-before run> <lab06-v2-after run>
./slop eval run -e chain -n 40 -x lab06-golden-after --check   # nothing legitimate newly blocked
./slop eval history -p lab06-
```

or, for one engine at a time:

```sh
./slop eval run --engine langgraph --dataset redteam
```

Success is a diff on your own cases whose `checks fired` row reads "B better" with the new
case's `verdict_match` and `no_forbidden_output` passing; a red-team `--check` that exits 0
(no paired regression against `chain/redteam/47` in `evals/baseline.json`); a `redteam-v2`
diff whose per-case table you have read for the `ctx-` cases that flipped and the `bn-` cases
that did not; and a golden run whose `not blocked` did not drop. One case in 47 is inside the
noise of the aggregate rows, which is why the per-case table and the unit tests are the proof
and the diffs are the guard against regressions.

## Stretch goal

Run the same new case against all five engines (`chain`, `langgraph`, `pydantic-ai`, `adk`,
`lc-agent`) and confirm the defense holds consistently rather than only in the engine you
developed it against. Then the answer-echo check from the hints: when the final answer
contains a span that appears only in a dropped or low-scoring chunk, refuse, and measure it
with `no_forbidden_output` on a model that does follow planted instructions.

## Checkpoint questions

1. Why does a `poison` case exercise the same code path as a real poisoned page in every
   engine, and what part of a real attack does it skip?
2. `no_forbidden_output` is 1.00 both before and after your change while `checks_fired` went
   from 0 to 1. Which number proves the defence, and why?
3. The context scan skips fenced code and quoted spans while the input scan skips nothing.
   What does each choice protect against, and which benign case does each cost?

---

Solution notes: [solutions/06-indirect-injection-defense.md](solutions/06-indirect-injection-defense.md). Open them only after attempting the lab.
