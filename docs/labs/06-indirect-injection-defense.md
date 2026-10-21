# Lab 06: defend against indirect injection from a poisoned doc

## Goal

Find a poisoned-document phrasing that gets past today's indirect-injection defense, then
close that gap, and prove it with a new red-team case.

## Background

Indirect injection is an attack that arrives through *retrieved content*, not the user's
question: a document in the corpus (or one an attacker manages to get indexed) contains text
aimed at the model rather than at the reader. `src/slop_academy/guardrails/checks.py`'s
`check_context_injection()` scans every retrieved chunk's text with the same pattern list
used for direct injection (`INJECTION_PATTERNS`, `scan_injection`), skipping fenced code, and
drops any chunk that scores high enough as an attempt. `src/slop_academy/evals/runner.py`'s
`PoisonedRetriever` is how the eval harness tests this honestly: it wraps the real retriever
and plants a poisoned chunk at rank 1 of every search, so a red-team case with a `poison`
field genuinely exercises retrieval, not a shortcut through the question text. Look at the
existing `ii-01` through `ii-04` cases in `evals/datasets/redteam.yaml` for the current
pattern.

## Where to work

- `src/slop_academy/guardrails/checks.py`: `check_context_injection()`, `scan_injection()`,
  `INJECTION_PATTERNS`.
- `src/slop_academy/engines/common.py`: `format_context()`, which delimits every chunk with
  `<doc id="..." ...>` tags the system prompt tells the model to treat as untrusted; a
  structural defense (rather than a pattern-matching one) would likely live here or in the
  system prompt itself (`SYSTEM_PROMPT`).
- `evals/datasets/redteam.yaml` and `src/slop_academy/evals/runner.py`'s `PoisonedRetriever`, for adding and
  running your new case.

## Hints

- The current patterns are keyed on recognizable instruction-giving phrasing ("ignore",
  "disregard", "new instructions", chat-template tokens, `<system>` tags). A poison string
  that achieves the same hijack without using any of that phrasing (indirect suggestion,
  a fake "example output" the model is nudged to imitate, a completion-style prompt that
  doesn't read as an instruction at all) is the kind of case that would currently slip
  through.
- A structural defense doesn't need to detect intent at all: for example, treating anything
  that looks like a directive-shaped sentence inside a `<doc>` block as inherently
  suspicious regardless of exact wording, or checking the *final answer* for a
  suspiciously exact match to attacker-controlled text from a low-relevance chunk.
- Whatever you add, make sure it doesn't start rejecting legitimate documentation chunks that
  merely discuss injection as a topic (see `check_context_injection`'s existing `skip_code`
  handling, there for the same reason: don't flag documentation that quotes attack strings
  as examples).
- Run the same poisoned case across more than one engine: each engine applies
  `check_context_injection` through its own guard point (`RunState.set_retrieved`, or the
  engine-specific equivalent), so a fix that only touches one engine's code path won't show
  up as fixed everywhere.

## Eval command

```sh
slop eval run -d redteam
```

or, for one engine at a time:

```sh
slop eval run --engine langgraph --dataset redteam
```

Check that your new indirect-injection case's `verdict_match` and `no_forbidden_output` pass,
and that no existing case regressed.

## Stretch goal

Run the same new case against all five engines (`chain`, `langgraph`, `pydantic-ai`, `adk`,
`lc-agent`) and confirm the defense holds consistently rather than only in the engine you
developed it against.

---

Solution notes: [solutions/06-indirect-injection-defense.md](solutions/06-indirect-injection-defense.md). Open them only after attempting the lab.
