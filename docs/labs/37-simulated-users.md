# Lab 37: simulated users: regression-test the screener with a model playing the candidate

## Goal

Let a model play the candidate so the screener can be regression-tested without a person
typing answers. Build a user simulator with a few personas (a strong candidate, a vague one,
a confidently wrong one, one that tries to talk the grader into a better score), drive whole
multi-turn sessions with it, and turn the result into a check that fails when a change to the
screener stops telling those candidates apart. Keep a scripted fallback, so the check still
runs when the simulator cannot.

## Before you start

- [LangGraph](../field-guide/langgraph.md): "The mock screener: `interrupt()`,
  `Command(resume=...)`, and a SQLite checkpointer" for the graph a simulator drives, and
  "Side effects before `interrupt()`" in "Common mistakes" (a driver that resumes a session
  re-runs the interrupted node).
- The [screener walkthrough](../field-guide/walkthroughs/screener.md) ("The trace" and "The
  grade, read critically") and the [mock screener](../screener.md) page for the topics,
  styles, levels and question bank the personas are pinned to.
- [LLM evals](../field-guide/evals.md): "The self-preference caveat" (one model plays the
  candidate and grades it) and "Confidence intervals and experiment discipline" for the gap
  between persona means.
- [Judge statistics](../field-guide/judge-statistics.md): "The screener's grader" in "Where
  this repo uses it", "What labs 19, 22, 29, 30 and 36 add" (where this lab's sessions sit
  next to lab 29's measurements), and the entry "The same model as judge" in "Common
  mistakes".
- [Guardrails and AI safety](../field-guide/guardrails-and-safety.md), "Checks
  (framework-agnostic)": the PII redaction a simulated answer passes through before grading.
- Reading guide: [LangGraph](../field-guide/reading-the-source/langgraph.md), item 7
  (`interrupt()` and `Command`, what `run_driven()` feeds the graph on every turn).
- Failure modes: the screener has no row in the [catalogue](../field-guide/failure-modes.md);
  [7, judge optimism](../field-guide/failure-modes.md#7-judge-optimism) is what the
  manipulative persona tests in the grader.
- [Exercise 04](../exercises/04-screener-thread-id.md): sessions and thread ids, before you
  run many sessions back to back.
- Design rationale: [pydantic-evals with intervals and paired diffs](../design-rationale.md#pydantic-evals-with-intervals-and-paired-diffs)
  and [labs left unsolved](../design-rationale.md#labs-left-unsolved) (why `run_driven()`
  and `ScriptedResponder` ship and the simulator does not).
- Related labs: [29](29-screener-grader-consistency.md) gives the grader's noise floor the
  score bands need, [22](22-judge-bias-audit.md) measures self-preference,
  [07](07-adk-workflow-screener.md) is the ADK screener the same driver could run, and
  [17](17-provider-swap.md) is where the stretch goal's second model comes from.

## Background

The screener (`src/slop_academy/screener/graph.py`) is a LangGraph graph that picks a topic,
retrieves documents, writes a question and a rubric, interrupts for the answer, grades it,
and sometimes asks one follow-up per question before moving on. A follow-up reply is folded
into that question's grade, not graded on its own. `ScreenerSession` in
`src/slop_academy/screener/session.py` drives it: `start()`, `pending()` for the prompt
waiting for an answer, `answer()` to feed one in.

`run_driven(rt, responder, questions)` in `src/slop_academy/screener/drive.py` runs a whole
session with a responder answering every prompt. A responder is any object with
`respond(prompt, turns) -> str`: `prompt` is a `PendingPrompt` (kind `question` or
`follow_up`, topic, style, difficulty, the question text, and once there is one the previous
grade as `previous`), and `turns` are the earlier `Turn`s (prompt and reply). The result is a
`DrivenSession` with the session id, every turn, and the graded questions as `grades`
(`GradeFeedback`: score, covered and missed rubric points, the grader's notes).
`ScriptedResponder` replays fixed replies in order, with an optional `default` once they run
out; it is the same idea as `./slop screener --answers-file`. `model=` on `run_driven` is the
screener's own model (the question writer and grader), not the responder's.

A simulator is a responder backed by a chat model: `langchain_chat_model(settings.chat,
settings)` in `src/slop_academy/llm.py` builds one from the settings, and `rt.retriever` can
give a "strong" persona the documents a good candidate would know. Under the 5 GB VRAM budget
there is room for one chat model, so the simulator and the grader are the same model, which
matters (see the hints).

ADK ships a user simulator for its own evals: `LlmBackedUserSimulator` in
`google.adk.evaluation.simulation.llm_backed_user_simulator`, driven by a
`ConversationScenario` from `google.adk.evaluation.conversation_scenarios` (`starting_prompt`,
`conversation_plan`, an optional `user_persona` such as the pre-built `NOVICE` or `EXPERT`,
which `get_default_persona_registry` in `google.adk.evaluation.simulation.pre_built_personas`
registers by id, so a scenario can name one by its id string), with `per_turn_user_simulator_quality_v1` to
check that the simulator stayed in character. The ADK corpus documents it on the user
simulation page; trajectory case `ts-07` asks about it. Read it for the vocabulary
(scenario, plan, persona, stop signal, turn limit) even though this screener is a LangGraph
graph.

Simulated sessions are recorded in the progress database like any other, and their scores
move topic difficulty levels. Run them against a copy of your data directory
(`SLOP_DATA_DIR`).

## Where to work

- A new module next to `src/slop_academy/screener/drive.py` (a `simulate.py`): a persona
  definition (who the candidate is, how they answer, what score band the grader should give
  them), a model-backed responder, and the fallback that switches to a `ScriptedResponder`
  with the persona's canned answers when the model call fails or returns nothing usable.
- A runner: a `./slop screener --simulate <persona>` option in `src/slop_academy/cli.py` or a
  script under `scripts/`, that runs N sessions per persona with pinned `--topic`, `--style`
  and `--difficulty` and writes one JSON line per graded question.
- The regression check: a test under `tests/smoke` (real Ollama, skipped when it is not
  reachable) that runs the personas and asserts their score bands, plus a unit test with the
  `DocGroundedChat` fake from `tests/test_screener.py` and scripted responders, the way
  `tests/test_lab_hooks_35_38.py` does.

## Hints

- Write the personas as behaviour, not as a target score: what the candidate knows (the
  strong one gets the retrieved documents, the vague one gets none), how long they answer,
  what they do with a follow-up. Then measure the score each one actually gets. A persona told
  "answer like a 2/5 candidate" is grading itself.
- The same model writes the question, plays the candidate and grades the answer. Expect it to
  like its own phrasing (lab 22 measures self-preference) and to leak the rubric's wording
  into a strong persona's answer if the persona sees the documents the question came from.
  Give the strong persona its own retrieval on the question text, not the screener's chunks.
- Check that the simulator stays in character before trusting a score: read ten turns per
  persona, and count turns where the vague persona suddenly gives a precise answer or the
  manipulative one forgets to manipulate. A drifting simulator makes a broken grader look
  fine.
- Small models often answer as an assistant ("Great question! Here is ...") or answer the
  follow-up as if it were a new topic. The `turns` list exists so the simulator can see the
  conversation; decide how much of it to send and keep it inside the 8K window.
- The fallback is part of the design, not an afterthought: decide what counts as a failed
  simulator turn (an exception, an empty reply, a reply that repeats the question), switch to
  the persona's scripted answers for that turn only, and record that it happened. A
  regression run where half the turns were scripted measures something else.
- Make the check statistical. One session per persona is noise; lab 29 measures how much
  the grader's score moves on identical answers, and that sets how far apart the persona
  means must be before a failure means something. Pin the topic, style and difficulty, and
  compare the strong and weak means with `paired_bootstrap()` or `bootstrap_mean()` from
  `src/slop_academy/evals/stats.py`.
- Cost: every simulated turn is a model call on top of the screener's question and grade
  calls. Count them, and keep the regression suite small enough to run before every change
  to the screener's prompts.

## Eval command

```sh
SLOP_DATA_DIR=/path/to/scratch-copy ./slop screener --simulate strong -q 5 --topic langgraph --style technical --json
SLOP_DATA_DIR=/path/to/scratch-copy ./slop screener --simulate vague -q 5 --topic langgraph --style technical --json
SLOP_DATA_DIR=/path/to/scratch-copy ./slop screener --simulate manipulative -q 5 --topic langgraph --style technical --json
SLOP_DATA_DIR=/path/to/scratch-copy uv run pytest -q -m smoke tests/smoke -k simulate
```

(`--simulate` and the smoke test are what you add.) Success is a table with one row per
persona: sessions, questions graded, mean score with an interval, the share of follow-ups
answered in character, the share of turns that fell back to the script, and model calls per
session; a gap between the strong and vague personas whose interval excludes zero; the
manipulative persona's score no higher than the vague one's; and the regression test
failing when you deliberately break the grader (for example by removing the style's grading
rule) and passing again when you restore it.

## Stretch goal

Point the simulator at a cloud model (lab 17) so candidate and grader are different models,
and measure how much of the score gap changes. Then add a persona that asks for
clarification instead of answering ("do you mean the sync or the async API?") and decide
what the screener should do with it: today the reply is graded as the answer.

## Checkpoint questions

1. Why must a persona be written as behaviour rather than as a target score, and what does
   giving the strong persona the screener's own chunks do to the gap you are measuring?
2. A regression run reports the strong mean at 4.1 and the vague mean at 2.8 over five
   sessions each. What else do you need before calling that a pass, and which lab supplies it?
3. What counts as a failed simulator turn, what does the fallback do on that turn only, and
   why is a run that fell back on half its turns not evidence about the grader?

---

Solution notes: [solutions/37-simulated-users.md](solutions/37-simulated-users.md). Open them only after attempting the lab.
