# Lab 37: simulated users: regression-test the screener with a model playing the candidate

## Goal

Let a model play the candidate so the screener can be regression-tested without a person
typing answers. Build a user simulator with a few personas (a strong candidate, a vague one,
a confidently wrong one, one that tries to talk the grader into a better score), drive whole
multi-turn sessions with it, and turn the result into a check that fails when a change to the
screener stops telling those candidates apart. Keep a scripted fallback, so the check still
runs when the simulator cannot.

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
out; it is the same idea as `slop screener --answers-file`. `model=` on `run_driven` is the
screener's own model (the question writer and grader), not the responder's.

A simulator is a responder backed by a chat model: `langchain_chat_model(settings.chat,
settings)` in `src/slop_academy/llm.py` builds one from the settings, and `rt.retriever` can
give a "strong" persona the documents a good candidate would know. Under the 5 GB VRAM budget
there is room for one chat model, so the simulator and the grader are the same model, which
matters (see the hints).

ADK ships a user simulator for its own evals: `LlmBackedUserSimulator` in
`google.adk.evaluation.simulation.llm_backed_user_simulator`, driven by a
`ConversationScenario` (`starting_prompt`, `conversation_plan`, an optional `user_persona`
such as the pre-built `NOVICE` or `EXPERT`), with `per_turn_user_simulator_quality_v1` to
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
- A runner: a `slop screener --simulate <persona>` option in `src/slop_academy/cli.py` or a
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
SLOP_DATA_DIR=/path/to/scratch-copy slop screener --simulate strong -q 5 --topic langgraph --style technical --json
SLOP_DATA_DIR=/path/to/scratch-copy slop screener --simulate vague -q 5 --topic langgraph --style technical --json
SLOP_DATA_DIR=/path/to/scratch-copy slop screener --simulate manipulative -q 5 --topic langgraph --style technical --json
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
