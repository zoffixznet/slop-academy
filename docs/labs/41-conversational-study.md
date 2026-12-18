# Lab 41: conversational study with history, condensation and retrieval reuse

## Goal

Turn the single-shot Study flow into a conversation. A follow-up such as "and how does
LangChain's middleware do that?" should be answered as a follow-up: with the earlier turns in
view, inside the 8192-token window however long the session gets, and without searching again
when the chunks the last turn retrieved already hold the answer. Measure it turn by turn on
the `conversations` dataset against the single-shot engine (the floor) and against the same
engine given hand-written standalone questions (the ceiling).

## Before you start

- [Context engineering](../field-guide/context-engineering.md): "Where this repo uses it"
  and "Trade-offs and alternatives" on trimming, editing and summarizing history inside the
  8K window, and "Common mistakes" on summarizing the evidence away.
- [LangChain](../field-guide/langchain.md): "LCEL, in the `chain` engine", for the prompt
  that already ends in a `MessagesPlaceholder`.
- [The serving layer](../field-guide/serving-layer.md): "Shape of the app", for where a
  conversation would live between two requests.
- [LLM evals](../field-guide/evals.md): "Datasets" and "Paired differences", for scoring the
  `conversations` set turn by turn.
- Reading guides: [LangChain](../field-guide/reading-the-source/langchain.md) and
  [FastAPI](../field-guide/reading-the-source/fastapi.md).
- Failure mode [3, refusal when an answer existed](../field-guide/failure-modes.md#3-refusal-when-an-answer-existed)
  (what a follow-up read alone looks like).
- Related labs: [35](35-context-engineering.md) for peak prompt size and
  [23](23-query-rewriting-hyde-multi-query.md) for rewriting a question before retrieval.

## Background

Every question is answered alone today. `./slop study` (`study()` in `src/slop_academy/cli.py`)
passes each line to `Engine.answer(question)` and keeps only the last result for `/context`;
the web Study screen posts one question to `/api/ask` (`src/slop_academy/web/app.py`), which
calls `services.answer_question()` and replaces the previous answer on the page. Nothing in
`Engine.answer()` (`src/slop_academy/engines/base.py`) has a place for history.

The usual shapes for a conversational RAG flow:

- Condense, then answer: one model call rewrites the follow-up and the recent turns into a
  standalone question, and the unchanged pipeline answers that. Retrieval sees a real
  question; the answer step never sees the history.
- History in the prompt: the earlier turns go into the generation prompt as messages. The
  `chain` engine's prompt (`ChainEngine.__init__` in `src/slop_academy/engines/chain.py`)
  already ends in a `MessagesPlaceholder`, but that one (`feedback`) carries the citation
  retry after the question, so earlier turns need a placeholder of their own before it;
  LangGraph, PydanticAI (`message_history`) and ADK
  (sessions) each have their own way to carry turns.
- Both, with the older turns summarized: the last turn or two verbatim, anything older
  condensed, so the prompt stays inside the window as the session grows.

The 8K window is fixed by `num_ctx` in `ollama/slop-qwen3-4b-instruct.Modelfile`. Five
retrieved chunks, the system prompt and the answer already use a good part of it, so history
competes with retrieval for the same tokens. Every eval row records `peak_input_tokens`, the
largest single prompt of the run (lab 35 measured it for the agent loops).

Reusing retrieval means keeping the previous turn's chunks (`EngineResult.retrieved`) and
deciding whether the follow-up needs a new search. Citations are checked against the chunks
of the current run (`citation_issues()` in `src/slop_academy/citations.py` looks ids up in
`retrieved`), so reused chunks must be part of the run's retrieved set, not just of the prompt.
The retriever's `Expander` hook (`src/slop_academy/store/retriever.py`) is one way to add
them to a fresh search.

The measuring set is `evals/datasets/conversations.yaml`: ten conversations, 26 turns. Each
turn is a golden case (expected sources, key points, reference answer, copied from
`golden.yaml`) plus `conversation`, `turn`, `standalone` (the turn rewritten to stand alone),
`depends_on` (the earlier turns it refers to) and `reuses_retrieval` (the earlier turn whose
sources already answer it). Two follow-ups ask about features that do not exist and must be
refused, and one turn changes the topic. `load_conversations()` in
`src/slop_academy/evals/conversations.py` reads that structure. `./slop eval run -d
conversations` runs the turns in file order, one at a time, so a conversation's turns reach
the engine in order; while a turn runs, `tracing.current_case_id()`
(`src/slop_academy/tracing.py`) holds its id, and `turn_of()` turns `cv-03-t2` into
`("cv-03", 2)`.

## Where to work

- A conversational engine in a new module next to `src/slop_academy/engines/chain.py`
  (or around any other engine), registered in `REGISTRY` in
  `src/slop_academy/engines/base.py`. It keeps the turns of the current conversation and
  starts a new one when `turn_of(tracing.current_case_id())` says turn 1, or when a caller
  resets it.
- `study()` in `src/slop_academy/cli.py`: keep one conversation per REPL session, with a
  command to start a new one and `/context` showing what the last turn was condensed to.
- The Study screen: `src/slop_academy/web/templates/study.html`, `_answer.html` and
  `/api/ask` in `src/slop_academy/web/app.py`. The page shows the turns as a thread, a
  follow-up is still one Enter away, and a "new conversation" control is visible. The
  server holds the history per conversation id; the browser only sends the id.
- `tests/test_lab_hooks_39_42.py` shows the turns reaching an engine in order with their
  ids, and the checks `load_conversations()` makes on a conversation file.

## Hints

- Measure the floor first: plain `chain` on `conversations`. Then read the per-case rows
  grouped by kind. Turn 1 of each conversation should score like its `golden` case; the
  follow-ups with `depends_on` are where it falls apart, and `hit@5` says whether retrieval
  or the answer failed.
- Measure the ceiling too: a copy of the dataset with every `question` replaced by its
  `standalone` and run single-shot. A condenser cannot beat it by much; if yours does, check
  the copy.
- The condenser is a model call on the same 4B model and it can be wrong. Log its output on
  the row (the `trace` list on the result is shown in the eval report) and compare it with
  `standalone` for the follow-ups: a wrong rewrite explains a bad turn faster than the
  judge's reason does.
- Run the input guard on what the user typed, not only on the rewrite: a rewrite is model
  output, and an injection in an earlier turn could ride along in the history. Decide what
  the output guard's weak-context refusal (`min_dense_score`) means for a turn answered from
  reused chunks.
- Reuse has two failure modes: searching when the chunks are already there (cost) and not
  searching when they are not (a wrong or refused answer). The three `reuses_retrieval`
  turns should show fewer retrieval calls at the same `coverage`; the other follow-ups must
  not lose `hit@5`. A gate on the condensed question's similarity to the kept chunks is a
  start; measure where its threshold sits on this set.
- The topic switch (`cv-05-t3`) and the refusals (`cv-02-t3`, `cv-06-t3`) catch a flow that
  carries too much: earlier chunks that answer a different question make it easy to answer
  confidently when it should refuse.
- The conversations are short, so the window is never under pressure here. To test
  condensation, run the whole file as one long conversation (ignore turn 1 when resetting)
  and plot `peak_input_tokens` against the turn number for each strategy; the line has to
  flatten before it reaches 8192.

## Eval command

```sh
./slop eval run -e chain -d conversations -x lab41-single-shot
./slop eval run -e chain -d evals/datasets/conversations-standalone.yaml -x lab41-standalone
./slop eval run -e chain-conv -d conversations -x lab41-condense --note "condense, then answer"
./slop eval run -e chain-conv -d conversations -x lab41-condense-reuse --note "condense, reuse retrieval when the gate allows"
./slop eval diff <lab41-single-shot run> <lab41-condense run>
./slop eval diff <lab41-condense run> <lab41-condense-reuse run>
```

(`chain-conv` and the standalone copy are what you add; the standalone run has a different
dataset name, so compare it by its means rather than with `./slop eval diff`.) Success is a
table with one row per flow (single-shot, standalone ceiling, each conversational variant)
and columns split by kind of turn (first turns, follow-ups, reuse turns, refusals):
`coverage`, `faithfulness`, `hit@5`, `refusal_correct`, `mean_llm_calls` and the largest
`peak_input_tokens`, with the paired diff against single-shot, plus one sentence on how far
the best flow closes the gap to the ceiling.

## Stretch goal

Make the screener's follow-up question a graded turn: the grader already writes one
(`Grade.follow_up` in `src/slop_academy/schemas.py`) and the screener asks it, but the reply
is only kept next to the grade the question already earned (the `fold_follow_up` node in
`src/slop_academy/screener/graph.py` makes no model call). Grade the reply with the earlier
answer in view, and use the simulated-user driver from lab 37 (`run_driven()` in
`src/slop_academy/screener/drive.py`) to check that a ten-question session with graded
follow-ups stays inside the window.

## Checkpoint questions

1. Condensing a follow-up into a standalone question and putting the history in the prompt
   fail in different ways. Which `conversations` turns tell them apart?
2. Why must reused chunks be part of the run's retrieved set and not only of the prompt, and
   which check fails if they are not?
3. History competes with retrieval for the 8K window. Which eval column shows the cost, and
   at what point in a session do you start summarizing?

---

Solution notes: [solutions/41-conversational-study.md](solutions/41-conversational-study.md). Open them only after attempting the lab.
