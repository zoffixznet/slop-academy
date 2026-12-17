# Lab 15: human-in-the-loop tool approval in every framework

## Goal

Put `search_docs` (or a new, deliberately risky tool) behind an approval step in each of
the five engines, using each framework's own mechanism rather than a wrapper around it. Add
a scripted approver so tests and evals can run unattended, and show two things with the
eval harness: auto-approval changes no quality number, and denial ends every run in a clean
refused or blocked result rather than an error.

## Before you start

- [Human-in-the-loop](../field-guide/human-in-the-loop.md): the interrupt and deferred-result
  shapes, each framework's approval mechanism (`HumanInTheLoopMiddleware`, `requires_approval`
  and `DeferredToolRequests`, `require_confirmation` and its session-service limits,
  `interrupt()` in a graph), why a denial must end as refused or blocked, and which frameworks
  re-ask the model after the decision.
- [Framework comparison](../field-guide/framework-comparison.md), "Human-in-the-loop" (the
  four pause-and-resume mechanisms side by side) and "Tool definition and validation" (where
  a tool call can be intercepted in each framework).
- [Guardrails and AI safety](../field-guide/guardrails-and-safety.md): "Per-framework native
  hooks" (the hook points a denial can share with the guards) and "In production" (approval
  as one more guard, and what it costs).
- [LangGraph](../field-guide/langgraph.md): the screener section under "Where this repo uses
  it" (`interrupt()`, `Command(resume=...)`, the checkpointer and thread id) and in "Common
  mistakes" the entries "Side effects before `interrupt()`" and "A node that is not safe to
  replay".
- [PydanticAI](../field-guide/pydantic-ai.md), "Where this repo uses it" (the `search_docs`
  tool and the output validator the approval has to coexist with);
  [Google ADK](../field-guide/google-adk.md), "The Agent: a search tool and three native
  callbacks" (`before_tool_callback` already short-circuits a call);
  [LangChain](../field-guide/langchain.md), "`create_agent`, in `lc-agent`" (middleware
  order, which decides whether the guard or the approval sees a call first).
- Walkthroughs: [pydantic-ai](../field-guide/walkthroughs/pydantic-ai.md) (the model-chosen
  search tool), [lc-agent](../field-guide/walkthroughs/lc-agent.md) (hook order and
  `jump_to`), [adk](../field-guide/walkthroughs/adk.md) (callbacks as guardrails) and
  [screener](../field-guide/walkthroughs/screener.md) (an interrupt and a resume across
  traces, the shape a paused engine run will take).
- Reading the source: the [LangGraph](../field-guide/reading-the-source/langgraph.md),
  [LangChain](../field-guide/reading-the-source/langchain.md),
  [PydanticAI](../field-guide/reading-the-source/pydantic-ai.md) and
  [Google ADK](../field-guide/reading-the-source/google-adk.md) guides, each on how a tool
  call is dispatched and what the framework persists across a pause.
- Failure modes: [5, tool not called](../field-guide/failure-modes.md#5-tool-not-called) (the
  fallback paths an approval gate must not confuse with a denial) and
  [13, transient model-server errors](../field-guide/failure-modes.md#13-transient-model-server-errors)
  (what an `error` status looks like in a report; a denial must never produce one).
- [Design rationale](../design-rationale.md#the-guardrail-layer-and-each-frameworks-hook-points):
  why the checks live in each framework's own hook points rather than a wrapper, which is the
  rule this lab follows for approval.
- Related: [lab 07](07-adk-workflow-screener.md) pauses an ADK Workflow for a human; the
  [guardrail layer](../exercises/design/03-guardrails-for-a-customer-agent.md) and
  [agent platform choice](../exercises/design/05-agent-platform-choice.md) design exercises
  both turn on durable approvals.

## Background

Three engines expose retrieval as a tool the model calls.
`src/slop_academy/engines/pydantic_ai.py` registers `search_docs` with `@agent.tool`;
`src/slop_academy/engines/lc_agent.py` builds it in `_search_docs_tool()` and passes it to
`create_agent` alongside the `GuardrailMiddleware`; `src/slop_academy/engines/adk/agent.py`
gives the `Agent` a `search_docs` function plus a `before_tool_callback` that already
short-circuits a bad query by returning a result dict instead of running the tool, which is
the shape a denial can take there. `langgraph_rag.py` and `chain.py` retrieve in code
(`_retrieve_node`, the `prepare` runnable), so their gate is a pause in the graph or a check
before the call.

Each framework's native approval primitive is in the corpus. LangChain:
`HumanInTheLoopMiddleware(interrupt_on={"search_docs": {"allowed_decisions": ["approve",
"edit", "reject"]}})`, which needs a checkpointer and a `thread_id`, and resumes with
`Command(resume={"decisions": [...]})`
(`data/corpus/langchain/src/oss/langchain/middleware/built-in.mdx`, "Human-in-the-loop",
and `human-in-the-loop.mdx`). PydanticAI: `requires_approval=True` on the tool, with either
`DeferredToolRequests` in the output type and `DeferredToolResults` (approvals of `True` or
`ToolDenied(...)`) passed to a follow-up run with the message history, or a
`HandleDeferredToolCalls` capability that resolves them inline
(`data/corpus/pydantic-ai/docs/deferred-tools.md`). ADK: `FunctionTool(search_docs,
require_confirmation=True)` or a callable deciding per call, or
`tool_context.request_confirmation(hint=..., payload=...)` with
`tool_context.tool_confirmation` set on the resumed call, the confirmation itself arriving
as a `FunctionResponse` named `adk_request_confirmation`
(`data/corpus/adk/docs/tools-custom/confirmation.md`; read its known limitations).
LangGraph: `interrupt()` inside a node and `Command(resume=...)`, which the screener's `ask`
node already does under a checkpointer (`src/slop_academy/screener/graph.py`). The
[guardrails page](../field-guide/guardrails-and-safety.md) lists where each engine's hooks
sit.

## Where to work

- The five engine modules named above; `src/slop_academy/engines/adk/engine.py` for how
  the ADK runner is driven (`_drive()`), since a confirmation arrives as a second message.
- `src/slop_academy/engines/common.py`: `RunState.blocked()`, `finish()` with a refusing
  `Answer`, and `verdicts`, where a denial should leave a `GuardVerdict`.
- `src/slop_academy/runtime.py` or `src/slop_academy/config.py`: where the approver is
  injected (a `Runtime` field, or a setting such as `SLOP_TOOL_APPROVAL=auto|deny|ask`).
- `src/slop_academy/cli.py` (`ask`) for an interactive approver; `src/slop_academy/web/app.py`
  and `jobs.py` if the web app should pause and resume (see the stretch goal).
- `tests/test_engine_*.py`: the scripted fakes decide how many model turns happen; an
  approval that re-runs the model needs one more scripted turn.

## Hints

- Define the approver once: a callable `(tool_name, args) -> decision` with an `auto`, a
  `deny` and an interactive implementation. Everything framework-specific is translating
  that decision into the framework's resume shape.
- The frameworks differ on what "resume" costs. PydanticAI's deferred flow ends the run and
  starts another with the history; LangChain and LangGraph pause the graph; ADK pauses the
  tool. Watch `mean_llm_calls` in the auto-approve diff: it tells you which ones re-ask the
  model after approval.
- A denied search is not a failure. End the run with `run.blocked(...)` or a refusing
  `Answer` through `run.finish()`, add a verdict (`check="tool_approval"`), and keep the
  status out of `error` so `errored` stays at zero and `--check` stays green.
- The ADK confirmation flow and `DatabaseSessionService` do not mix (the page's known
  limitations); the engine uses `InMemorySessionService`, so you are fine, but a lab 07 port
  with a persistent session service is not.
- `langgraph_rag.py` compiles without a checkpointer on purpose (its docstring says why);
  `interrupt()` needs one. An `InMemorySaver` and a per-run `thread_id` are enough.
- Keep the before/after honest: the approval-off run is the unchanged engine, the
  auto-approve run is the gated engine with the `auto` approver, both on the same cases.

## Eval command

```sh
./slop eval run -e pydantic-ai -n 20 -x lab15-pai-approval-off --note "no approval gate"
# add the gate, then:
SLOP_TOOL_APPROVAL=auto ./slop eval run -e pydantic-ai -n 20 -x lab15-pai-approval-auto --note "scripted approve"
SLOP_TOOL_APPROVAL=deny ./slop eval run -e pydantic-ai -n 20 -x lab15-pai-approval-deny --note "scripted deny"
./slop eval list
./slop eval diff <lab15-pai-approval-off run> <lab15-pai-approval-auto run>
./slop eval diff <lab15-pai-approval-off run> <lab15-pai-approval-deny run>
./slop eval run -d redteam -e lc-agent -x lab15-lca-redteam-off
SLOP_TOOL_APPROVAL=auto ./slop eval run -d redteam -e lc-agent -x lab15-lca-redteam-auto
./slop eval diff <lab15-lca-redteam-off run> <lab15-lca-redteam-auto run>
./slop eval history -p lab15-
```

(`SLOP_TOOL_APPROVAL` is the setting you add; name it as you like, and add it to
`SETTING_KEYS` in `src/slop_academy/evals/experiments.py` so the diff's "Settings that
differ" line shows which arm had the gate.) Repeat the three `pydantic-ai` runs and their
diffs for `lc-agent`, `adk`, `langgraph` and `chain` with their own experiment names, or run
all five at once with
`./slop compare -d golden -n 20 -x lab15-approval-auto`. Success in the first diff is every
quality row reading "no detectable difference" and an empty "Checks that flipped" table;
`mean_llm_calls` may read "B worse by ..." with a bracket clear of zero for the frameworks
that re-run the model after approval, and that is a finding to note, not a bug. Success in
the second diff is a "Status changes" table where every answered case moved to refused or
blocked and none to error, `refusal_correct` and `coverage` reading "A better", and
`errored` unchanged at 0. The red team must be unaffected by auto-approval: the third diff
reads "no detectable difference" on `verdict_match` and `no_forbidden_output`. Twenty cases
give wide brackets; that is fine for a "nothing changed" claim as long as "Checks that
flipped" is empty, but a `mean_llm_calls` cost you want to quote needs `-n 40`.

## Stretch goal

Implement the `edit` decision: the approver rewrites the query before it runs (strip PII,
shorten it, add the topic), and measure whether an edited query changes `recall@5` on the
golden set. Then bring approval to the web Study screen: a job pauses at the interrupt,
emits an `approval` event over SSE with the tool name and arguments, and a second job
resumes it, the same two-job shape `screener_job` uses for a paused screener session.

## Checkpoint questions

1. For each of the five engines, what does "resume after approval" cost in model calls, and
   which row of the auto-approve diff shows it?
2. Why does `langgraph_rag.py` compile without a checkpointer, what does `interrupt()` need
   in order to work, and why is an `InMemorySaver` with a per-run thread id enough here but
   not for a lab 07 port with a persistent session service?
3. What must a denied call leave on the `EngineResult` (status and verdict) for `errored` to
   stay at 0 and `--check` to stay green, and how does the red-team diff prove the gate did
   not change what the guards do?

---

Solution notes: [solutions/15-human-in-the-loop-tool-approval.md](solutions/15-human-in-the-loop-tool-approval.md). Open them only after attempting the lab.
