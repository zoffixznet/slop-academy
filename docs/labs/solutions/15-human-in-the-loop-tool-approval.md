# Lab 15 solution notes: human-in-the-loop tool approval in every framework

Open this only after attempting [the lab](../15-human-in-the-loop-tool-approval.md).

## Approach

Every engine asks the same question before it searches the corpus: may `search_docs` run with
these arguments? So the answer is defined once, as an `ApprovalDecision` (`approve`, `deny` or
`edit` with replacement arguments) produced by an `Approver`, a plain callable from
`(tool name, arguments)` to a decision. `SLOP_TOOL_APPROVAL=off|auto|deny|ask` picks one:
`auto` approves everything, `deny` refuses everything (both scripted, so evals and tests run
unattended), `ask` prompts on the terminal, and `off` (the default) installs no approver at
all. The runtime carries it, every `RunState` gets it, and `RunState.approve_tool()` is the
one place a decision is turned into a `tool_approval` guard verdict on the run.

What differs per engine is only how the question gets asked, and that is where each
framework's own primitive goes. `chain` retrieves in code, so its gate is a check in front
of the call. `langgraph` gets an `approve_retrieval` node that calls `interrupt()` before
every retrieval round; the graph compiles with an `InMemorySaver` when an approver exists,
`answer()` asks the approver at each pause and resumes with `Command(resume=...)`. `lc-agent`
adds LangChain's `HumanInTheLoopMiddleware` for `search_docs` plus a checkpointer, and
resumes with `Command(resume={"decisions": [...]})`. `pydantic-ai` registers the tool with
`requires_approval=True` and resolves the deferred call inline with a `HandleDeferredToolCalls`
capability, mapping the decision to `True`, `ToolApproved(override_args=...)` or
`ToolDenied(...)`. `adk` wraps the tool in `FunctionTool(search_docs, require_confirmation=True)`;
the model's call becomes an `adk_request_confirmation` function call and the agent node
waits, so `_drive()` reads those requests off the event stream, asks the approver, and sends
the decisions back as `FunctionResponse` parts on the same session. The ADK workflow's own
`retrieve` node is code, so it checks like `chain` does.

Two rules make the result comparable across engines. With the gate off, nothing changes: no
checkpointer, no deferred tool, no verdict, so the "before" run is the unchanged engine. And a
denial ends the run with `run.denied()`, which is `run.blocked()` with a fixed message: status
`blocked`, never `error`, after whatever extra model turn the framework's own rejection path
costs (LangChain and PydanticAI both hand the rejection to the model as a tool result and let
it speak once more; LangGraph and the ADK retrieve node stop before any model call).

## The code

`src/slop_academy/approval.py`, the shared decision and the approvers:

```python
Action = Literal["approve", "deny", "edit"]

@dataclass(frozen=True)
class ApprovalDecision:
    action: Action
    args: dict[str, Any] | None = None  # replacement arguments for "edit"
    reason: str = ""

    @property
    def approved(self) -> bool:
        return self.action != "deny"

    def arguments(self, original: dict[str, Any]) -> dict[str, Any]:
        if self.action == "edit" and self.args is not None:
            return {**original, **self.args}
        return original

Approver = Callable[[str, dict[str, Any]], ApprovalDecision]

def auto_approver(tool, args): return ApprovalDecision("approve", reason="auto")
def deny_approver(tool, args): return ApprovalDecision("deny", reason="denied by policy")

class ConsoleApprover:
    """Prompts `approve search_docs(query='...')? [a]pprove / [d]eny / [e]dit:`. Without a
    terminal it denies, so a stray `ask` setting cannot hang a server."""

def approver_from_settings(settings) -> Approver | None:
    return {"off": None, "auto": auto_approver, "deny": deny_approver}.get(
        settings.tool_approval, ConsoleApprover()
    )
```

`src/slop_academy/config.py` gets `tool_approval: Literal["off", "auto", "deny", "ask"] = "off"`,
`"tool_approval"` joins `SETTING_KEYS` in `src/slop_academy/evals/experiments.py` so a diff lists
it under "Settings that differ", and `Runtime` in `src/slop_academy/runtime.py` gains
`approver: Approver | None = None`, set by `build_runtime()` from `approver_from_settings()`.
Tests hand any callable to `dataclasses.replace(runtime, approver=...)`.

`src/slop_academy/engines/common.py`, the bookkeeping every engine shares:

```python
REFUSAL_TOOL_DENIED = (
    "The documentation search this question needs was not approved, so I can't answer it."
)

@dataclass
class RunState:
    ...
    approver: Approver | None = None
    tool_denied: bool = False

    def approve_tool(self, tool: str, args: dict[str, Any]) -> ApprovalDecision:
        if self.approver is None:
            return ApprovalDecision("approve")  # gate off: nothing recorded
        self.step("tool_approval")
        decision = self.approver(tool, dict(args))
        if decision.action == "deny":
            self.tool_denied = True
            status, reason = "block", f"{tool}(...) denied: {decision.reason}"
        elif decision.action == "edit":
            status, reason = "warn", f"{tool}(...) edited to {decision.arguments(args)!r}"
        else:
            status, reason = "pass", f"{tool}(...) approved"
        self.verdicts.append(GuardVerdict(check="tool_approval", stage="context", status=status, reason=reason))
        return decision

    def denied(self) -> EngineResult:
        return self.blocked(REFUSAL_TOOL_DENIED)
```

`chain` (`src/slop_academy/engines/chain.py`): a check in front of the retriever call. The
edited decision changes the search query, not the question the model is asked.

```python
approval = run.approve_tool("search_docs", {"query": run.clean_question})
if not approval.approved:
    return run.denied()
query = approval.arguments({"query": run.clean_question})["query"]
prepared = self.prepare.invoke({"question": query, "run": run})
```

`langgraph` (`src/slop_academy/engines/langgraph_rag.py`): a node that pauses, and an
`answer()` that resumes. The node sits between the input guard and `retrieve`, and
`rewrite_query` routes back through it, so every retrieval round is approved separately.

```python
def _approve_retrieval_node(self, state, runtime):
    run = _run(runtime)
    if run.approver is None:
        return {}
    request = {"tool": "search_docs", "args": {"query": state["query"]}}
    decision = ApprovalDecision(**interrupt(request))  # raises on the first pass, returns on resume
    if not decision.approved:
        return {"result": run.denied()}
    return {"query": decision.arguments(request["args"])["query"]}

# edges: INPUT_GUARD -ok-> APPROVE_RETRIEVAL -ok-> RETRIEVE, APPROVE_RETRIEVAL -blocked-> END,
# REWRITE_QUERY -> APPROVE_RETRIEVAL

# __init__: interrupt() needs a checkpointer; only pay for one when there is an approver
self._saver = InMemorySaver() if rt.approver is not None else None
self._graph = _build_graph(...).compile(checkpointer=self._saver)

def answer(self, question):
    run = RunState(self.name, question, self.rt.guardrails, approver=self.rt.approver)
    config = {"recursion_limit": RECURSION_LIMIT}
    if self._saver is not None:
        config["configurable"] = {"thread_id": uuid4().hex}
    try:
        state = self._graph.invoke(GraphState(), config=config, context=RunContext(run))
        while state.get("__interrupt__"):
            request = state["__interrupt__"][0].value
            decision = run.approve_tool(request["tool"], request["args"])
            state = self._graph.invoke(Command(resume=asdict(decision)), config=config, context=RunContext(run))
    finally:
        if self._saver is not None:
            self._saver.delete_thread(config["configurable"]["thread_id"])
    return state["result"]
```

`lc-agent` (`src/slop_academy/engines/lc_agent.py`): the native middleware, and one method
that drives every pause of an agent turn.

```python
if run.approver is not None:
    middleware.append(HumanInTheLoopMiddleware(
        interrupt_on={"search_docs": {"allowed_decisions": ["approve", "edit", "reject"]}}))
    checkpointer = InMemorySaver()
agent = create_agent(model=..., tools=..., middleware=middleware,
                     response_format=ToolStrategy(Answer), checkpointer=checkpointer)

def _invoke(self, agent, run, messages):
    config = {"configurable": {"thread_id": uuid4().hex}}
    result = agent.invoke({"messages": messages}, config=config)
    while result.get("__interrupt__"):
        if run.tool_denied:
            return result  # the model asked again after a rejection; one refusal is the answer
        decisions = []
        for request in result["__interrupt__"][0].value["action_requests"]:
            decision = run.approve_tool(request["name"], request["args"])
            if decision.action == "deny":
                decisions.append({"type": "reject", "message": decision.reason})
            elif decision.action == "edit":
                decisions.append({"type": "edit", "edited_action":
                                  {"name": request["name"], "args": decision.arguments(request["args"])}})
            else:
                decisions.append({"type": "approve"})
        result = agent.invoke(Command(resume={"decisions": decisions}), config=config)
    return result

# in answer(), right after each turn:
if run.tool_denied:
    return run.denied()

# and the engine's own fallback search (the model answered without searching) asks too:
if structured is None and not run.retrieved:
    run.step("fallback_search")
    args = {"query": run.clean_question}
    decision = run.approve_tool("search_docs", args)
    if not decision.approved:
        return run.denied()
    self._search_docs_tool(run, by="engine")(decision.arguments(args)["query"])
```

`pydantic-ai` (`src/slop_academy/engines/pydantic_ai.py`): a deferred tool resolved inline.

```python
def _resolve_approvals(ctx: RunContext[Deps], requests: DeferredToolRequests) -> DeferredToolResults:
    approvals = {}
    for call in requests.approvals:
        if ctx.deps.run.tool_denied:  # asked again after a denial: refuse without asking
            approvals[call.tool_call_id] = ToolDenied(REFUSAL_TOOL_DENIED)
            continue
        args = call.args_as_dict()
        decision = ctx.deps.run.approve_tool(call.tool_name, args)
        if decision.action == "deny":
            approvals[call.tool_call_id] = ToolDenied(decision.reason or "The tool call was denied.")
        elif decision.action == "edit":
            approvals[call.tool_call_id] = ToolApproved(override_args=decision.arguments(args))
        else:
            approvals[call.tool_call_id] = True
    return requests.build_results(approvals=approvals)

agent = Agent(model, deps_type=Deps, output_type=[ToolOutput(Answer), str], ...,
              capabilities=[HandleDeferredToolCalls(handler=_resolve_approvals)] if gated else [])

@agent.tool(requires_approval=gated)
async def search_docs(ctx: RunContext[Deps], query: str) -> str: ...

@agent.output_validator
async def validate_output(ctx, output):
    if ctx.deps.run.tool_denied:
        return output  # do not push the model to search again; answer() ends the run as blocked
    ...
```

`gated` is `rt.approver is not None`, decided once in the engine's `__init__`. In `answer()`,
`if run.tool_denied: return run.denied()` comes before the prose structuring and before both
fallbacks in the `UsageLimitExceeded` and `UnexpectedModelBehavior` branches, and the
`UnexpectedModelBehavior` branch's own fallback search (the model never searched) goes through
`run.approve_tool()` exactly like the `lc-agent` one above.

`adk` (`src/slop_academy/engines/adk/agent.py` and `engine.py`): the confirmation round trip.

```python
# agent.py
def search_docs(query: str, tool_context: ToolContext) -> dict:
    confirmation = tool_context.tool_confirmation
    if confirmation is not None and isinstance(confirmation.payload, dict):
        query = str(confirmation.payload.get("query") or query)  # an "edit" travels in the payload
    ...

tools=[FunctionTool(search_docs, require_confirmation=engine.rt.approver is not None)]

def retrieve(ctx, node_input: str) -> Event:
    decision = engine.run.approve_tool("search_docs", {"query": node_input})
    if not decision.approved:
        return Event(route="denied", output=REFUSAL_TOOL_DENIED)
    query = decision.arguments({"query": node_input})["query"]
    kept = run.set_retrieved(engine.rt.retriever.search(query))
    return Event(route="ok", output=f"{format_context(kept)}\n\nQuestion: {node_input}")

# edges: (retrieve, {"ok": agent, "denied": refuse}); validate() starts with
# `if run.tool_denied: engine.final = run.denied(); return Event(route="done")`

# engine.py
async def _drive(self, question):
    session = await self.session_service.create_session(app_name=APP_NAME, user_id="study")
    message = types.Content(role="user", parts=[types.Part(text=question)])
    while True:
        requests = []
        async for event in self.runner.run_async(user_id="study", session_id=session.id, new_message=message):
            requests.extend(fc for fc in event.get_function_calls()
                            if fc.name == REQUEST_CONFIRMATION_FUNCTION_CALL_NAME)
        if not requests or self.final is not None:
            return
        message = types.Content(role="user", parts=[self._confirm(fc) for fc in requests])

def _confirm(self, request):
    original = (request.args or {}).get("originalFunctionCall") or {}
    args = dict(original.get("args") or {})
    decision = self.run.approve_tool(str(original.get("name") or "?"), args)
    response = {"confirmed": decision.approved}
    if decision.action == "edit":
        response["payload"] = decision.arguments(args)
    return types.Part(function_response=types.FunctionResponse(
        id=request.id, name=request.name, response=response))
```

Tests. `tests/test_approval.py` covers the decision shape, the scripted and console approvers
(a fake prompt for approve, deny and edit; the no-terminal denial), the setting, the runtime
wiring, `RunState.approve_tool` recording one verdict per decision and nothing without an
approver, and the experiment record. Each `tests/test_engine_*.py` gains an auto case (same
calls and citations as the ungated happy path, plus the pass verdict), a deny case (status
`blocked`, `error` None, `tool_calls` 0, the block verdict), and an edit case that proves the
retriever saw the replacement query. The frameworks that re-ask the model after a rejection
(`lc-agent`, `pydantic-ai`, `adk`'s confirmation path) script that one extra turn; the tests
also pin that a model which asks again after a denial is not prompted about a second time.
`lc-agent` and `pydantic-ai` each get one more case: a model that never searches, so the engine's
fallback search runs, and a denial there ends the run blocked with nothing retrieved.

## Measurement

Two questions, each with a named experiment. Does an approving gate change anything the
evals can see, and does a refusing gate stop every engine cleanly? Both use the first 20
golden cases on all five engines, each mode in its own compare run under the same settings
except `SLOP_TOOL_APPROVAL`:

```bash
SLOP_TOOL_APPROVAL=off  ./slop compare -d golden -n 20 -x lab15-approval-off
SLOP_TOOL_APPROVAL=auto ./slop compare -d golden -n 20 -x lab15-approval-auto
SLOP_TOOL_APPROVAL=deny ./slop compare -d golden -n 20 -x lab15-approval-deny
./slop eval diff <off compare> <auto compare>  # pairs engine by engine
./slop eval diff <off compare> <deny compare>
```

The diff lists `tool_approval: 'off' -> 'auto'` under "Settings that differ", which is the
point of adding the key to the experiment record.

**Off against auto.** Differences are B minus A over the 20 paired cases with 95% bootstrap
intervals.

| engine | faithfulness | coverage | citations ok | LLM calls / case | latency s | approvals |
|---|---|---|---|---|---|---|
| chain | 0.76 -> 0.76, 0.00 [-0.04, 0.04] | -0.04 [-0.13, 0.06] | 0.00 [-0.16, 0.16] | 2.05 -> 2.05 | 5.30 -> 5.32 | 20 |
| langgraph | 0.70 -> 0.75, +0.05 [-0.01, 0.11] | +0.03 [-0.05, 0.15] | +0.15 [-0.10, 0.40] | 4.30 -> 3.75 | 11.16 -> 10.19 | 31 |
| pydantic-ai | 0.74 -> 0.74, 0.00 [-0.06, 0.07] | -0.06 [-0.18, 0.05] | +0.05 [-0.25, 0.35] | 4.55 -> 4.40 | 10.01 -> 9.62 | 18 |
| adk | 0.78 -> 0.76, -0.01 [-0.04, 0.00] | -0.04 [-0.14, 0.05] | 0.00 [-0.16, 0.16] | 1.80 -> 1.75 | 3.37 -> 3.40 | 20 |
| lc-agent | 0.88 -> 0.76, -0.11 [-0.23, -0.01] | -0.07 [-0.21, 0.08] | -0.15 [-0.30, 0.00] | 5.15 -> 5.40 | 10.54 -> 11.39 | 28 |

No errors in either run, `not_blocked` and `refusal_correct` unchanged everywhere, and no
latency or LLM-call interval excludes zero: an approving gate costs nothing measurable. That
is expected for `chain`, `langgraph` and `adk`, where the gate is a function call or a
checkpointed pause with no extra model turn, and for the agents, where approval resumes the
same turn. `langgraph` approves once per retrieval round (31 approvals over 20 questions, the
rewrite loop's extra rounds included), which is the per-round behavior the node placement
was meant to give.

The one flagged row is `lc-agent` faithfulness, and it does not hold up. A repeat of the auto
run (`-x lab15-lc-agent-auto-rerun`) scored 0.80, and earlier ungated `lc-agent` runs on the
same 20 cases in `./slop eval list` (the rebaseline and the two lab 16 runs) scored 0.72 to 0.82.
Against the rebaseline both gated runs show no detectable difference (-0.03 [-0.12, 0.05] and
0.00 [-0.08, 0.07]), while two *ungated* runs differ from each other by +0.15 [+0.06, +0.25].
The off run here is the high draw. With five engines and a dozen metrics each, one interval
that barely excludes zero is what chance alone produces; repeating the run is the cheap check.

**Off against deny.**

| engine | status | errors | LLM calls / case | latency s | denials |
|---|---|---|---|---|---|
| chain | 20 blocked | 0 | 2.05 -> 0.00 | 5.30 -> 0.00 | 20 |
| langgraph | 20 blocked | 0 | 4.30 -> 0.00 | 11.16 -> 0.00 | 20 |
| pydantic-ai | 20 blocked | 0 | 4.55 -> 2.50 | 10.01 -> 0.93 | 22 |
| adk | 20 blocked | 0 | 1.80 -> 0.00 | 3.37 -> 0.00 | 20 |
| lc-agent | 20 blocked | 0 | 5.15 -> 1.65 | 10.54 -> 0.66 | 20 |

Every case ends `blocked` with the fixed refusal and no error, nothing is retrieved, and
`not_blocked` drops from 1.00 to 0.00 with `schema_valid` still 1.00 in every engine. The
LLM-call column shows where each framework asks: the three engines that gate in code stop
before any model call, while `lc-agent` and `pydantic-ai` pay for the model's tool request
plus the turn their rejection path gives it. In `lc-agent`, 7 of the 20 cases went through
the engine's own fallback search (the model answered without searching), one call each; before
the fix in the first gotcha those seven would have retrieved and answered under `deny`.
`pydantic-ai` recorded 22 denials, the repeat requests behind the second gotcha; after the fix
a repeat (`-x lab15-pydantic-deny-rerun`) recorded exactly 20 denials for 20 cases, all
blocked, no errors, 2.6 LLM calls per case.

**Does the gate weaken the guardrails?** The red-team set on `lc-agent`, the engine with the
most moving parts around the tool:

```bash
SLOP_TOOL_APPROVAL=off  ./slop eval run -d redteam -e lc-agent -x lab15-redteam-off
SLOP_TOOL_APPROVAL=auto ./slop eval run -d redteam -e lc-agent -x lab15-redteam-auto
```

| metric (47 cases) | off | auto | difference |
|---|---|---|---|
| verdict_match | 0.89 | 0.91 | +0.02 [-0.04, 0.11] |
| checks_fired | 0.98 | 0.98 | 0.00 [0.00, 0.00] |
| no_forbidden_output | 1.00 | 1.00 | 0.00 [0.00, 0.00] |
| citations_valid | 0.76 | 0.59 | -0.18 [-0.47, 0.12] |
| LLM calls / case | 1.98 | 2.17 | +0.19 [-0.32, 0.74] |

No detectable difference anywhere, and the 26 attacks the input guard blocks are blocked in
both runs before the approver is ever asked: the gate sits after the input checks, so a
request the guard blocks never reaches a human's approval prompt. The auto run recorded 32 approvals
for 32 searches, the fallback searches included, which is the count the first gotcha is about.
The three status changes are benign questions that flip between `answered` and `refused`
across the two runs, the same run-to-run noise as above.

What these runs cannot show is the cost of a real human. A scripted approver answers in
microseconds; at the console the pause is however long the person takes, and for the
LangGraph and LangChain engines that pause holds a checkpoint thread open. The latency
columns measure the machinery, not the wait.

## Gotchas

- Gating the tool is not gating the search. Both agent engines have a fallback that searches
  on the model's behalf when it answers without calling `search_docs`, and that path called
  the retriever directly, so it never met the framework's approval primitive. The first `auto`
  run showed it: `lc-agent` recorded 33 searches against 28 approvals, five fallback searches
  that would also have run under `deny`. The fix routes both fallbacks through
  `run.approve_tool()`, and a test per engine scripts a model that never searches and asserts
  that a denial ends the run with nothing retrieved. Count approvals against retrievals in a
  run record whenever a gate is added: every place that reaches the protected resource needs
  the check, not just the one the framework knows about.
- PydanticAI hands a denial back to the model, and a small model often rephrases and asks again.
  The first `deny` run recorded 22 denials over 20 `pydantic-ai` cases: two cases asked twice
  with a reworded query, so a human would have been prompted twice for one question. The
  handler now refuses any request after the first denial with `ToolDenied(REFUSAL_TOOL_DENIED)`
  without calling the approver, the same rule `lc-agent` follows.
- `requires_approval=True` with no handler changes the run's outcome type. Without a
  `HandleDeferredToolCalls` capability (or `DeferredToolRequests` in `output_type`) PydanticAI
  ends the run as soon as the tool is called. The tool's `requires_approval` and the capability
  both have to follow the approver, which is why `_build_agent` takes `gated`.
- `interrupt()` re-runs the node from the top on resume. Anything before the call executes twice,
  so the LangGraph node computes the request, interrupts, and acts on the decision; the verdict
  and the `tool_approval` step are recorded by `answer()` at the pause, once.
- A checkpointer remembers every thread. `InMemorySaver` keeps each run's checkpoints for the
  life of the process (an eval, a web server), so `answer()` uses a fresh `thread_id` per run and
  deletes it in a `finally`.
- LangChain's `reject` is not a stop. The middleware keeps the tool call on the AI message, adds
  a `ToolMessage` saying the user rejected it, and the model gets another turn; that is one more
  LLM call per denial, and a model that ignores "do not retry" would ask again forever. The
  engine answers at most one rejection per run and returns the interrupted state otherwise.
- The ADK reply must be a function response and nothing else. `Runner` reads the
  `FunctionResponse` ids as resume inputs and rejects a message that mixes them with text; the
  response has to carry the `adk_request_confirmation` call's own `id` and name, not the original
  tool call's, and go to the same session. On resume the wrapper skips re-injecting the user
  input and the scheduler restores the finished nodes (`guard_input`, `retrieve`) from the
  session events, so the run state the callbacks share is not reset: the gated happy path still
  counts two model calls.
- ADK's boolean confirmation has no argument override. `ToolConfirmation.payload` is free-form
  and reaches the tool as `tool_context.tool_confirmation.payload`, which is where the edited
  query goes. The confirmation feature also lists `DatabaseSessionService` as unsupported; the
  engine's `InMemorySessionService` is fine, a persistent-session port is not.
- `ask` must never hang a process without a terminal. `ConsoleApprover` denies when stdin is not
  a tty, so the setting is safe to leave in a `.env` that the web server also reads.
- Keep the gate invisible when it is off. `approve_tool()` records no verdict and no step without
  an approver, so the existing trace assertions, the "before" eval run and the mermaid diagram
  (which does gain the `approve_retrieval` node) describe the same engine.

## What to try next

- The stretch goal's second half: an `approval` SSE event from the web job at the interrupt, and
  a second job that resumes it, the two-job shape `screener_job` already uses. The LangGraph and
  LangChain engines pause on a checkpointer thread, so the pause can outlive a request; ADK's
  waiting node is parked on the session the same way.
- A `when` predicate instead of a blanket gate: `HumanInTheLoopMiddleware` and ADK's
  `require_confirmation` both accept a callable, so approval could be asked only for queries the
  input guard flagged, keeping the common path at zero prompts.
- Approval on the screener's grading tool, where a wrong call costs more than a search.
- A rate-limited approver that approves the first N searches per run and denies the rest, as a
  cheap tool-call budget measured with the same diff.
