# Design 05 solution: An agent platform choice across four frameworks

Exercise: [An agent platform choice across four frameworks](../05-agent-platform-choice.md).

The constraint that decides this design is durability: an approval that arrives hours later,
from a different process, means the conversation's state lives in a database between turns
and the loop stops and restarts at a precise point. Two of the four frameworks have that built
in (LangGraph's checkpointer, ADK's session service). Between those two, the team's LangChain
experience, the provider story and the tracing path point at LangGraph. The rest of the answer
is making the choice cost as little as possible to leave.

## One worked design

### The matrix

| Requirement | LangChain `create_agent` | LangGraph | PydanticAI | Google ADK |
| --- | --- | --- | --- | --- |
| Durable state | yes, through the LangGraph runtime underneath (checkpointer, thread id) | yes: a checkpointer keyed by thread id, SQLite or Postgres | no: you persist the message history | yes: session and event services, in memory, a database, or managed |
| Pause for hours, resume elsewhere | the human-in-the-loop middleware, on a checkpointer | `interrupt()` in a node, `Command(resume=...)` from any process with the thread id | deferred tool calls: the run returns, you store the history, a second run carries the decisions | `request_confirmation` on the tool context, resumed as a function response on the session |
| Streaming | yes | token and event stream modes from inside nodes | yes | an event stream from the runner |
| Typed output | `with_structured_output` (schema, tool or JSON mode) plus a structuring call | the same, in a node you write | output tools, validators, validation-driven retries | `output_schema`, with the glue problem below |
| Tools and argument validation | a typed function becomes a tool, schema from the signature | the same tools, called from nodes you write | typed functions, validated arguments, retries on bad arguments | function tools, callbacks before and after |
| Limits | a recursion limit | the recursion limit plus counters you keep in state | `UsageLimits` (requests, tool calls) | `max_llm_calls` on the run config |
| Two providers | one chat-model interface, a class per provider | the same | one model interface, a provider class, a profile by model name | LiteLLM in front of everything, Gemini first-class |
| Fakes | scripted fake chat models | the same, plus an in-memory checkpointer | `TestModel` and `FunctionModel`, the best of the four | a fake model class you write |
| Tracing | one instrumentor covers it | the same instrumentor (graphs run through the callback system) | native OpenTelemetry | an instrumentor for the runner and one for LiteLLM |

Read across: the first two columns are one runtime with different amounts of control; the
third is the nicest to write and to test and makes you build durability; the fourth has
durability and a deploy path and asks for Google's model ecosystem and a reading of its source.

### The choice

LangGraph, as a hand-written graph, with `create_agent` as the prototype. The approval flow
has two writes with different payloads for the approver, a resume that may be a decision or an
edited argument, and an audit record; the point at which that stops being "interrupt before
tool X" is the point at which the middleware's fixed state shape fights you. Because
`create_agent` runs on the same runtime, the graph you end up with is a port of its loop, not
a rewrite, and the prototype's checkpointer and thread ids carry over.

Per requirement:

- **Durability.** A Postgres checkpointer; thread id is the conversation id. Any process with
  the thread id resumes. This repository's screener does the same with SQLite
  (`src/slop_academy/screener/graph.py:session_config` is the whole key), and
  `src/slop_academy/screener/session.py:ScreenerSession.resume` is a second process picking a
  session up.
- **The pause.** `interrupt(payload)` in an `approve_write` node, `Command(resume=decision)`
  from the approval service. The replay rule: the interrupted node re-runs from its start on
  resume, so the node holds nothing before the interrupt but a reconstruction of the payload
  from state. The screener's `src/slop_academy/screener/graph.py:_build_graph_def.ask` says
  exactly that in its first comment, and the model call that generates the question lives in
  the node before it for that reason.
- **Streaming.** The token stream mode yields the model's tokens from inside a node; a custom
  stream carries progress events (retrieval done, tool called, waiting for approval); the
  typed result is the last event, sent after validation. Lab 16 wires this through every
  framework and is where the UI contract gets decided.
- **Typed output.** `with_structured_output` in JSON-schema mode where the provider offers
  constrained decoding, tool-calling mode where it does not, prompted JSON as the last resort,
  and a structuring call after prose as the fallback
  (`src/slop_academy/engines/lc_agent.py:LCAgentEngine._structure_prose` is the shape). The
  mode is a per-model profile, and the profile is measured on the golden set before it is
  trusted: lab 21's recorded runs had alternative modes failing 29 to 40 of 40 cases.
- **Tools and authorisation.** Plain typed functions with docstrings. Read tools are always
  bound; the two write tools are bound only when the user's permissions allow them, decided in
  code before the model call, so the model cannot propose a write the user may not make. The
  prompt never carries a permission rule.
- **Bounds.** State carries `llm_calls` and `tool_calls` counters checked by the router: at
  most 6 tool calls and 12 model calls per turn, two output retries, one structuring call, a
  recursion limit sized to those (each tool round is two graph steps). Worst case per turn:
  one planning call, six tool rounds, two retries, one structuring call, so ten model calls,
  with a per-turn token budget on top. This repository's PydanticAI engine uses the same two
  numbers (`src/slop_academy/engines/pydantic_ai.py:_REQUEST_LIMIT`,
  `src/slop_academy/engines/pydantic_ai.py:_TOOL_CALLS_LIMIT`) and its ADK engine passes the
  request limit as `max_llm_calls`.
- **Providers.** One factory keyed by `provider:model`, the way
  `src/slop_academy/llm.py:langchain_chat_model` builds `ChatOllama` or a hosted class from a
  spec. The self-hosted path is the native API, so context length, keep-alive and the
  thinking switch reach the server; the hosted path has none of those and needs none. The
  profile (output mode, whether the model calls tools reliably) is chosen by model name and
  recorded with every eval run, so a provider swap is a diff, not a surprise (lab 17).
- **Tests.** A scripted fake chat model (a `FakeMessagesListChatModel` subclass, as
  `tests/fakes.py:FakeStructuredChat`), an in-memory checkpointer, the graph run to the
  interrupt, assertions on the checkpoint (which node is next, the interrupt payload), a
  resume with a scripted decision, an assertion that the write ran once with the idempotency
  key, and a second test where the decision is a rejection and the model gets the tool message.
  Nothing needs a model, a GPU or a network.
- **Tracing.** The LangChain instrumentor covers LangGraph (nodes, model calls, tools), which
  is why `src/slop_academy/tracing.py:_instrument_frameworks` attaches one for the chain,
  langgraph and lc-agent engines and the screener together. The pause is the end of one trace
  and the start of another; both root spans carry the thread id and the turn number so the
  collector can join them, and the approval wait is a metric from the two timestamps rather
  than a span that stays open for hours.

### The approval flow

```
plan ──(read tool call)──> tools ──> plan
plan ──(write tool call)──> prepare_write ──> approve_write ──> execute_write ──> plan
plan ──(final answer)──> validate ──> END
```

- `prepare_write` puts `{tool, args, idempotency_key}` in state, where the key is a hash of
  thread id, turn number, tool name and arguments. The write does not run here.
- `approve_write` reconstructs the approver's payload from state (tool, arguments, a summary
  of the conversation so far) and calls `interrupt()`. Nothing else is in the node.
- `execute_write` reads the decision. Approved: call the write with the idempotency key, which
  the downstream service dedupes on, so a double resume (two approvers, a retried HTTP call)
  gets the first result back. Edited: run with the edited arguments and record both. Rejected:
  append a tool message saying so and return to `plan`, which tells the user.
- The approval UI reads the pending interrupt from the checkpoint (the graph's state for the
  thread lists the interrupted task and its payload) and posts a decision; it never talks to
  the model. An approval that arrives after the conversation moved on finds no pending
  interrupt and is logged, not applied.

### The exit plan

The domain layer (retriever, tool functions, guardrails, pydantic schemas, prompts) imports
nothing from LangGraph; one module builds the graph and is the only file that does. The engine
contract is one method plus a stream hook, as `src/slop_academy/engines/base.py:Engine`, and
the bookkeeping around every run lives outside the framework the way
`src/slop_academy/engines/common.py:RunState` keeps the guard calls and counters outside all
five engines. The evals run against the contract, so a migration is: write the loop again,
run the golden set, diff with intervals (lab 31 does this port and keeps the numbers).

Triggers for leaving: two consecutive releases that each cost more than a sprint to absorb; a
checkpoint format change without a migration path; a requirement the graph cannot express
without fighting it. Pins are exact, refreshed quarterly with the evals as the gate (lab 20 is
one such refresh), and the pin bump is a pull request like any other.

### What is cut

No supervisor or multi-agent layer, no long-term memory beyond the conversation thread, no
dev UI beyond a small approval page over the checkpointer, and no second framework inside the
nodes until a measured need appears. Each is an addition the contract allows later.

## Alternatives

**PydanticAI alone.** The best typed outputs, validators, usage limits and fakes of the four,
and the repository's engine shows how little code the loop needs. The cost is the deciding
requirement: deferred tool calls give you the pause, but the message history, the pending
approval and the resume are yours to persist and to key, and that is a small workflow engine
by the time it survives restarts. Right when there is no hours-long pause.

**PydanticAI agents inside LangGraph nodes.** Typed agents where the model is called,
LangGraph for state, pause and resume. A real option, and the one to move to if the
structured-output and retry code in the nodes grows. The price is two frameworks to keep in
step across 18 months and two sets of message types at the boundary.

**Google ADK.** Sessions and events are durable by design, confirmation on a tool is native,
there is a dev UI and a deploy path. Against it: no Google Cloud and no Gemini on the team,
so every model goes through LiteLLM, where the repository hit the `output_schema` glue
problem (the schema sent alongside the tools crashed 40 of 40 cases in a lab run) and had to
leave the schema unset and validate in a workflow node instead; and the loop is the
framework's, so understanding a failure means reading its source.

**`create_agent` with the human-in-the-loop middleware.** The fastest start and the right
prototype. It interrupts before chosen tools and resumes with a decision, on the same
checkpointer. It stops fitting when the approval payload, the edit path and the audit record
need state the middleware does not keep, which this product's two writes do. Since it runs on
the same runtime, the exit to a hand-written graph is the cheapest exit on this page.

**No framework.** A loop, a tools dict, a table of pending approvals, a model client per
provider. Honest and small for five tools, and then streaming, structured-output modes per
provider, retries, limits, tracing and fakes are each a week, and the sum is a framework
without a community. Right for a team that has built one before and knows what it is buying.

## Interviewer follow-ups

**The approval arrives six hours later, on a different pod, after a deploy. What exactly
happens on resume, and what must not sit before the interrupt?** The approval service loads
the thread by id; the checkpointer returns the state at the interrupted node; the node re-runs
from its start, so anything before the `interrupt()` call executes again. A model call there
costs money and may propose a different write; a side effect there happens twice. The node
holds only the reconstruction of the payload from state. The deploy is fine as long as the
state schema is backward compatible, which is a test: load a checkpoint written by the
previous version and resume it.

**The write ran twice. How, and what proves it cannot again?** Two resumes for one interrupt
(two approvers, or one approver's retried request), or a resume after a crash that happened
after the write but before the next checkpoint. The idempotency key in state is computed
before the interrupt, sent with the write, and the downstream service returns the stored
result for a repeated key; the test resumes twice and asserts one call. Without a dedupe on
the receiving side, the key is a hope.

**The hosted provider supports constrained decoding and the self-hosted model does not.
One code path or two?** One path with a mode chosen by model profile: JSON-schema mode where
constrained decoding exists, tool-calling mode where tools are reliable, prompted JSON with
validation and retries otherwise, and the structuring call as the floor on every profile. The
golden set per profile is what makes the choice; the repository's measured modes are the
evidence that assuming is wrong.

**Your self-hosted model answers in prose and never calls the tool a third of the time. What
do you do?** Measure first (lab 26: how often each model calls the tool correctly). Then, in
order: a fallback search in code when the model skipped the tool, which the repository does
and counts; a structuring call after prose; a model profile that prefers prompted output; a
different model. The counter for skipped calls is a metric on the dashboard, not a log line.

**Show me the test for the approval flow that runs in CI without a model.** A scripted fake
model whose first reply proposes the write and whose second reply is the final answer; an
in-memory checkpointer; run the graph with a thread id and assert it stopped with a pending
interrupt whose payload names the tool and arguments; resume with an approval and assert the
write stub was called once with the key; a second test resumes with a rejection and asserts
the model received the rejection as a tool message. The whole suite is seconds.

**Eighteen months on, the checkpoint format changes in a major release. What is the blast
radius?** Every in-flight approval. The mitigation is operational: drain (refuse new
interrupts, wait for pending ones, with a maximum age on approvals anyway), migrate, deploy;
and a test that resumes a checkpoint written by the old version. This is also the strongest
argument for keeping the state schema small and the domain objects out of it.

**Why not PydanticAI, which you called the nicest to test?** Because the deciding requirement
is the hours-long pause across processes, and that is the part PydanticAI leaves to you. If
the approvals were seconds long inside one request, the choice flips, and the repository's
PydanticAI engine is the shape it would take.

**Where does the check that this user may run this write live?** In the code that binds
tools before the model call: the write tools are not in the model's tool list unless the
user's permissions allow them, and `execute_write` checks again with the same function before
calling. The prompt may describe the rule for the model's benefit; it never enforces it.
