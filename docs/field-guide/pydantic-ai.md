# PydanticAI

## The concept

PydanticAI is a typed agent framework built directly on Pydantic: an `Agent[DepsType,
OutputType]` is generic over the dependencies it needs (a database connection, a retriever,
configuration, injected through `RunContext`) and the type its final output must validate
against. Tools are plain functions decorated `@agent.tool`, output validators are functions
decorated `@agent.output_validator` that can reject a schema-valid-but-wrong output by
raising `ModelRetry`, and the framework handles feeding that retry back to the model. It
leans on the type system throughout: `deps_type` and `output_type` are checked, not
documented conventions.

## Where this repo uses it

`src/slop_academy/engines/pydantic_ai.py` builds a typed agent with a real retrieval tool,
not a fixed retrieve-then-generate pipeline: the model decides when and how many times to
search.

```python
@dataclass
class Deps:
    """Dependency-injected state for one run: no globals, nothing read off `self`."""
    rt: Runtime
    run: RunState
    max_query_chars: int
    last_valid: Answer | None = field(default=None, init=False, repr=False)
```

`search_docs` is a real `@agent.tool`:

```python
@agent.tool
async def search_docs(ctx: RunContext[Deps], query: str) -> str:
    """Search the AI-engineering documentation corpus for passages relevant to `query`."""
```

It validates its own argument (length, then an injection scan) and raises `ModelRetry` with a
specific instruction when the query is rejected, rather than silently searching for
something unsafe or failing the whole run. Repeated searches accumulate: each call merges
new hits into `run.retrieved` (deduped by chunk id) so the model can search more than once
and the citation check sees everything it was ever shown.

Citation grounding is enforced by an `@agent.output_validator`:

```python
@agent.output_validator
async def validate_output(ctx: RunContext[Deps], output: Answer | str) -> Answer | str:
    ...
    if not _searched(deps.run):  # a query the tool rejected does not count
        raise retry(ctx, "You have not called search_docs yet. ...")
    problems = citation_problems(output, deps.run.retrieved)
    if problems:
        raise retry(ctx, retry_feedback(problems))
    return output
```

`retry()` builds the `ModelRetry` and counts it in `usage.retries` unless `ctx.last_attempt` is
set: the rejection that ends the run is not followed by another request, so it is not a retry.
The validator both forces the model to actually retrieve before answering and rejects a
citation that doesn't check out against `citations.py`, up to
`retries={"tools": _SEARCH_RETRIES, "output": settings.output_retries}` configured on the
`Agent` (`retries` takes one int for both budgets or a dict with `tools` and `output`:
`tools` (1) bounds how many rejected `search_docs` queries the model may correct before the
run gives up on the tool and falls back to searching the question itself, and `output`
bounds the validator retries). That validator only has an `Answer` to check when the model used the
`final_result` tool. The main agent's `output_type` is `[ToolOutput(Answer), str]`:
Ollama can neither force a tool call nor enforce a JSON schema while tools are in the
request, and a small local model often answers in prose after a tool result. Prose passes
the validator once a search has happened, and `_structure()` hands it to a second, tool-free
agent with `output_type=NativeOutput(Answer)` (constrained decoding does work when no tools
are sent), then runs the same citation check with its own bounded retry. On the default
local model that prose path is the one that usually runs.

`UsageLimits(request_limit=12, tool_calls_limit=6)` caps how far one run can go, so a model
stuck looping on tool calls fails with a structured `UsageLimitExceeded` instead of hanging.
PydanticAI's own default is `request_limit=50` with no tool-call limit, which at local-model
speeds looks like a hang; the `adk` and `lc-agent` engines were later given this same budget.

When the run exhausts its retries without ever producing a valid answer, `deps.last_valid`
(the last schema-valid `Answer` the output validator saw, even if it was rejected for a bad
citation) is a fallback so the engine still has something to hand the output guard rather
than nothing.

`src/slop_academy/llm.py`'s `pydantic_ai_model()` builds the Ollama model (PydanticAI
2.70.0, installed as `pydantic-ai-slim`):
`OllamaModel(tag, provider=OllamaProvider(base_url=.../v1), profile=..., settings=...)`,
with `openai_reasoning_effort="none"` to disable Qwen3's thinking mode over the
OpenAI-compatible endpoint (see Gotchas; the engine passes `SLOP_REASONING`, which can also
send a level or nothing, see [reasoning models](reasoning-models.md)). Three details of that factory each came from a
bug. The provider's OpenAI client gets `max_retries = 0`, because the SDK's default of two
transport retries made one hung call take three times `SLOP_LLM_TIMEOUT_S`. The `profile` is
looked up for the derived tag's base model (`profile_model_name()`, `DERIVED_TAG_BASES`),
because the provider picks a model profile from the name's prefix and
`slop-qwen3-4b-instruct` matched none. And `SLOP_NUM_CTX` or a non-default keep-alive is
logged as `llm.settings_ignored`, because the `/v1` endpoint takes neither; the Modelfile's
context and the server's `OLLAMA_KEEP_ALIVE` apply on this path. A cloud model is built from
the model class `infer_model()` would pick for it (`_cloud_model_class()` in
`src/slop_academy/llm.py`), with the same temperature and timeout passed as the
constructor's default `settings`. The eval judge (`src/slop_academy/evals/judge.py`) is also
a plain PydanticAI `Agent` with `output_type=JudgeVerdict` and `retries=2`, reusing the
exact same framework for a different job: scoring, not answering.

## Design trade-offs and alternatives

**Dependency injection vs. closures or globals.** `Deps` is passed explicitly into every
tool and validator through `RunContext`, not read off `self` or a module-level variable. The
`Deps` dataclass's own docstring states the reason directly: "no globals, nothing read off
`self`." This makes a run's state explicit and makes the engine safe to reason about
concurrently, even though this codebase runs one question at a time.

**Output validators vs. citation checking outside the framework.** The `chain` and
`langgraph` engines run the citation check as a plain Python retry loop around the model
call; `pydantic-ai` runs the identical check (`citation_problems()` from `citations.py`)
*inside* an `@agent.output_validator`, which lets the framework's own retry machinery drive
the loop instead of hand-rolling one, when the model answers through the `final_result` tool.
Prose answers go through `_structure()`, whose retry loop is plain Python, so on a small local
model both styles are in play. Same check, different owner of the control flow; which is
better depends on whether you'd rather see the retry loop explicitly in your own code or
delegate it to the framework once it's configured correctly.

## Gotchas actually hit in this codebase

- **`NativeOutput`/`PromptedOutput` skip the tool call.** The module docstring is explicit:
  with a local qwen3 model and a `search_docs` tool available in the same run, wrapping
  `output_type` in `NativeOutput` or `PromptedOutput` was observed to skip the tool entirely
  and hallucinate an answer, while `ToolOutput` reliably called the tool first. So the main
  agent uses `[ToolOutput(Answer), str]`, and `NativeOutput(Answer)` appears only on the
  separate, tool-free structuring agent, where there is no tool to skip.
- **Only some hooks can change the run.** `before_run` is observe-only: mutating `ctx.prompt`
  there doesn't change what gets sent. A capability's `wrap_run` can skip the run entirely by
  not calling its handler, and `before_model_request` can rewrite the messages, so the input
  guard could live in a capability. It runs before `agent.run()` by choice instead: the engine
  needs the guard's decision and the redacted `run.clean_question` for retrieval, the fallback
  search and the `EngineResult`, and a blocked input that never calls `agent.run()` is the
  simplest way to guarantee zero LLM calls.
- **`thinking=False` is silently dropped for Ollama profiles.** `llm.py`'s comment:
  `reasoning_effort="none"` is what actually gets forwarded to and honoured by Ollama over
  the OpenAI-compatible endpoint; a plain `thinking=False` setting is not.
- **An upgrade changed the retry text, not the first request.** Between 2.31.1 and 2.70.0 the
  requests the engine sends stayed the same (instructions, the `search_docs` and `final_result`
  tool definitions, the structurer's `json_schema` `response_format`), but a retry reads
  differently. An output-validator `ModelRetry` on a `final_result` call now returns as that
  tool's result, `{"error": "..."}`, without the old "Fix the errors and try again." line,
  because a retry answering a tool call is the call's `ToolReturnPart` with
  `outcome='retried'`. A retry that answers no call is a `RetryFeedbackPart`, sent as a user
  message after an extra system message about `<system>` blocks, fenced in
  `<pyai:validation_errors>` when a reply failed its schema and in `<pyai:retry_feedback>`
  when a validator raised `ModelRetry` with its own text. A 20-case paired diff after that upgrade showed the `pydantic-ai` engine
  +2.25 s [+0.26, +4.36] slower with more `structure_answer` attempts, which looked like the
  new retry text at work. It was not: the structurer's retry is the engine's own fresh run,
  neither changed path ran in 60 recorded cases, and a 60-case paired diff read latency
  +0.79 s [-0.14, +1.77] and LLM calls +0.17 [-0.12, +0.45], no detectable difference. Record
  the requests under both versions through `model_transport()` before blaming a framework for
  what a sample did.
- **The first-run banner.** From 2.43 PydanticAI prints a banner (its version, the agent, an
  invitation to set up Logfire) to stderr on a process's first agent run, when stderr is a
  terminal or a coding agent runs the process. In this app it landed above the first
  `./slop ask --engine pydantic-ai` answer, so `pydantic_ai_model()` sets
  `pydantic_ai.BANNER_ENABLED = False` before any agent can run; `PYDANTIC_AI_NO_BANNER` does
  the same from the environment.
- **PydanticAI's own `usage.tool_calls` undercounts rejected calls.** `search_docs`'s
  comment: PydanticAI's usage tracking only counts tool calls that didn't end in a
  `ModelRetry`, so the engine keeps its own `run.usage.tool_calls` counter, incremented on
  every attempt including ones the tool itself rejects.

## Common mistakes

Each of these was made here first and then fixed or measured; the pointers show the fix.

- **Budgeting output retries and forgetting tool retries.** `retries` takes one int for both
  budgets or a dict with `tools` and `output`. The engine first set only `output`, which left a
  rejected `search_docs` argument on PydanticAI's default of one retry without saying so; it now
  names both (`_SEARCH_RETRIES`, still 1), so the tool budget is a decision in the code rather
  than a default nobody read. Exercise 08 plants a `query`
  schema no real query satisfies (`pattern=r"^\S+$"`, one word): every call comes back as a
  validation error, the second attempt ends the run with `UnexpectedModelBehavior` ("Tool
  'search_docs' exceeded max retries count of 1"), and from the outside it looks as if the model
  stopped searching (`tool_calls` 0, `fallback_search` in every trace). Read
  `AgentInfo.function_tools[0].parameters_json_schema` before blaming the model.
- **Reading PydanticAI's tool counter for reliability numbers.** `RunUsage.tool_calls` excludes
  calls that ended in `ModelRetry`, so a run whose every search was rejected reports zero tool
  calls. `src/slop_academy/engines/pydantic_ai.py:_build_agent.search_docs` increments
  `run.usage.tool_calls` on every attempt and records rejected ones in `tool_log` with the
  reason; the evaluator that lab 26 asks for should score from that log, not from the framework's count.
- **Counting only the runs that finished.** The engine read `result.usage` after a successful
  run, so a run that ended in `UsageLimitExceeded` or `UnexpectedModelBehavior` reported zero
  model calls and tokens, exactly the runs that cost the most. It now passes its own
  `RunUsage` into `run_sync` and reads the messages through `capture_run_messages()`, both of
  which keep what a failed run used (`src/slop_academy/engines/pydantic_ai.py:_record_usage`).
- **Letting the SDK retry underneath.** The provider's OpenAI client retried timeouts,
  connection errors and 5xx twice by default, so one hung call took three times
  `SLOP_LLM_TIMEOUT_S` while the docs said nothing retried at the transport level.
  `src/slop_academy/llm.py:pydantic_ai_model` sets `provider.client.max_retries = 0`; lab 18's
  lesson is that retry layers multiply (a transport with three retries under an SDK with two
  means twelve attempts).
- **Assuming the Ollama settings reach the model.** `SLOP_NUM_CTX` and `SLOP_OLLAMA_KEEP_ALIVE`
  were dropped silently on this path for a while, because the OpenAI-compatible endpoint has no
  such fields; the factory now logs `llm.settings_ignored` with the values. The same goes for
  `thinking=False`, which the Ollama profile drops; `openai_reasoning_effort="none"` is what
  Ollama honours.
- **A derived tag with no model profile.** The Ollama provider picks the profile from the model
  name's prefix (`qwen`, `llama`, ...). `slop-qwen3-4b-instruct` got the generic profile, without
  the Qwen one's inlined schema `$defs` and leading-whitespace handling, until
  `src/slop_academy/llm.py:profile_model_name` mapped each derived tag to its Modelfile's base
  model; a test keeps `DERIVED_TAG_BASES` in step with `ollama/*.Modelfile`.
- **Wrapping the tool-using agent's output in `NativeOutput` or `PromptedOutput`.** With the
  local model, both skipped `search_docs` and answered from memory. Lab 21 measures the modes
  against each other; the rule here is that constrained output goes on the agent that has no
  tool to skip.
- **Treating the prose path as the exception.** On the default model it is the common path:
  the walkthrough's run spent 45% of its time on the structuring call, re-writing an answer the
  model had already produced as JSON text. Budget two model calls per answer, not one.
- **Expecting the agent to search.** Across every recorded run, 36 of 236 `pydantic-ai` cases
  (15%) ended without a `search_docs` call and went through the fallback search, which makes the
  "agent" a fixed pipeline on those cases. `SEARCH_FIRST` in the instructions is the prompt-side
  push and the fallback the code-side one; neither is a guarantee, and Ollama cannot force a
  tool call.
- **Mutating `ctx.prompt` in `before_run`.** It is observe-only; nothing changes what is sent.
  `before_model_request` rewrites messages, and a capability's `wrap_run` can skip the run.
- **A test that reaches a real model.** `tests/conftest.py` sets
  `pydantic_ai.models.ALLOW_MODEL_REQUESTS = False` and blocks sockets; an engine built without
  `model=FunctionModel(...)` fails there rather than quietly calling Ollama.

## How to debug it

- **`./slop ask -e pydantic-ai "..." --json`.** `trace` is the step list: `input_guard`,
  `agent_run`, one `search_docs` per tool call, `fallback_search` when the model never searched,
  one `structure_answer` per structuring attempt, `output_guard`. `usage.tool_calls` counts
  every attempt, `usage.retries` every validator rejection that led to another request and every structuring retry,
  `usage.llm_calls` comes from the `RunUsage` the engine hands the run (`requests`, counted
  for a run that ended in a usage-limit or retry exception too,
  `src/slop_academy/engines/pydantic_ai.py:_record_usage`), and `tool_log` lists each call with its
  `query`, `hits` and, for a rejected one, `status: rejected` and the `reason`. A run that hit
  the cap has `status: error` and an `error` starting with `usage limit exceeded`.
- **Which output path ran.** `structure_answer` in the trace means the model answered in prose
  (or the run fell back); its absence means the `final_result` tool carried the answer.
  `peak_input_tokens` shows how large the biggest prompt got; the structuring prompt carries
  every retrieved chunk again.
- **The messages the model saw.** In a `FunctionModel` test the function receives the full
  message list: a `ToolReturnPart` is a search result, a `RetryPromptPart` is the validator's or
  the tool's rejection with its text. `tests/test_engine_pydantic_ai.py:has_retry` and
  `tests/test_engine_pydantic_ai.py:tool_return_text` are the helpers.
- **A trace.** With `SLOP_TRACING=phoenix`, PydanticAI's own spans appear under
  `engine.answer`: an agent span (`invoke_agent search_agent`; the agents are named so the
  structuring run shows as `invoke_agent structurer`), one `chat <model>` per request,
  `execute_tool search_docs` wrapping `retrieval` and `guard.context`, then `guard.output`. A
  validator retry is another `chat` span after a retry prompt. The
  [walkthrough](walkthroughs/pydantic-ai.md) reads one such trace end to end, with the time per
  part.
- **In an eval report.** `mean_tool_calls` and `mean_retries` sit next to the cost columns.
  `.cases[] | select(.trace | index("fallback_search")) | .id` lists the cases where the model
  skipped the tool; `.cases[] | select(.status=="error") | .error` shows usage-limit and schema
  failures. The [failure-modes catalogue](failure-modes.md) has one such filter per mode.
- **Settings that did not apply.** `--verbose` prints the `llm.settings_ignored` warning with
  the dropped values when `SLOP_NUM_CTX` or a non-default keep-alive is set.

## In production

- **Budgets.** `UsageLimits` also takes `total_tokens_limit`, which is the cap that matters
  against a metered provider; the 12-request, 6-search budget here is tuned for a local server
  that serves one request at a time. PydanticAI's default is 50 requests and no tool-call limit.
- **Transport retries come back with a cloud SDK.** `max_retries = 0` is set only on the Ollama
  provider; the Anthropic, OpenAI and Google clients keep their own defaults, so a retry policy
  of your own (lab 18) has to account for the layer underneath. `ModelHTTPError` carries the
  status code; `src/slop_academy/evals/judge.py:judge_error` shows 401, 403 and 429 turned into
  one-line reasons with a hint.
- **Thinking settings are per provider.** `openai_reasoning_effort` is the OpenAI-compatible
  name; the Anthropic and Google model settings have `anthropic_thinking` and
  `google_thinking_config`. A model that thinks by default spends output tokens on every call
  and can break JSON parsing, so switch it off or budget for it explicitly.
- **Output modes change with the model.** A provider that enforces a JSON schema while tools are
  in the request makes `NativeOutput(Answer)` on the main agent viable, which removes the
  structuring call (almost half the run time on the local model). Measure it with lab 21 before
  changing `output_type()`, and keep `str` reachable until the numbers say prose no longer
  happens.
- **Sharing the agent.** The `Agent` is built once per engine and is safe to share; everything
  per run travels in `Deps` through `RunContext`. One engine instance serving concurrent
  requests needs nothing more from PydanticAI, though the rest of this harness runs one question
  at a time (the web app's job queue, the eval runner's `max_concurrency=1`).
- **Observability.** `Agent.instrument_all(...)` covers every agent in the process, including the
  eval judge; `result.usage` has the token counts a cost model (lab 32) needs, and
  `_note_prompts` records per-call prompt sizes so context growth across tool calls shows up as
  `peak_input_tokens`.
- **Streaming and caching.** `run_stream` (lab 16) gets tokens to a user before the validator
  has run on the final output; an `AnswerCache` on the runtime (lab 27) sits in front of every
  engine and skips generation for repeated questions.

## Questions you should be able to answer

- **Tell me about a PydanticAI agent you built.** A typed agent (`Agent[Deps, Answer | str]`)
  with a real retrieval tool the model calls itself, dependency-injected runtime state instead
  of globals, and an output validator that raises `ModelRetry` until a structured answer cites
  real, retrieved documentation with a verbatim quote. Because a local model often answers in
  prose, a second tool-free agent with `NativeOutput(Answer)` structures prose answers, with
  the same citation check and a bounded retry.
- **How does PydanticAI validate output?** `output_type` gives a target schema (here
  `[ToolOutput(Answer), str]`: an answer through a `final_result` tool, or prose); an
  `@agent.output_validator` can further reject a schema-valid result by raising `ModelRetry`,
  which the framework turns into another model call with the rejection reason attached.
- **What's `ModelRetry` for?** Rejecting an output (or a tool call's arguments) that's
  syntactically valid but semantically wrong, forcing another attempt with feedback, bounded
  by a configured retry count, instead of either accepting bad output or crashing the run.
- **How do you cap how far an agent loop can run?** `UsageLimits(request_limit=..,
  tool_calls_limit=..)` passed into `agent.run_sync`; exceeding either raises a structured
  `UsageLimitExceeded` rather than looping indefinitely.
- **Have you hit a case where a structured-output mode interacted badly with tool calling?**
  Yes: PydanticAI's `NativeOutput`/`PromptedOutput` caused a local model to skip an available
  tool and hallucinate instead of retrieving first; `ToolOutput` didn't have that problem.
  `NativeOutput` is still useful on a tool-free agent, which is how prose answers get
  structured here.
- **Why pass dependencies explicitly instead of reading them off `self`?** Explicit
  dependency injection through `RunContext` keeps a run's state scoped to that run, makes
  tools and validators testable without constructing a whole engine instance, and avoids
  hidden coupling between concurrent runs.
- **How do you stop an agent retrying forever on a bad tool argument, and what is the
  default?** A tool raises `ModelRetry` (or its arguments fail validation) and PydanticAI
  re-prompts the model with the error, at most `retries` times: one by default, set per budget
  with `retries={"tools": N, "output": M}`. Past the budget the run raises
  `UnexpectedModelBehavior`, which the engine turns into the last schema-valid answer
  (handed to the output guard), a fallback search followed by the structuring agent, or a
  structured error, in that order of preference.
- **`usage.tool_calls` says zero but the trace shows `search_docs`. What happened?** Every call
  was rejected: PydanticAI's counter excludes calls that ended in `ModelRetry`. The engine's own
  counter and `tool_log` count attempts, with the rejection reason.
- **What does `UsageLimits` catch that `retries` does not?** A loop of valid calls: a model that
  keeps searching with acceptable queries never trips a retry budget. `request_limit` and
  `tool_calls_limit` bound the whole run; `total_tokens_limit` bounds spend.
- **Why a second agent for structuring, and what does it cost?** Ollama enforces a JSON schema
  only when no tools are in the request, so a tool-free agent with `NativeOutput(Answer)` can be
  held to the shape. It is one more model call with every retrieved chunk in the prompt, about
  45% of a run on the local model.
- **How do you test a PydanticAI agent offline?** Inject a `FunctionModel` whose function
  scripts each response from the message history, with `ALLOW_MODEL_REQUESTS = False` so a stray
  real call fails. Assert on the messages: a `ToolReturnPart` proves the tool ran, a
  `RetryPromptPart` carries the validator's feedback.
- **Which settings do not reach Ollama through PydanticAI, and why?** `num_ctx` and
  `keep_alive`: the OpenAI-compatible `/v1` endpoint has no such fields, so the Modelfile's
  context and the server's `OLLAMA_KEEP_ALIVE` apply, and the factory logs what it dropped.
  `thinking=False` is dropped by the Ollama profile; `openai_reasoning_effort="none"` works.
- **What changes when you point the engine at a cloud model?** The provider's model class is
  built with the same temperature and timeout as its default settings; the provider SDK's
  transport retries are back; a JSON schema alongside tools may be enforced, which makes
  `NativeOutput` on the main agent worth measuring; and the judge, configured separately,
  should be a different model from the one under test.
