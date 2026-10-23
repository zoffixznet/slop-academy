# Walkthrough: the `lc-agent` engine

The same question as the [chain walkthrough](chain.md), through
`src/slop_academy/engines/lc_agent.py:LCAgentEngine`: LangChain 1.x `create_agent` with a
`search_docs` tool, an `Answer` tool for the structured result (`ToolStrategy(Answer)`), and
the guardrails as agent middleware. `create_agent` compiles to a LangGraph graph, so the trace
shows a `model` node, a `tools` node and one span per middleware hook.

```sh
uv run python scripts/capture_trace.py lc-agent \
  "How do you pause a LangGraph graph to wait for human input, and how do you resume it?"
```

## The trace

```text
engine.answer                                  0ms  6306ms  status=answered llm_calls=3 tool_calls=1 retries=0
  LangGraph                                    7ms  3203ms  (the create_agent graph)
    GuardrailMiddleware.before_agent           8ms     0ms
    PIIMiddleware[email].before_model          9ms     0ms
    PIIMiddleware[credit_card].before_model    9ms     0ms
    model > ChatOllama                        10ms   568ms  prompt=637 completion=34 tokens -> search_docs call
    GuardrailMiddleware.after_model          579ms     0ms
    PIIMiddleware[credit_card].after_model   580ms     0ms
    PIIMiddleware[email].after_model         580ms     0ms
    tools > search_docs                      580ms   105ms
    PIIMiddleware[...].before_model (x2)     686ms     0ms
    model > ChatOllama                       688ms  2517ms  prompt=1863 completion=285 tokens -> prose
    GuardrailMiddleware.after_model         3208ms     0ms
    PIIMiddleware[...].after_model (x2)     3209ms     0ms
  guard.input                                  8ms     0ms  all pass
  retrieval                                  582ms   102ms  k=5 hits=5
  guard.context                              684ms     1ms  indirect_injection: pass
  RunnableSequence (structure_answer)       3213ms  3092ms
    ChatOllama                              3214ms  3083ms  prompt=1780 completion=323 tokens
    RunnableWithFallbacks > PydanticOutputParser 6299ms 6ms
  guard.output                              6305ms     0ms  all pass
```

As in the [LangGraph walkthrough](langgraph.md#the-trace), the app's spans attach to
`engine.answer` rather than to the LangChain span that ran them: `guard.input` at +8 ms is the
work inside `GuardrailMiddleware.before_agent`, and `retrieval` at +582 ms is inside
`tools > search_docs`.

1. **The agent is built per question.** `LCAgentEngine.answer` creates a fresh
   `src/slop_academy/engines/lc_agent.py:GuardrailMiddleware` and calls
   `LCAgentEngine._build_agent`, because the tool and the middleware need this run's
   `RunState`. Compiling the small graph cost a few milliseconds (the 7 ms before the
   `LangGraph` span starts).
2. **`GuardrailMiddleware.before_agent`** runs the shared input guard. On a block it returns
   `jump_to: "end"` with the refusal, so the model is never called. It also swaps the user's
   message for the redacted text by reusing the message id, which the `add_messages` reducer
   treats as a replacement.
3. **`PIIMiddleware[email]` and `[credit_card]`** are LangChain's built-in middleware,
   configured to redact on input. They run before every model call, which is why they appear
   twice, and by then step 2 has already swapped in the redacted question, so they find
   nothing. Note the order: `before_model` hooks run in list order, `after_model` hooks in
   reverse.
4. **First `model` call (568 ms):** system prompt plus `FINAL_STEP_HINT`, the question, and two
   tools: `search_docs` and `Answer`. The model called `search_docs` with
   `"how to pause a LangGraph graph to wait for human input and resume it"`.
5. **`GuardrailMiddleware.after_model`** scans the model's turn, tool-call arguments included,
   for the canary. It runs after each model call, which is why this run has thirteen verdicts:
   two `prompt_leak` checks from the middleware and one from the output guard.
   `GuardrailMiddleware.wrap_model_call` (no span of its own) counts the call and its tokens.
6. **`tools > search_docs` (105 ms):** the closure from `LCAgentEngine._search_docs_tool`
   searches, merges the hits into `run.retrieved`, and returns the whole merged pool as a
   `<documents>` block. (The pydantic-ai engine returns only the new hits of each call; here a
   second search would resend everything.)
7. **Second `model` call (2517 ms):** 1863 prompt tokens with the tool result. The model should
   have called the `Answer` tool; it wrote a prose answer instead, so `create_agent` finished
   without a `structured_response`. `ChatOllama` accepts `tool_choice="any"` but cannot enforce
   it, which `src/slop_academy/engines/lc_agent.py:FINAL_STEP_HINT` tries to make up for in
   words.
8. **`RunnableSequence (structure_answer)` (3092 ms):**
   `LCAgentEngine._structure_prose` took the prose draft and made one schema-constrained call
   (`with_structured_output(Answer, method="json_schema")`) with the documents, the question
   and the draft. The result is checked by `citation_problems` like any other answer: four
   verbatim quotes, no problems, no `agent_turn_retry`.
9. **`guard.output`** passed.

## The prompts the model saw

```text
calls 1 and 2 (the agent)
  [system]  SYSTEM_PROMPT + FINAL_STEP_HINT ("Use the search_docs tool ... you MUST call the
            Answer tool exactly once with your final structured answer ...")
  [human]   How do you pause a LangGraph graph to wait for human input, ...
  tools:    search_docs(query), Answer(answer, citations, refused)
  call 2 adds: [ai] tool_call search_docs(...)  [tool] <documents> five <doc> blocks </documents>
call 3 (structuring, response format = Answer schema, no tools)
  [system]  SYSTEM_PROMPT + FINAL_STEP_HINT
  [human]   <documents> ... </documents>
            Question: ...
            Draft answer: To pause a LangGraph graph for human input, call the `interrupt()` ...
            Return the final answer as the Answer object, citing the ids ...
```

## Tool calls and retries

One `search_docs` call, by the model, five hits. No citation retry. A retry here re-invokes the
whole agent with the previous messages plus the rejection (`agent_turn_retry`), and
`before_agent` fires again but skips the input check, which already ran for this question. When
the model answers without searching at all, the engine searches on its behalf
(`fallback_search`, recorded in `tool_log` with `by: engine`) before structuring.

## Where the time went

| Part | Time | Share |
|---|---|---|
| Building the agent, input guard, middleware hooks | about 10 ms | 0% |
| Model call 1: decide to search | 568 ms | 9% |
| search_docs (retrieval, context guard) | 105 ms | 2% |
| Model call 2: the answer, in prose | 2517 ms | 40% |
| Model call 3: structuring the prose | 3083 ms | 49% |
| Parse, output guard | about 7 ms | 0% |
| Total | 6306 ms | |

The slowest of the five on this question, for the same reason as the pydantic-ai run: the
answer was written twice. The structuring call wrote more than the draft (323 tokens against
285) because it re-expressed the prose as JSON with four citations.

## Changing the behaviour

- **Get the Answer tool called:** `src/slop_academy/engines/lc_agent.py:FINAL_STEP_HINT`, or
  switch `LCAgentEngine.response_format` to `ProviderStrategy(Answer)` (native structured
  output; Ollama does not enforce it while tools are in the request). Lab 21 compares them.
- **Middleware:** the list in `LCAgentEngine._build_agent`. Order matters: `before_*` hooks
  run first to last, `after_*` hooks last to first. `LCAgentEngine.extra_middleware` is the
  hook for adding your own (it sits after the guardrail middleware and before the limits), so
  a subclass does not have to copy the list.
- **Call limits:** `ToolCallLimitMiddleware` (six `search_docs` calls per invocation) and
  `ModelCallLimitMiddleware` (twelve model calls, `exit_behavior="error"`) close the list.
  Past the tool limit the tool answers with an error message; past the model limit the run
  fails with `usage limit exceeded`, unless an earlier attempt already produced a
  schema-valid answer, which is then finished instead. This run stayed well inside both.
- **Input and output guards:** `GuardrailMiddleware.before_agent` and
  `GuardrailMiddleware.after_model`; both can end the run with `jump_to: "end"`, which is
  declared with `hook_config(can_jump_to=["end"])`.
- **What the tool returns:** `LCAgentEngine._search_docs_tool`. Returning only the new hits
  keeps later tool results short.
- **Retry budget:** `SLOP_OUTPUT_RETRIES`, the loop in `LCAgentEngine.answer`.
