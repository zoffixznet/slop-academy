# Walkthrough: the `pydantic-ai` engine

The same question as the [chain walkthrough](chain.md), through
`src/slop_academy/engines/pydantic_ai.py:PydanticAIEngine`. Retrieval here is not a fixed
step: it is a `search_docs` tool the model decides to call. Citation grounding is an
`@agent.output_validator` that raises `ModelRetry`, and a prose answer is turned into an
`Answer` by a second, tool-free agent. This capture shows that second path, and why it ran.

```sh
uv run python scripts/capture_trace.py pydantic-ai \
  "How do you pause a LangGraph graph to wait for human input, and how do you resume it?"
```

## The trace

```text
engine.answer                            0ms  4683ms  status=answered llm_calls=3 tool_calls=1 retries=0
  guard.input                            0ms     0ms  all pass
  invoke_agent search_agent             23ms  2557ms  (the main agent, with search_docs)
    chat slop-qwen3-4b-instruct         24ms   521ms  prompt=650 completion=34 tokens -> tool call
    execute_tool search_docs           546ms   102ms
      retrieval                        546ms   100ms  k=5 hits=5
      guard.context                    646ms     1ms  indirect_injection: pass
    chat slop-qwen3-4b-instruct        649ms  1929ms  prompt=1876 completion=210 tokens -> text
  invoke_agent structurer             2582ms  2101ms  (the structuring agent, no tools)
    chat slop-qwen3-4b-instruct       2582ms  2099ms  prompt=1648 completion=209 tokens
  guard.output                        4683ms     0ms  all pass
```

PydanticAI emits its own OpenTelemetry spans (`invoke_agent`, `chat <model>`,
`execute_tool <name>`) once `Agent.instrument_all` is on, and those are real active spans: the
app's `retrieval` and `guard.context` nest correctly under `execute_tool search_docs`. Compare
the [LangGraph walkthrough](langgraph.md#the-trace), where they cannot.

1. **`guard.input`** runs before `agent.run_sync()`, in `PydanticAIEngine.answer`. The module
   docstring explains why the guard is not a PydanticAI hook: the engine needs the redacted
   question for retrieval and for the fallback search, and a blocked input that never calls
   the agent is the simplest zero-LLM-call guarantee.
2. **First `chat` span (521 ms):** the model gets the system prompt (the shared one plus
   `SEARCH_FIRST`), the bare question, and two tool definitions: `search_docs` and
   `final_result`. `final_result` is how `ToolOutput(Answer)` asks for the answer, as the
   arguments of a tool call. The model called `search_docs` with
   `"how to pause a LangGraph graph to wait for human input and resume it"`, a light rewrite of
   the question. 34 completion tokens: a tool call is cheap to write.
3. **`execute_tool search_docs` (102 ms):** the tool function inside
   `src/slop_academy/engines/pydantic_ai.py:_build_agent` checks the query's length and runs
   the injection scan on it (a model-written query is untrusted input too), searches, merges the
   hits into `run.retrieved` deduped by id, and returns only this call's new chunks as a
   `<documents>` block. The same five chunks as the other engines.
4. **Second `chat` span (1929 ms):** the history now holds the tool call and the tool result
   (1876 prompt tokens). The model was supposed to call `final_result`. Instead it wrote the
   `Answer` JSON as plain text. The output type is `[ToolOutput(Answer), str]`, so plain text
   is a valid `str` output; `validate_output` let it through because a search had actually run (a query
   the tool rejected would not count, `src/slop_academy/engines/pydantic_ai.py:_searched`).
   Ollama cannot force a tool call, which is why `str` is in the union at all (see
   `PydanticAIEngine.output_type`).
5. **Second `invoke_agent` (2101 ms):** because the result was a `str`,
   `PydanticAIEngine._structure` ran the structuring agent: no tools, output type
   `NativeOutput(Answer)`, so Ollama constrains decoding to the schema. Its prompt is the
   retrieved documents, the question and the draft ("Return the final answer, citing the ids of
   the documents above that support it."). It wrote essentially the same JSON again, this time
   schema-checked, and `citation_problems` found nothing to fix, so there was no
   `structure_answer` retry.
6. **`guard.output`** passed. Note what it could not catch: the answer says to resume with
   "`Command` with `resume=True`", which no retrieved chunk says (the docs pass the value to
   resume with). Every quote was verbatim, so citations passed, and the grounding check only
   looks at retrieval strength. Quote checking proves the quotes exist, not that the prose
   follows from them; the LLM judge in the evals is what scores that.

## The prompts the model saw

```text
call 1  [system] SYSTEM_PROMPT + "The excerpts come from the search_docs tool. Always call
                 search_docs first with a focused query ..."
        [user]   How do you pause a LangGraph graph to wait for human input, ...
        tools:   search_docs(query: str), final_result(answer, citations, refused)
call 2  ... the above, plus
        [assistant] tool_call search_docs({"query": "how to pause a LangGraph graph ..."})
        [tool]      <documents> five <doc> blocks </documents>
call 3  (structuring agent, no tools, response format = Answer schema)
        [system] SYSTEM_PROMPT
        [user]   <documents> ... </documents>
                 Question: ...
                 Draft answer: { "answer": "To pause a LangGraph graph ...", ... }
                 Return the final answer, citing the ids of the documents above ...
```

`SYSTEM_PROMPT` is `src/slop_academy/engines/common.py:SYSTEM_PROMPT`; the search instruction
is `src/slop_academy/engines/pydantic_ai.py:SEARCH_FIRST`.

## Tool calls and retries

One tool call, by the model, five hits, status `ok` (the result's `tool_log`). No retries:
`usage.retries` counts the `ModelRetry` raises (no search yet, or bad citations) that led to
another request, plus structuring retries, and none happened. The run limits are `_REQUEST_LIMIT` = 12 model requests and
`_TOOL_CALLS_LIMIT` = 6 tool calls (`UsageLimits`); a model looping on searches ends in a
`usage limit exceeded` error instead of hanging.

## Where the time went

| Part | Time | Share |
|---|---|---|
| Input guard | under 1 ms | 0% |
| Model call 1: decide to search | 521 ms | 11% |
| search_docs (retrieval and context guard) | 102 ms | 2% |
| Model call 2: the answer, as text | 1929 ms | 41% |
| Model call 3: structuring the same answer | 2099 ms | 45% |
| Output guard | under 1 ms | 0% |
| Total | 4683 ms | |

Almost half the run re-wrote an answer that was already correct JSON. That is the cost of the
prose fallback when the model writes JSON as text rather than calling `final_result`.

## Changing the behaviour

- **Avoid the structuring call:** try `Answer.model_validate_json` on a `str` output in
  `PydanticAIEngine.answer` before calling `_structure`, or subclass and return a different mix
  from `PydanticAIEngine.output_type` (`NativeOutput(Answer)`, `PromptedOutput(Answer)`). The
  module docstring records why `ToolOutput` was chosen: the other modes skipped the search more
  often. Lab 21 measures the modes.
- **Make the model search more or less:**
  `src/slop_academy/engines/pydantic_ai.py:SEARCH_FIRST`, and the "call search_docs first"
  `ModelRetry` in the output validator inside `_build_agent`.
- **Loop limits:** `src/slop_academy/engines/pydantic_ai.py:_REQUEST_LIMIT` and
  `src/slop_academy/engines/pydantic_ai.py:_TOOL_CALLS_LIMIT`.
- **Retry budget:** `SLOP_OUTPUT_RETRIES`, passed to the agent as `retries={"tools":
  _SEARCH_RETRIES, "output": ...}` and used by `_structure`'s own loop;
  `src/slop_academy/engines/pydantic_ai.py:_SEARCH_RETRIES` (1) is how many rejected queries
  the model may correct before the run falls back to searching the question itself.
- **What a tool query may contain:** the length and injection checks at the top of
  `search_docs` inside `_build_agent`; a rejected query becomes a `ModelRetry` the model sees.
