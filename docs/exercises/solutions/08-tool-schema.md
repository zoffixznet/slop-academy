# Solution 08: a search_docs schema no real query can satisfy

## Diagnosis path

1. **Read the counters.** `usage.tool_calls` is incremented inside `search_docs` itself
   (`src/slop_academy/engines/pydantic_ai.py`), so zero means the function never ran. The trace
   (`agent_run`, `fallback_search`, `structure_answer`) says the agent run ended in
   `UnexpectedModelBehavior` and the engine fell back to searching on the model's behalf. So the
   model did ask to search, and something between its call and the function rejected it.
2. **See what the model was told.** In a trace (Phoenix, or any `FunctionModel` test that
   prints the messages it receives), the request after each `search_docs` call carries a retry
   prompt instead of a tool result:

   ```
   [{'type': 'string_pattern_mismatch', 'loc': ('query',),
     'msg': "String should match pattern '^\\S+$'", 'input': 'output validators pydantic'}]
   ```

   After the default single tool retry, PydanticAI gives up with
   `Tool 'search_docs' exceeded max retries count of 1`.
3. **Read the schema.** `AgentInfo.function_tools[0].parameters_json_schema` shows
   `{"query": {"type": "string", "minLength": 1, "pattern": "^\\S+$"}}`. The signature now reads
   `query: Annotated[str, Field(min_length=1, pattern=r"^\S+$")]`. `^\S+$` means "one or more
   non-space characters and nothing else": a single word. Every natural search query has a space
   in it.

## Root cause

The intent, per the comment, was "reject blank queries in the schema". `\S` (at least one
non-space character somewhere) expresses that; anchoring it as `^\S+$` forbids spaces entirely.
Tool argument validation runs before the function, so the model gets a validation error it
cannot act on (a small model will not guess "use one word"), retries once, and the run fails
over to the engine's fallback path. The fallback hides most of the damage: answers still come
back, just slower and from one engine-chosen search instead of the model's own.

## Fix

Drop the pattern. `min_length=1` is enough for the schema, and the tool body already rejects
empty or oversized queries with a helpful `ModelRetry` through `check_length()`:

```python
@agent.tool
async def search_docs(ctx: RunContext[Deps], query: str) -> str:
```

If you want a schema-level rule, keep it one the model can read and satisfy: a `description`
saying what a good query looks like, and constraints that a reasonable call always meets.

## Why the suite caught it

Every PydanticAI engine test scripts a realistic `search_docs` call with a multi-word query,
so the schema rejected it and the tests failed. A test that called the tool with a single
keyword would have passed.

## Takeaways

- A tool schema is part of the prompt. Every constraint in it must be satisfiable by a model
  reading only the schema and the description, and the error it produces must say how to fix
  the call.
- Watch fallback paths in metrics: an engine that "still answers" through its fallback on every
  question is broken, and `tool_calls` per question (lab 26) shows it at a glance.
- Regex anchors change meaning completely. Test a validator with the inputs it must accept.
