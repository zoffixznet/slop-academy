# Exercise 08: pydantic-ai stopped searching on its own

## The report

> pydantic-ai got slower and its answers stopped improving with follow-up searches.
> `./slop ask -e pydantic-ai --json` shows `"tool_calls": 0` and a trace with `fallback_search` on
> every question, where it used to call `search_docs` itself, sometimes twice. The other
> engines are fine, and the model has not changed.

## Reproduce

```bash
git switch -c hunt-08
git apply scripts/exercises/08-tool-schema.patch
git commit -qam "Exercise 08"
```

With the chat model:

```bash
./slop ask -e pydantic-ai --json "How do output validators work in PydanticAI?" \
  | jq '{status, error, trace, tool_calls: .usage.tool_calls, llm_calls: .usage.llm_calls}'
```

With tracing on (`make phoenix-up`, then `SLOP_TRACING=phoenix` in front of the same command),
open the run in Phoenix and read what went back to the model after each tool call.

Offline check (fails until fixed):

```bash
uv run pytest -q tests/test_engine_pydantic_ai.py::test_happy_path_searches_then_answers_with_valid_citation
```

## Hints

<details><summary>Hint 1</summary>

`tool_calls` counts calls that reached the tool function. If the model asked for a search and
the count is zero, something rejected the call before the function ran.

</details>

<details><summary>Hint 2</summary>

The model sees the tool as a JSON schema built from the function signature. A `FunctionModel`
in a test receives it in `AgentInfo.function_tools`: print each tool's
`parameters_json_schema`, and ask whether a real query could ever satisfy it.

</details>

## Done when

- the offline check and `make test` pass;
- `./slop ask -e pydantic-ai --json` shows `search_docs` steps and a non-zero `tool_calls` again;
- you can say what the constraint was meant to enforce, and where that rule is better enforced.
