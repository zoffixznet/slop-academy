# PydanticAI agents

A PydanticAI `Agent` bundles a model, instructions, tools and an output type. `Agent(model,
deps_type=Deps, output_type=Answer)` makes every run return a validated `Answer` instance.

## Dependencies

Dependencies are injected per run with `agent.run(prompt, deps=deps)`. Tools and validators read
them from `RunContext[Deps]` as `ctx.deps`, which keeps database clients and configuration out of
global state and makes tests easy to wire.

## Tools

Functions decorated with `@agent.tool` receive the run context as their first argument. The
function signature and docstring become the tool schema the model sees. `@agent.tool_plain` is for
tools that do not need the context.

## Output validators

An `@agent.output_validator` function runs after the output parses. Raising `ModelRetry("reason")`
sends the reason back to the model and asks for a new answer, up to the configured number of
output retries. When retries run out the run fails with `UnexpectedModelBehavior`.

!!! tip "Output modes"
    `ToolOutput` (the default) asks the model to call an output tool. `NativeOutput` uses the
    provider's structured output support, and `PromptedOutput` puts the schema in the prompt.

## Usage limits

`UsageLimits(request_limit=5, tool_calls_limit=3)` stops a run that loops too long by raising
`UsageLimitExceeded`.

## Testing

`TestModel` generates valid data from the schemas without calling an LLM and `FunctionModel` lets a
test script the exact responses. Setting `models.ALLOW_MODEL_REQUESTS = False` makes any real model
request fail, and `agent.override(model=TestModel())` swaps the model inside a test.

# pydantic-evals

pydantic-evals runs a task over a `Dataset` of `Case` objects and scores each output with
evaluators. A custom evaluator subclasses `Evaluator` and implements `evaluate(ctx)`, reading
`ctx.inputs`, `ctx.output` and `ctx.expected_output`. `LLMJudge(rubric=...)` asks a model to grade
the output against a rubric. A case that raises is reported as a failure and the run continues.
