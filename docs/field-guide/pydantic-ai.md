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
async def validate_output(ctx: RunContext[Deps], output: Answer) -> Answer:
    ...
    if deps.run.usage.tool_calls == 0:
        raise ModelRetry("You have not called search_docs yet. ...")
    problems = citation_problems(output, deps.run.retrieved)
    if problems:
        raise ModelRetry(retry_feedback(problems))
    return output
```

which both forces the model to actually retrieve before answering and rejects a citation that
doesn't check out against `citations.py`, up to `retries={"output": settings.output_retries}`
configured on the `Agent`.

`UsageLimits(request_limit=12, tool_calls_limit=6)` caps how far one run can go, so a model
stuck looping on tool calls fails with a structured `UsageLimitExceeded` instead of hanging.
When the run exhausts its retries without ever producing a valid answer, `deps.last_valid`
(the last schema-valid `Answer` the output validator saw, even if it was rejected for a bad
citation) is a fallback so the engine still has something to hand the output guard rather
than nothing.

`src/slop_academy/llm.py`'s `pydantic_ai_model()` builds the Ollama model:
`OllamaModel(tag, provider=OllamaProvider(base_url=.../v1), settings=...)`, with
`openai_reasoning_effort="none"` to disable Qwen3's thinking mode over the OpenAI-compatible
endpoint (see Gotchas). The eval judge (`src/slop_academy/evals/judge.py`) is also a plain PydanticAI `Agent`
with `output_type=JudgeVerdict`, reusing the exact same framework for a different job:
scoring, not answering.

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
the loop instead of hand-rolling one. Same check, different owner of the control flow; which
is better depends on whether you'd rather see the retry loop explicitly in your own code or
delegate it to the framework once it's configured correctly.

## Gotchas actually hit in this codebase

- **`NativeOutput`/`PromptedOutput` skip the tool call.** The module docstring is explicit:
  with a local qwen3 model and a `search_docs` tool available in the same run, wrapping
  `output_type` in `NativeOutput` or `PromptedOutput` was observed to skip the tool entirely
  and hallucinate an answer, while the default `ToolOutput` mode (triggered by leaving
  `output_type=Answer` as a plain type) reliably called the tool first. This is why the engine
  deliberately does *not* wrap `Answer` in `NativeOutput`.
- **The pre-run hook fires too late to redact input.** PydanticAI 2.31.1 has
  `pydantic_ai.capabilities.Hooks` with `before_run`/`before_model_request` entries, but
  probing it directly showed `agent.run()` has already fixed the prompt text as its first
  `UserPromptPart` before any hook runs; mutating `ctx.prompt` inside a `before_run` hook
  doesn't change what gets sent. Because the input guard also decides `run.clean_question`
  (the redacted text that must reach both retrieval and the model), it has to run *before*
  `agent.run()` is called at all, not inside a hook. As a side benefit, this guarantees a
  blocked input costs zero LLM calls: `agent.run()` is simply never invoked.
- **`thinking=False` is silently dropped for Ollama profiles.** `llm.py`'s comment:
  `reasoning_effort="none"` is what actually gets forwarded to and honoured by Ollama over
  the OpenAI-compatible endpoint; a plain `thinking=False` setting is not.
- **PydanticAI's own `usage.tool_calls` undercounts rejected calls.** `search_docs`'s
  comment: PydanticAI's usage tracking only counts tool calls that didn't end in a
  `ModelRetry`, so the engine keeps its own `run.usage.tool_calls` counter, incremented on
  every attempt including ones the tool itself rejects.

## Questions you should be able to answer

- **Tell me about a PydanticAI agent you built.** A typed agent (`Agent[Deps, Answer]`) with
  a real retrieval tool the model calls itself, dependency-injected runtime state instead of
  globals, and an output validator that raises `ModelRetry` until the answer cites real,
  retrieved documentation with a verbatim quote.
- **How does PydanticAI validate output?** `output_type` gives a target schema (here via
  `ToolOutput`, the default mode for a plain type); an `@agent.output_validator` can further
  reject a schema-valid result by raising `ModelRetry`, which the framework turns into
  another model call with the rejection reason attached.
- **What's `ModelRetry` for?** Rejecting an output (or a tool call's arguments) that's
  syntactically valid but semantically wrong, forcing another attempt with feedback, bounded
  by a configured retry count, instead of either accepting bad output or crashing the run.
- **How do you cap how far an agent loop can run?** `UsageLimits(request_limit=..,
  tool_calls_limit=..)` passed into `agent.run_sync`; exceeding either raises a structured
  `UsageLimitExceeded` rather than looping indefinitely.
- **Have you hit a case where a structured-output mode interacted badly with tool calling?**
  Yes: PydanticAI's `NativeOutput`/`PromptedOutput` caused a local model to skip an available
  tool and hallucinate instead of retrieving first; the default `ToolOutput` mode didn't have
  that problem.
- **Why pass dependencies explicitly instead of reading them off `self`?** Explicit
  dependency injection through `RunContext` keeps a run's state scoped to that run, makes
  tools and validators testable without constructing a whole engine instance, and avoids
  hidden coupling between concurrent runs.
