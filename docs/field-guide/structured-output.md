# Structured output validation

## The concept

An LLM produces text. The moment that text needs to drive program logic (branch on a field,
store a score, look up a chunk id) it has to become a typed object first, and the model has
to be trusted precisely as far as "usually produces the right shape" because it will
occasionally produce the wrong one: a missing field, a hallucinated id, a quote that isn't
actually in the source. Structured output validation means two separate things working
together: getting the model to emit something matching a schema (via constrained decoding,
a tool call, or a prompted format), and then checking, in plain code, that the result is
actually usable before anything downstream sees it. The second half is not optional. A
schema-valid object can still be wrong (an id that was never offered, a quote that's
paraphrased instead of verbatim), and only application code that knows the domain can catch
that.

## Where this repo uses it

Every LLM output that feeds program logic is a Pydantic model, defined in
`src/slop_academy/schemas.py`: `Answer` (the study-hall response), `DocGrade` and
`RewriteQuery` (LangGraph's internal grading steps, in `engines/langgraph_rag.py`),
`JudgeVerdict` (the eval judge, in `src/slop_academy/evals/judge.py`), `Question` and `Grade` (the screener).
`Answer` has no default values:

```python
class Answer(BaseModel):
    """The structured answer every engine must produce."""

    # No defaults on purpose: with schema-constrained decoding, optional fields get skipped.
    answer: str = Field(description="the answer in plain prose, or a short refusal message")
    citations: list[Citation] = Field(...)
    refused: bool = Field(...)
```

That comment is load-bearing: see Gotchas below.

**Getting a schema-valid object out of the model** differs by engine, and each one picked
its method for a reason documented in code:

- `chain` (`engines/chain.py`) and `langgraph` (`engines/langgraph_rag.py`) call
  `llm.with_structured_output(Answer, method="json_schema", include_raw=True)`. `json_schema`
  is the method that actually constrains Ollama's decoder to the schema (see Gotchas);
  `include_raw=True` turns a parse failure into data (`{"raw": ..., "parsed": None,
  "parsing_error": ...}`) instead of an exception, so it can be fed back to the model on a
  retry rather than crashing the run.
- `pydantic-ai` (`engines/pydantic_ai.py`) gives the main agent
  `output_type=[ToolOutput(Answer), str]`: the model either calls a `final_result` tool or
  answers in prose, because Ollama can neither force a tool call nor enforce a schema while
  tools are in the request. Prose goes to a second, tool-free agent with
  `output_type=NativeOutput(Answer)`, where constrained decoding works, and is then
  citation-checked with a bounded retry. On the default local model that prose path is the one
  that usually runs. See Gotchas for why the main agent avoids `NativeOutput`.
- `adk` (`engines/adk/agent.py`) doesn't set `output_schema` on the `Agent` at all; it
  prompts for the JSON shape (`ANSWER_FORMAT_HINT` from `engines/common.py`) and validates
  the resulting text explicitly in the Workflow's `validate` node with
  `Answer.model_validate_json(...)`. See the Google ADK page for why.
- `lc-agent` (`engines/lc_agent.py`) passes `response_format=ToolStrategy(Answer)` to
  `create_agent`; when the model answers in prose instead of calling the tool (small local
  models often do), `_structure_prose()` makes one extra `with_structured_output` call to
  turn the draft into a real `Answer`, still subject to the same citation checks afterward.

**Validating what comes back, mechanically, every time**, lives in
`src/slop_academy/citations.py`. `citation_issues()` checks every cited `chunk_id` against
the chunks that were actually retrieved and, for each citation's `quote`, that the quote
appears verbatim (after whitespace, case and typographic-quote normalisation,
`normalise_text()`) inside that chunk's text:

```python
def quote_in_chunk(quote: str, chunk_text: str) -> bool:
    q = normalise_text(quote.strip().strip('"').strip("'").rstrip("."))
    return not q or q in normalise_text(chunk_text)
```

A schema-valid `Answer` with a citation pointing at a chunk id that was never retrieved, or a
quote that doesn't actually appear in that chunk, is not treated as trustworthy just because
it parsed.

**The retry loop** is the same shape in every engine: call the model, check the output
(schema plus citations), and if it fails, feed the specific problem back as an extra message
and try again, bounded by `settings.output_retries` (default 2). `retry_feedback()` in
`engines/common.py` formats the feedback message; `chain.py`'s loop is the clearest version
to read:

```python
for attempt in range(self.settings.output_retries + 1):
    ...
    out = self.generate.invoke({**inputs, "feedback": feedback})
    parsed: Answer | None = out.get("parsed")
    if parsed is None:
        problems = [f"output did not match the Answer schema ({str(err)[:300]})"]
    else:
        problems = citation_problems(parsed, run.retrieved)
        if not problems:
            return run.finish(parsed)
    feedback = [..., HumanMessage(content=retry_feedback(problems))]
```

If every attempt runs out and no schema-valid object ever came back, the run ends in a
structured failure (`RunState.schema_failure`), never a raw exception. If a schema-valid but
still badly-cited answer survives every retry, it's handed to the output guard
(`guardrails/checks.py`'s `check_citations`), which strips bad quotes or blocks the answer
into a refusal, so the final say on "does this leave the engine" is always the guardrail
layer, not the retry loop.

## Design trade-offs and alternatives

**Constrained decoding vs. tool calling vs. prompted JSON.** Constrained decoding
(`json_schema` on Ollama, native structured outputs on OpenAI/Gemini) guarantees the shape
at the token level but, on Ollama specifically, silently drops fields that aren't marked
required (see Gotchas), and it competes with tool calling for the model's attention (see the
PydanticAI gotcha below). Tool calling (PydanticAI's `ToolOutput`, `create_agent`'s
`ToolStrategy`) reuses the same mechanism the model already uses for `search_docs`, which in
practice made it more reliable than a schema-constrained "no tools" call when both needed to
happen in the same turn. Prompted JSON with a format hint and post-hoc validation (the ADK
engine's approach) needs no special decoding support at all, which matters for a framework
whose 2.x `output_schema` + tools combination has a fallback path (an internal synthetic
tool) not worth depending on for a hand-scripted test fake. None of the three is strictly
better; which one actually produces valid output is model- and framework-dependent, which is
exactly why the mechanical citation check exists regardless of how the shape was obtained.

**Validate-and-retry vs. trust-the-schema.** A framework enforcing a schema at decode time
still doesn't know what a valid `chunk_id` is for this request, or whether a quote is real;
that's domain knowledge only the application has. Skipping the mechanical check because "the
schema already validated it" is the most common way a RAG demo quietly starts hallucinating
citations while still looking clean in the code.

## Gotchas actually hit in this codebase

- **`json_schema` is the `with_structured_output` method that actually works on Ollama.**
  Documented directly in `engines/chain.py` and `engines/langgraph_rag.py`. Other methods
  exist in LangChain's API surface but this is the one that constrains Ollama's decoder.
- **Constrained decoding skips optional fields, so `Answer` has no defaults.** With
  schema-constrained decoding, a field with a default can simply be omitted by the model
  instead of filled in, which is the opposite of what a default is usually for. Every field
  on `Answer` is required with no default (`schemas.py`).
- **`NativeOutput`/`PromptedOutput` skip the tool call.** `engines/pydantic_ai.py`'s module
  docstring: with a local qwen3 model and a `search_docs` tool in the same run, wrapping
  `output_type` in `NativeOutput`/`PromptedOutput` was observed to skip the tool entirely and
  hallucinate an answer, while `ToolOutput` reliably called the tool first. The main agent
  therefore uses `[ToolOutput(Answer), str]`, and `NativeOutput(Answer)` appears only on the
  tool-free agent that structures prose answers.
- **Ollama ignores `tool_choice`.** `engines/lc_agent.py`: `ChatOllama` accepts
  `create_agent`'s `tool_choice="any"` but `bind_tools` doesn't forward it on Ollama, so
  the usual "force a tool call" mechanism is a no-op. The engine gets the model to call the
  `Answer` tool by spelling out the final step in the system prompt instead
  (`FINAL_STEP_HINT`), and falls back to a structuring call (`_structure_prose`) when the
  model answers in prose anyway.
- **A quote check is not a substring match on raw text.** Typographic quotes, markdown
  emphasis and link syntax, and whitespace differences between how a doc renders and how a
  model copies from it all break a naive substring check; `citations.py`'s
  `normalise_text()` exists specifically to make "copied verbatim" survive those differences
  without becoming so lax that a paraphrase passes.
- **A schema-valid object can still be a bad answer.** Citation validity is checked
  separately from schema validity everywhere; `src/slop_academy/evals/evaluators.py`'s `StructureChecks`
  reports `schema_valid` and `citations_valid` as two different assertions for exactly this
  reason.
- **Anything you ask for as prose comes back as prose.** The screener's `Grade` used to take
  covered and missed points as free text, with the rubric shown to the grader as
  `point (chunk_id: ...)`. A small model copied those ids into its points and notes, wrote
  one long paragraph, and repeated its follow-up question inside it. The fix was more
  structure, not more prompt: rubric points are referenced by number (`covered: list[int]`,
  checked against the rubric and retried like any citation problem), the verdict has its
  own short `summary` field, and the chunks behind each point are resolved in code.
  `src/slop_academy/text.py` still scrubs raw ids out of whatever prose remains.
- **Free-text fields need their own clean-up.** A schema-valid `answer` string can still end
  with an unmatched ```` ``` ````. `tidy_fences()` in `src/slop_academy/text.py` drops a stray
  trailing fence and closes an unclosed block without touching well-formed code; every
  engine calls it in `RunState.finish()`, and the CLI and web app apply it again when they
  display text (it is idempotent), so older saved results render the same way.

## Questions you should be able to answer

- **How do you get an LLM to produce output you can trust in code?** Constrain or coerce the
  shape (schema-constrained decoding, a tool call, or a prompted format with a
  post-hoc parse), then validate the content mechanically against what the request actually
  provided (retrieved chunk ids, quotes that appear verbatim), and retry with the specific
  validation error fed back to the model, bounded, before giving up.
- **What do you do when the model's output doesn't validate?** Feed the exact problem back
  as a new message and retry, up to a fixed budget (`output_retries`, default 2 here); if it
  never validates, fail with a structured error rather than passing bad data downstream or
  raising an unhandled exception.
- **Why doesn't a JSON-schema-valid response mean the answer is trustworthy?** The schema
  only constrains shape (a string here, a list there); it says nothing about whether a cited
  chunk id was ever offered to the model or whether a quoted span is real. That's checked
  separately, in `citations.py`, against the actual retrieved chunks.
- **Have you hit cases where structured-output methods behave differently across
  frameworks/models?** Yes: on Ollama, LangChain's `with_structured_output` needs
  `method="json_schema"` specifically; PydanticAI's `NativeOutput` skips tool calls that
  `ToolOutput` doesn't; `bind_tools(tool_choice=...)` is silently ignored on Ollama.
- **Why give `Answer` no default values?** Because a schema-constrained decoder can treat a
  defaulted field as optional and omit it outright, which defeats the point of asking for it.
- **How would you validate output from a framework that doesn't support tools plus a schema
  in the same call?** Prompt for the exact JSON shape, parse it explicitly
  (`Answer.model_validate_json`), and run the same mechanical checks you'd run on any other
  engine's output; that's what the ADK engine does.
