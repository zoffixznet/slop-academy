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
`JudgeVerdict` (the eval judge, in `src/slop_academy/evals/judge.py`, a PydanticAI
`Agent(output_type=JudgeVerdict, retries=2)`), `Question` and `Grade` (the screener).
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
  `output_type=[ToolOutput(Answer), str]` and `retries={"tools": 1, "output": output_retries}`:
  the model
  either calls a `final_result` tool or answers in prose, because Ollama can neither force a
  tool call nor enforce a schema while tools are in the request. An `@agent.output_validator`
  raises `ModelRetry` with the citation problems on an `Answer`, and also when no
  `search_docs` call has happened yet (an answer from memory is rejected before its citations
  are even looked at); it lets prose through. Prose goes to a second, tool-free agent with
  `output_type=NativeOutput(Answer)`, where constrained decoding works, and is then
  citation-checked with a bounded retry in `_structure()`. The validator keeps the last
  schema-valid `Answer` on the run's deps, so when PydanticAI gives up
  (`UnexpectedModelBehavior`) a well-formed but badly cited answer still reaches the output
  guard instead of becoming an error. On the default local model the prose path is the one
  that usually runs. See Gotchas for why the main agent avoids `NativeOutput`.
- `adk` (`engines/adk/agent.py`) doesn't set `output_schema` on the `Agent` at all; it
  prompts for the JSON shape (`ANSWER_FORMAT_HINT` from `engines/common.py`) and validates
  the resulting text explicitly in the Workflow's `validate` node: strip a code fence the
  model may have wrapped it in (`_strip_code_fence`), then `Answer.model_validate_json(...)`,
  then the citation check. A retry routes back to the agent as a fresh turn, so the feedback
  message resends the excerpts along with the problems. See the Google ADK page for why.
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
    q = normalise_quote(quote)
    return bool(q) and q in normalise_text(chunk_text)
```

`normalise_quote()` normalises first and only then strips the quotation marks and final
period a model wraps a quote in, so typographic marks (`“...”`) are dropped too; stripping
before normalising missed them and rejected correct quotes.

A schema-valid `Answer` with a citation pointing at a chunk id that was never retrieved, or a
quote that doesn't actually appear in that chunk, is not treated as trustworthy just because
it parsed.

**The retry loop** is the same shape in every engine: call the model, check the output
(schema plus citations), and if it fails, feed the specific problem back as an extra message
and try again, bounded by `settings.output_retries` (default 2). `retry_feedback()` in
`engines/common.py` formats the feedback message; `chain.py`'s loop is the clearest version
to read:

```python
last_valid: Answer | None = None
for attempt in range(self.settings.output_retries + 1):
    ...
    out = self.generate.invoke({**inputs, "feedback": feedback})
    parsed: Answer | None = out.get("parsed")
    if parsed is None:
        problems = [run.schema_problem(err, raw)]
    else:
        last_valid = parsed
        problems = citation_problems(parsed, run.retrieved)
        if not problems:
            return run.finish(self.revise(run, inputs, parsed))
    feedback = [..., HumanMessage(content=retry_feedback(problems))]
if last_valid is not None:
    return run.finish(last_valid)
return run.schema_failure(problems)
```

`run.schema_problem()` names what failed (the field and pydantic's message, or the position of
a JSON error) without quoting the reply: the parser's own message repeats the rejected text,
and that text can hold the system prompt or someone's contact details. The screener's
`_structured_call()` builds its retry feedback, and the error it raises when no attempt
parses, from the same structured fields (`src/slop_academy/engines/common.py:parse_error_detail`).

`revise()` is a no-op by default; it is the hook lab 38 uses for a self-critique pass on an
answer that already passed the check.

If every attempt runs out and no schema-valid object ever came back, the run ends in a
structured failure (`RunState.schema_failure`), never a raw exception. If any attempt
produced a schema-valid answer, the last one is handed to the output guard even when a later
retry came back malformed (`guardrails/checks.py`'s `check_citations`), which strips bad
quotes or blocks the answer into a refusal, so the final say on "does this leave the engine"
is always the guardrail layer, not the retry loop. The `langgraph` engine's `validate` node,
`lc-agent`, the ADK `validate` node and the screener's `_structured_call()` all follow the
same rule.

## Design trade-offs and alternatives

**Constrained decoding vs. tool calling vs. prompted JSON.** Constrained decoding
(`json_schema` on Ollama, native structured outputs on OpenAI/Gemini) guarantees the shape
at the token level (the sampler only chooses among tokens the schema allows; see
[tokens, sampling and logprobs](tokens-and-sampling.md)) but, on Ollama specifically, silently drops fields that aren't marked
required (see Gotchas), and it competes with tool calling for the model's attention (see the
PydanticAI gotcha below). Tool calling (PydanticAI's `ToolOutput`, `create_agent`'s
`ToolStrategy`) reuses the same mechanism the model already uses for `search_docs`, which in
practice made it more reliable than a schema-constrained "no tools" call when both needed to
happen in the same turn. Prompted JSON with a format hint and post-hoc validation (the ADK
engine's approach) needs no special decoding support at all, which matters for the ADK
engine: `LiteLlm` would pass `output_schema` through alongside the tools, but Ollama does not
enforce a JSON schema while tools are in the request. None of the three is strictly
better; which one actually produces valid output is model- and framework-dependent, which is
exactly why the mechanical citation check exists regardless of how the shape was obtained.

**Tool calls are structured output too.** A tool call's arguments are a JSON object that a
schema describes, and they reach the program through the same three routes: native tool
calling, constrained decoding with the tool list in the prompt ("JSON mode"), or prompted
JSON that a framework parses out of the text (ADK's `LiteLlm` does this when there are no
structured calls). The trade-offs above carry over, plus one of their own: a schema that
allows only calls leaves the model no way to ask for a missing argument.
[Benchmarking tool calling](tool-protocols.md#benchmarking-tool-calling) in the tool
protocols page measures the routes against each other per framework.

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
  separately from schema validity everywhere; `src/slop_academy/evals/evaluators.py`'s
  `StructureChecks` reports `schema_valid` and `citations_valid` as two different assertions
  for exactly this reason, and scores `citations_valid` from the output guard's verdict rather
  than from the returned answer, because by then bad quotes have already been blanked and an
  unknown id has already become a refusal, so re-checking the answer would always pass.
- **Optional means optional, not defaulted-and-hoped-for.** `Grade` keeps defaults on
  `citations` and `follow_up` because a grade genuinely may have neither; the screener resolves
  the chunks behind each rubric point in code instead of requiring the model to repeat them.
  The rule from `Answer` is about fields the program needs every time.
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

## Common mistakes

- **Trusting an output mode because it works on another provider.** Lab 21's runs on the local
  model: `with_structured_output(method="function_calling")` on `chain` failed 39 of 40 (the
  model answered without calling the function, so there was nothing to parse); LangChain's
  `ProviderStrategy` on `lc-agent` crashed 29 of 40 ("Native structured output expected valid
  JSON ... Expecting value: line 1 column 1"); and ADK with `output_schema` crashed 40 of 40,
  not because the output was wrong but because the framework handed back an already-parsed
  dict where the glue code expected a string. With the default modes, malformed output after
  retries was 1 of 435 rows
  ([failure mode 6](failure-modes.md#6-malformed-structured-output-after-retries)).
- **A normaliser that removes words.** Exercise 03 adds a `_FILLER` pattern that strips short
  function words, `not` and `no` among them, so
  `quote_in_chunk("the checkpointer is shared", "The checkpointer is not shared.")` returns
  `True`. The tell was that the dashboard improved: fewer retries and no rejected quotes,
  because the metric that measures the check reported the leniency as a win. Normalisation for
  a verbatim check may only remove differences that cannot change meaning
  (`docs/exercises/03-citation-normaliser.md`).
- **Counting an empty quote as verified.** `quote_in_chunk` once returned `True` for a quote
  with nothing left after normalisation (empty, spaces, only quotation marks or a period), so
  every engine and the evals treated `"quote": ""` as checked. It is now a bad quote, blanked
  by the output guard with the usual `warn`, and a quote the guard already blanked stays a
  `warn` on a second look rather than turning into a `pass`
  (`tests/test_property_citations.py:test_citation_guard_verdicts`).
- **A quote that starts or ends inside a link.** `normalise_text` reduced whole markdown links
  to their text, so a quote cut through one ("Read [the LCEL") was never found. What is left of
  the link (its closing bracket and the parenthesised URL, possibly cut short) and any stray
  brackets are now dropped on both sides before matching.
- **Stripping quotation marks before normalising.** Models wrap quotes in typographic marks;
  `strip('"')` ran first and left them in place, and correct quotes were rejected. `normalise_quote`
  normalises first (`tests/test_property_citations.py:test_surface_changes_to_a_copied_span_are_tolerated`).
- **Blanking every quote of a chunk cited twice.** The output guard once blanked per chunk id;
  a chunk cited twice, once with a good quote and once with a bad one, lost both.
  `check_citations` now decides per citation
  (`src/slop_academy/guardrails/checks.py:check_citations`).
- **Discarding the last valid object when the final retry is malformed.** The `chain` engine
  and the screener's `_structured_call()` both used to end in a schema failure when the last
  attempt failed to parse, even though an earlier attempt had produced a schema-valid object
  with a fixable problem; both now keep `last_valid`
  (`tests/test_engine_chain.py:test_a_malformed_last_retry_keeps_the_earlier_schema_valid_answer`,
  `tests/test_screener_structured.py:test_a_malformed_last_attempt_falls_back_to_the_earlier_valid_object`).
- **Paying for the third attempt at a paraphrase.** On the full golden set 54 of 243 answers
  (22%) ended with a quote removed, every one of them after using both retries; cases that
  retried twice had a median latency of 6.8 s against 2.6 s with none. A verbatim check cannot
  be prompted into a small model; the retry is where the latency goes and it rarely fixes the
  quote ([failure mode 2](failure-modes.md#2-paraphrased-quotes),
  [failure mode 12](failure-modes.md#12-latency-outliers)).
- **A chunk id copied with a typo.** `ff7-6d4deff7` for `ff776d4deff7`: schema-valid, cited,
  and not one of the provided documents. The check's message lists the valid ids, two retries
  did not fix it, and the case ended as a refusal. Rare once retries exist (2 of 258), and the
  only reason the id is twelve hex characters rather than a path is that a model copies the
  former more reliably ([failure mode 1](failure-modes.md#1-unfounded-citations)).
- **Reading `schema_valid` and `citations_valid` as "the answer is right".** 14 of the 189
  citation-clean answers on the full golden set had none of the expected sources in their top
  5: a verbatim quote from a real retrieved chunk about something else. Only the judge, or a
  hand label, catches the semantic kind.
- **A tool schema no real argument can satisfy.** Exercise 08 gives `search_docs` a
  `pattern=r"^\S+$"` meant to reject blank queries; it rejects every query with a space, the
  model gets a validation error it cannot act on, PydanticAI retries once and gives up, and
  every question ends in `fallback_search` with `tool_calls: 0`. Argument validation and
  output validation both go back to the model as retry prompts, and a small model cannot
  guess "use one word" (`docs/exercises/08-tool-schema.md`).
- **A stray code fence in a valid string.** A schema-valid `answer` that ends in an unmatched
  ```` ``` ```` rendered as a broken block in the web app and the CLI; `tidy_fences()` is
  applied in `RunState.finish()` and again at display
  (`tests/test_engine_chain.py:test_stray_trailing_code_fence_is_dropped_from_the_answer`).

## How to debug it

- **The verdicts on the result.** `./slop ask -e <engine> --json "<question>" | jq '{status,
  error, trace, retries: .usage.retries, verdicts}'`. A schema failure is `status: "error"`
  with `model output failed validation after N retries: <last problem>` and an
  `output/schema:block` verdict; a citation block is `output/citations:block` with the valid
  ids in its reason; a blanked quote is `output/citations:warn` with how many were removed.
- **The step names.** Each engine's retry shows in the trace under its own name:
  `generate_retry` (`chain`, `langgraph`), `validate` (`langgraph`), `agent_turn_retry` and
  `structure_answer` (`lc-agent`), `structure_answer` and `fallback_search` (`pydantic-ai`),
  `agent_retry` (`adk`). The walkthroughs under `docs/field-guide/walkthroughs/` show each.
- **The message the model got back.** `retry_feedback()` builds it from the problems; in a
  trace it is the last `HumanMessage` on the retry's `ChatOllama` span, and the previous
  attempt's raw output is the `AIMessage` before it. With a scripted model,
  `tests/test_engine_chain.py:test_invalid_json_is_retried_with_feedback` shows the shape;
  with PydanticAI's `FunctionModel`, print the messages the function receives.
- **A quote by hand.** `uv run python -c 'from slop_academy.citations import quote_in_chunk,
  normalise_text; ...'` against the chunk text from `./slop search --full`; compare
  `normalise_text` of both sides to see what the check sees. `./slop explain` reuses the same
  check and narrows a citation to the lines its quote sits on
  (`src/slop_academy/explain.py:quote_lines`).
- **The eval columns.** `schema_valid` and `citations_valid` per row, `retries` and
  `output_tokens` in the usage columns, `mean_retries` in the summary. On a report:
  `[.cases[] | select(any(.verdicts[]; .check=="citations" and .status=="warn"))] | length`
  counts blanked quotes, `.cases[] | select(.status=="error" or .status=="crashed") |
  "\(.id): \(.error[:120])"` lists the hard failures, and a row whose `output_tokens` is close
  to `llm_calls × 2048` hit the output cap rather than the schema.
- **Which mode is in use.** `ChainEngine.structured_method`, `LCAgentEngine.response_format()`
  and `PydanticAIEngine.output_type()` are the switches lab 21 flips; a subclass registered
  as an engine runs the same evals, so the comparison is a paired diff.
- **Property tests.** `tests/test_property_citations.py` states the contract of the quote
  check (a copied span is found, one changed word is rejected, surface changes are tolerated,
  normalising is idempotent); a change to `normalise_text` that breaks one of them is the
  exercise 03 mistake.

## In production

- **A provider that enforces schemas changes the mode, not the check.** OpenAI's and Gemini's
  native structured outputs hold alongside tools and `tool_choice` works, so `NativeOutput`,
  `ProviderStrategy` and `output_schema` become the reliable choices and the prose fallbacks
  go quiet; lab 17 (provider swap) and lab 21 measure it. The citation check still runs: a
  schema cannot know which chunk ids were retrieved.
- **Retries are cost and latency.** Each retry is a full model call with the previous answer
  and the feedback appended, so the prompt grows; `output_retries` is the knob, 2 by default.
  On a paid API, measure `mean_retries` and the share of cases that still end in a `warn`
  after every retry; the warn-and-blank rule already means a second quote retry buys little.
- **Caps on output.** `num_predict=2048` on the LangChain path and PydanticAI's `UsageLimits`
  (12 requests, 6 tool calls) are what end a runaway; set the provider's equivalent
  (`max_tokens`) on every path, or a model that loops inside its JSON runs to the timeout.
- **Streaming shows text the checks have not seen.** A streamed draft arrives before the
  citation check and the output guard; the final result is the only trusted one and the
  client must replace the draft with it (lab 16). Structured output over a tool call does not
  stream token by token on Ollama at all: the call arrives as one chunk at the end.
- **The schema is a contract across the system.** `Answer` is read by every engine, the
  evals, the web renderer and the saved reports. A new field has no default (constrained
  decoding) and so changes what every engine must produce; old saved rows lack it. The
  screener took the other route for old sessions: convert on read (`_grade_feedback`) rather
  than migrate.
- **The judge is structured output too.** `JudgeVerdict` comes from a PydanticAI agent with
  its own retries; a judge call that never parses becomes a `judge_error` row, not a crashed
  run, and `faithful`/`coverage` are computed over the rows the judge scored.
- **Defence in depth, in order.** Schema (decoder or parse), domain check (ids and quotes),
  output guard (block, warn, canary, grounding), then the eval's own assertions on the stored
  verdicts. Each layer catches what the previous one cannot see, and the guard, not the retry
  loop, has the final say on what leaves the engine.
- **Keep PII out of the feedback loop.** The retry message quotes the model's previous
  output; the question that reaches the model is already redacted, and the engines keep raw
  PII out of their traces, so a retry never re-introduces what the input guard removed.

## Questions you should be able to answer

- **How do you get an LLM to produce output you can trust in code?** Constrain or coerce the
  shape (schema-constrained decoding, a tool call, or a prompted format with a
  post-hoc parse), then validate the content mechanically against what the request actually
  provided (retrieved chunk ids, quotes that appear verbatim), and retry with the specific
  validation error fed back to the model, bounded, before giving up.
- **What is the difference between schema validation and content validation, and where does
  each live here?** Schema validation is the framework's (`with_structured_output`, a
  `ToolOutput`, `model_validate_json`) and says the object has the right fields and types.
  Content validation is `citations.py`: the ids were retrieved and the quotes are in those
  chunks. The first cannot do the second, because it does not know the request.
- **How does each engine get a typed object out of the model?** `chain` and `langgraph`:
  `with_structured_output(method="json_schema", include_raw=True)`. `pydantic-ai`:
  `[ToolOutput(Answer), str]` with an output validator, prose structured by a tool-free
  `NativeOutput` agent. `lc-agent`: `ToolStrategy(Answer)`, prose structured by one
  `json_schema` call. `adk`: a prompted JSON shape parsed with `model_validate_json` in a
  workflow node. Five ways, one `Answer`, one citation check.
- **What do you do when the model's output doesn't validate?** Feed the exact problem back
  as a new message and retry, up to a fixed budget (`output_retries`, default 2 here); if it
  never validates, fail with a structured error rather than passing bad data downstream or
  raising an unhandled exception.
- **Why keep the last schema-valid answer when a later retry comes back malformed?** Because
  the output guard can still do something useful with it: blank a bad quote with a warning,
  or turn an unknown id into a refusal. Throwing it away turns a fixable answer into an
  error, which is what the engines did until the tests for it were written.
- **What does the output guard do with a bad quote, and with an unknown id, and why the
  difference?** A quote that is not in its chunk is blanked and the verdict is `warn`: the
  citation still points at a chunk the model was shown. An id that was never retrieved, or no
  citation at all, blocks the answer into a refusal: there is nothing behind the claim.
- **Why doesn't a JSON-schema-valid response mean the answer is trustworthy?** The schema
  only constrains shape (a string here, a list there); it says nothing about whether a cited
  chunk id was ever offered to the model or whether a quoted span is real. That's checked
  separately, in `citations.py`, against the actual retrieved chunks, and even a verbatim
  quote can be about something else.
- **How do you normalise a quote without accepting paraphrases?** Remove only differences that
  cannot change meaning: whitespace, case, typographic quotes and dashes, markdown link and
  emphasis syntax, surrounding quotation marks and a final period. Removing words, even
  filler, lets a quote that says the opposite pass.
- **Have you hit cases where structured-output methods behave differently across
  frameworks/models?** Yes: on Ollama, LangChain's `with_structured_output` needs
  `method="json_schema"` specifically (`function_calling` failed 39 of 40 cases); PydanticAI's
  `NativeOutput` skips tool calls that `ToolOutput` doesn't; `ProviderStrategy` crashed 29 of
  40; `bind_tools(tool_choice=...)` is silently ignored.
- **Why give `Answer` no default values?** Because a schema-constrained decoder can treat a
  defaulted field as optional and omit it outright, which defeats the point of asking for it.
- **Why does the PydanticAI validator reject an `Answer` when no tool was called?** A
  schema-valid answer produced without a search is an answer from memory with invented
  citations; rejecting it with "call `search_docs` first" costs one retry and is cheaper than
  letting the citation check fail on ids that cannot exist.
- **How do you tell a runaway generation from a schema problem?** `output_tokens` close to
  `llm_calls × 2048` (the output cap) and tens of seconds per attempt: the model never closed
  its JSON. The fix is a cap and a timeout, not a different schema.
- **How is `citations_valid` scored in the evals, and why from the guard's verdict?** From the
  `output/citations` verdict the engine recorded, because by the time the answer is returned
  bad quotes are blanked and unknown ids are refusals, so re-checking the final answer would
  always pass.
- **How would you validate output from a backend that won't enforce a schema while tools are
  in the same request?** Prompt for the exact JSON shape, parse it explicitly
  (`Answer.model_validate_json`), and run the same mechanical checks you'd run on any other
  engine's output; that's what the ADK engine does.
- **What changes with a provider that enforces schemas natively?** The mode: native or
  provider structured output becomes reliable alongside tools, `tool_choice` works, and the
  prose fallbacks stop running. The content check and the retry bound stay, because neither
  depends on how the shape was obtained.
