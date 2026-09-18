# Lab 09: serve an engine behind FastAPI with streaming and a token budget

## Goal

Wrap one `Engine` in a FastAPI endpoint that streams the answer as it's generated and cuts
the response off if it exceeds a configured token budget.

## Background

`src/slop_academy/engines/base.py`'s `Engine.answer(question) -> EngineResult` is
synchronous and all-or-nothing: it returns a complete, validated `EngineResult` (schema
checked, citations checked, guardrails applied) or nothing at all. That's the right contract
for the CLI and for evals, where a partial, unvalidated answer isn't useful. A streaming HTTP
endpoint wants the opposite experience for a human watching text arrive, while still needing
the same validation once the full answer is assembled: a citation or schema problem can't be
caught from the first few tokens of a streamed response.

## Where to work

- `src/slop_academy/engines/base.py` and `src/slop_academy/engines/chain.py`: the `chain`
  engine's `self.generate` is a LangChain `Runnable` built from a `ChatPromptTemplate` piped
  into `with_structured_output(...)`; the underlying `ChatOllama` model supports token
  streaming, which is the natural engine to start from (its control flow is the least
  layered of the three LangChain-based engines).
- `src/slop_academy/schemas.py`: `Usage.output_tokens`, the existing place a token count is
  tracked per call, worth reusing as the running total a budget is checked against.
- `src/slop_academy/config.py`: add a token-budget setting alongside `llm_timeout_s` and
  `output_retries`, which follow the same "a limit the app enforces, not the framework"
  pattern.

## Hints

- The `Engine` interface as it stands doesn't support token-level streaming; you'll likely
  need either a new streaming-capable method alongside `answer()`, or to stream the
  underlying model call directly for one engine and run the existing guard/citation checks
  only once the full text is assembled, exactly as `chain.py` already does for its retry
  loop.
- A token budget can't be enforced by watching the model's own token count claims alone,
  since a local model doesn't always report accurate usage mid-stream; counting characters
  or re-tokenizing the streamed text as it arrives is more reliable than trusting a running
  total from the API.
- Guard and citation checks still need the complete answer, so a reasonable shape is: stream
  raw tokens to the client for perceived responsiveness, then run the same
  `citation_problems()`/`Guardrails.check_output()` checks every other engine runs once
  streaming finishes, and surface the verdict as a final message rather than skipping it for
  the sake of speed.
- Reuse `translate_errors()` (`llm.py`) around the streaming call the same way every engine
  already does, so a timeout or a connection failure turns into the same one-line error
  instead of a raw exception reaching an HTTP client.

## Eval command

There's no existing eval that scores a web endpoint. Measure success with a smoke test: hit
the endpoint, confirm tokens arrive incrementally rather than all at once, confirm the fully
assembled answer still passes the same citation and guardrail checks the CLI path enforces,
and confirm a request that would exceed the token budget is cut off with a clear response
instead of hanging or returning a truncated JSON body.

## Stretch goal

Add a second endpoint that kicks off `slop eval run` in the background and returns a job id
to poll, so the same service can drive both interactive answers and eval runs.
