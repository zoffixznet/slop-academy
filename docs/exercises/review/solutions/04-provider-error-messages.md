# Review 04 solution: One-line errors for cloud provider failures

Diff: [`scripts/exercises/review/04-provider-error-messages.diff`](../../../../scripts/exercises/review/04-provider-error-messages.diff).
Line numbers are lines of that file ("diff line 28").

Clear errors for cloud providers are worth having. The trouble is that the new branches match on
signals that do not identify the failing service or the failure, so existing errors get the wrong
message.

## Planted problems

### 1. A rate limit is reported as a timeout

Kind: wrong error mapping.

A 429 or any message containing "rate limit" now becomes `LLMTimeout` (diff lines 18-26), shown
as "the model did not answer within 120s". The provider did answer, immediately, with "slow
down". The user's obvious next step is to raise `SLOP_LLM_TIMEOUT_S`, which cannot help; what
helps is waiting, sending fewer requests, or using another model or key. The repository already
maps the same condition correctly for the judge: `judge_error` in `src/slop_academy/evals/judge.py`
says "rate limited or out of quota (429)" with a hint. After this PR the same quota error reads
differently depending on whether the judge or the engine hit it.

Fix: a distinct error (a `ProviderUnavailable`, or a new subclass) with its own message and hint,
consistent with `judge_error`.

### 2. Any 404, 401 or 403 inside an engine run is blamed on the model or its key

Kind: wrong error mapping.

The model-not-found branch dropped its `"model" in msg` qualifier and gained `status == 404`
(diff line 28), and the new auth branch fires on any `status in (401, 403)` (diff lines 11-17).
`translate_errors` does not wrap only the model call: every engine wraps its whole run, retrieval
included (`ChainEngine.answer` in `src/slop_academy/engines/chain.py` retrieves inside the block,
and so do the others). And the status is read from any exception with a `status_code` attribute,
which Qdrant's `UnexpectedResponse` has too. So:

- a Qdrant server whose collection is missing (a rebuild in progress with `SLOP_QDRANT_URL` set)
  answers 404, and the user is told `model 'slop-qwen3-4b-instruct' is not available in Ollama
  (run make models)`;
- embedded Qdrant raises `ValueError("Collection docs not found")`, same message;
- a Qdrant server with a wrong `SLOP_QDRANT_API_KEY` answers 401 or 403, and the user is told
  `ollama rejected the request: check the provider's API key`.

In the web app the hint becomes the suggested fix command (`fix_command` in
`src/slop_academy/web/jobs.py`), so the wrong advice gets a button. A 404 from a cloud provider
for a misspelled model name is also reported as "not available in Ollama, run make models".

Fix: classify by exception type from the provider SDKs (`pydantic_ai.exceptions.ModelHTTPError`,
LiteLLM's exception classes, `ollama.ResponseError`) rather than by the presence of
`status_code`, keep the "model" qualifier on the text match, and word the message for the
configured provider.

### 3. The branches that change existing behaviour have no tests

Kind: missing test.

The only new test covers authentication (diff lines 48-57). The 429 branch and the widened 404
branch, the two that change what existing errors turn into, have none, and nothing checks that an
error from another service passes through untouched. Ask for: a 429 that does not become
`LLMTimeout`, a Qdrant `UnexpectedResponse` with 404 and with 403 that do not become model or key
errors, and `ValueError("Collection docs not found")` that does not become `ModelNotPulled`.

## A review comment that would do the job

> Requesting changes. A 429 is not a timeout: the message tells people to raise
> `SLOP_LLM_TIMEOUT_S`, which won't help, and `judge_error` already reports the same condition as
> a rate limit. The status-code checks also catch errors that are not from the model:
> `translate_errors` wraps retrieval, and Qdrant's `UnexpectedResponse` has a `status_code`, so a
> missing collection now says "run make models" and a bad Qdrant key says the provider rejected
> the API key (the plain `"not found"` match does the same for embedded Qdrant). Please match the
> provider SDKs' exception types, keep the "model" qualifier, give rate limits their own message,
> and add tests for 429 and for Qdrant 404/403 passing through.
