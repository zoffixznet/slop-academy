# Review 04: One-line errors for cloud provider failures

Diff: `scripts/exercises/review/04-provider-error-messages.diff` (`src/slop_academy/llm.py`,
`tests/test_resilience.py`).

## The pull request

> **One-line errors for cloud provider failures**
>
> Running the pydantic-ai engine on Gemini (lab 17) with a wrong key ends in a forty-line
> traceback from the provider SDK, and a free-tier quota error looks the same.
> `classify_error` only knew about Ollama.
>
> This reads the HTTP status that pydantic-ai, LiteLLM and the ollama client attach to their
> errors. 401 and 403 become a `ProviderUnavailable` naming the key variable for the configured
> provider. 429 is reported like a timeout, since from the user's side the model simply did not
> answer. A 404 is a model that is not available.
>
> Added a test for the authentication case with pydantic-ai's `ModelHTTPError`.

## Check it out

```bash
git switch -c review-04
git apply --index scripts/exercises/review/04-provider-error-messages.diff
git commit -qm "Review 04"
uv run pytest -q tests/test_resilience.py
```

The tests pass. Read the description, then the diff, then the code around it.

## Reviewer worksheet

Do a first pass on your own and note what you find. Then, if you want them, the prompts below
point at places to look (not at answers; not every one of them leads to a problem).

<details><summary>Prompts</summary>

1. Find every caller of `translate_errors`. What runs inside those blocks besides the chat model call?
2. Which other libraries in this project raise exceptions with a `status_code` attribute? What do their 401, 403 and 404 mean?
3. A user gets the new 429 message. What will they try first, and will it help?
4. Is there already code in the repository that maps provider errors for a different caller? Do the two agree?
5. Which of the three new branches has a test, and which existing mappings can now change without any test failing?

</details>

Your findings:

| # | File and line | Blocking, should-fix or nit | What goes wrong, and for whom | Suggested fix |
| --- | --- | --- | --- | --- |
| 1 | | | | |
| 2 | | | | |
| 3 | | | | |
| 4 | | | | |

Then the verdict (approve, or request changes) and the summary comment you would post on the
pull request, in a short paragraph the author can act on.

The [solution note](solutions/04-provider-error-messages.md) lists the planted problems. Open it
after you have written your review.