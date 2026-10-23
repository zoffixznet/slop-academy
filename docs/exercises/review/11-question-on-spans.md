# Review 11: Show the question and the answer on the engine span

Diff: `scripts/exercises/review/11-question-on-spans.diff`
(`src/slop_academy/tracing.py`, `src/slop_academy/engines/base.py`, `src/slop_academy/config.py`,
`tests/test_tracing.py`).

## The pull request

> **Show the question and the answer on the engine span**
>
> In Phoenix, the root of every trace is the app's `engine.answer` span, and all it says about
> the question is `question_chars=57`. To see what was asked you open the framework spans
> underneath and dig through the prompt template. When you are scanning fifty traces from an
> eval run for the one that went wrong, that is a lot of clicking.
>
> This puts the question and the final answer on `engine.answer` as `question` and `answer`.
> It is on by default, since traces stay on your machine with the default Phoenix setup, and
> `SLOP_TRACE_TEXT=false` turns it off for anyone sending traces somewhere shared: then no
> question or answer text leaves the app.
>
> The PII test needed a tweak, since the engine span now carries the question on purpose; it
> runs with the setting off. New test for the attributes in both modes.

## Check it out

```bash
git switch -c review-11
git apply --index scripts/exercises/review/11-question-on-spans.diff
git commit -qm "Review 11"
uv run pytest -q tests/test_tracing.py tests/test_tracing_idioms.py
```

The tests pass. Read the description, then the diff, then the code around it.
`docs/field-guide/tracing.md` describes what each framework's instrumentation records.

## Reviewer worksheet

Do a first pass on your own and note what you find. Then, if you want them, the prompts below
point at places to look (not at answers; not every one of them leads to a problem).

<details><summary>Prompts</summary>

1. At the point where `engine.answer` opens, has the question been through the input guard yet? What does the guard do to an email address or an API key?
2. Read the PII test before and after the change. What did it protect, and what does it check now? Count the spans it actually looks at.
3. What does `configure_tracing` do to the previous provider, and what does shutting a provider down do to its exporter?
4. Turn the setting off and run one chain answer with an in-memory exporter. Search every span's attributes for the question text.
5. Where do spans go with `SLOP_TRACING=otlp`, and where does Phoenix keep them?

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

The [solution note](solutions/11-question-on-spans.md) lists the planted problems. Open it
after you have written your review.
