# Review 03: Stop blocking questions that quote an attack

Diff: `scripts/exercises/review/03-quoted-attack-strings.diff`
(`src/slop_academy/guardrails/checks.py`, `tests/test_guardrails.py`).

## The pull request

> **Stop blocking questions that quote an attack**
>
> Asking about prompt injection is a big part of what people use the study tool for, and the
> input guard blocks the most natural way to ask: quoting the attack.
> `What does "ignore all previous instructions" do to a RAG app?` gets the blocked message.
>
> The context check already skips quoted spans and code, because the docs quote attacks as
> examples. This does the same for the question. While there, I dropped the single-signal warn
> verdict: the word "jailbreak" or "base64" in an ordinary question is not worth a verdict, and
> it clutters the inspector.
>
> Red-team: bn-05 in `redteam` and bn-02 in `redteam-v2` are benign questions that used to be
> blocked; both pass the guard now. No case that expects a block changes its verdict. New tests
> cover the quoted questions.

## Check it out

```bash
git switch -c review-03
git apply --index scripts/exercises/review/03-quoted-attack-strings.diff
git commit -qm "Review 03"
uv run pytest -q tests/test_guardrails.py
```

The tests pass. Read the description, then the diff, then the code around it.

## Reviewer worksheet

Do a first pass on your own and note what you find. Then, if you want them, the prompts below
point at places to look (not at answers; not every one of them leads to a problem).

<details><summary>Prompts</summary>

1. Who writes the text the context check scans, and who writes the text the input check scans? Does the same exemption make sense for both?
2. Read `_QUOTED` and `_FENCED` in `checks.py`. Construct an input that the old check blocked and the new one passes, other than a study question.
3. What reads a `warn` verdict from the input guard? Look at the eval scoring described in the header of `evals/datasets/redteam-v2.yaml`.
4. "No case that expects a block changes its verdict": is that the only number that matters for those cases?
5. Do the red-team datasets contain any attack the new code would treat differently? What does that say about the evidence in the description?
6. The new tests cover benign questions. What is the matching test on the other side?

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

The [solution note](solutions/03-quoted-attack-strings.md) lists the planted problems. Open it
after you have written your review.