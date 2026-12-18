# Review 10: Give `slop explain` room for whole modules

Diff: `scripts/exercises/review/10-explain-wider-window.diff`
(`src/slop_academy/explain.py`, `tests/test_explain.py`).

## The pull request

> **Give `./slop explain` room for whole modules**
>
> `./slop explain src/slop_academy/screener/graph.py` shows the first few chunks and lists the
> rest as "not shown (too long to include)", and the explanation is about a third of the
> module. Same for any class over a couple of hundred lines. The 7,000-character budget was
> sized for the engines' 8K window, but explain is a different kind of call: one question,
> one answer, no conversation history.
>
> Explain now asks for a 16K window for its own call only (the engines keep 8K) and the
> excerpt budgets go up to match. A `SLOP_NUM_CTX` you set yourself still takes precedence.
>
> I also took the indirect-injection guard off the related excerpts. Everything explain shows
> comes from this repository, so there is nothing to protect against, and the guard was
> dropping real code: explaining `guardrails/checks.py` lost most of its neighbours because
> the patterns quote the attacks they detect.
>
> Tested with a fake model: the call gets the larger window, and a whole module fits.

## Check it out

```bash
git switch -c review-10
git apply --index scripts/exercises/review/10-explain-wider-window.diff
git commit -qm "Review 10"
uv run pytest -q tests/test_explain.py
```

The tests pass. Read the description, then the diff, then the code around it. The VRAM
budget section of the README and `docs/field-guide/vram-budget.md` are useful background.

## Reviewer worksheet

Do a first pass on your own and note what you find. Then, if you want them, the prompts below
point at places to look (not at answers; not every one of them leads to a problem).

<details><summary>Prompts</summary>

1. Where is the chat model's context length set, and what does the README say about passing a larger `num_ctx` per request? What happens on the server when a request asks for a different one?
2. Estimate the KV cache of the default chat model at 8K and at 16K with the formula in the VRAM field guide. Where does the difference go on a shared GPU?
3. Set `SLOP_NUM_CTX=4096` and read the code that picks the window. Does it do what the new comment says?
4. Which corpus sources can `./slop explain` read from (look at its options), and what does the `repo` source include besides Python files?
5. What does `check_context_injection` already skip so that documentation about attacks survives it?
6. What would a test of the guard's removal have had to set up?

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

The [solution note](solutions/10-explain-wider-window.md) lists the planted problems. Open it
after you have written your review.
