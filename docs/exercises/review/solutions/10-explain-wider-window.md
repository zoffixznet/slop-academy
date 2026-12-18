# Review 10 solution: Give `slop explain` room for whole modules

Diff: [`scripts/exercises/review/10-explain-wider-window.diff`](../../../../scripts/exercises/review/10-explain-wider-window.diff).
Line numbers are lines of that file ("diff line 52").

The complaint is real: explaining a large module shows a fraction of it. But the fix spends a
resource this project budgets on purpose, turns off a guard on input it does not control, and
documents a way to cap the window that the code does not offer.

## Planted problems

### 1. A per-request 16K context blows the VRAM budget and reloads the model

Kind: performance.

`explain` now builds its chat model with `num_ctx` set to at least 16,384 (diff lines 17 and
52-55). The chat model's context is pinned in its Modelfile (`PARAMETER num_ctx 8192` in
`ollama/slop-qwen3-4b-instruct.Modelfile`) precisely so the VRAM footprint is predictable, and
the README and `docs/field-guide/vram-budget.md` say in so many words that a per-request
`num_ctx` larger than the Modelfile's grows the KV cache past what was budgeted.

Two things happen on the server. The KV cache is allocated for the requested context when the
model loads, so the runner is reloaded with a cache twice the size: with the formula in the
VRAM field guide (2 x 36 layers x 8 KV heads x 128 head dim x 2 bytes, per token) that is about
1.1 GB more for the default 4B chat model. With the embedding model resident, that takes the
pair over the default 5 GB budget, on a GPU shared with other applications, and Ollama either
spills layers to the CPU (slow and CPU-heavy, the configuration the budget exists to avoid) or
fails to load. And because every other caller (the engines, the screener, the judge) asks for
the Modelfile's 8K, alternating `./slop explain` with anything else reloads the model each time
the window changes, which costs seconds per switch.

The test (diff lines 67-80) asserts the new window is requested, which is the problem stated
as a requirement. Nothing in the suite can see VRAM; `./slop vram` and the smoke suite's loaded
model check are the places this would show.

Fix: keep explain inside the configured window and spend it better: trim the target to the
part that matters (the symbol and its direct definitions), summarise the omitted parts by
signature, or explain a long module in sections. If a larger window is wanted, it belongs in a
separate derived tag with its own Modelfile and a VRAM estimate, chosen deliberately, not in a
per-request override.

### 2. Related excerpts no longer go through the indirect-injection guard

Kind: security.

The diff removes the `check_context` call on related excerpts (diff lines 31-44). The
reasoning ("everything here is this repository's own code") is wrong twice.

- `./slop explain` takes `--source`, and any source in the manifest can be explained, including
  the upstream documentation sources fetched from other projects' repositories. Related
  excerpts come from the index for that source, by search. That is the textbook path for
  indirect prompt injection: text the user did not write, retrieved and placed in front of the
  model.
- Even the `repo` source includes `docs/**/*.md`, and this repository's docs contain attack
  strings on purpose (the guardrail labs, the red-team material, these exercises). The guard
  was built for that: `check_context_injection` scans with `skip_code=True`, so fenced code,
  inline code and quoted spans are already exempt. The original comment (diff lines 38-39)
  said the target is never dropped and only related chunks are checked, which already
  protected the case the description complains about: the file being explained.

The removal also drops the `indirect_injection` verdict from the result, so `--json` output no
longer shows that the check ran.

If Python chunks of `checks.py` really were dropped as neighbours, the fix is narrow: skip the
scan for chunks from the same source that are Python code (the patterns live in string
literals), or extend `skip_code` to string literals in code chunks, with a test on that exact
chunk. Keep the guard for everything else.

### 3. The comment says `SLOP_NUM_CTX` still wins; `max()` means it only wins when larger

Kind: docs claim the code does not keep.

The new comment says "a num_ctx you set yourself (SLOP_NUM_CTX) still wins, so the window can
be capped" (diff lines 13-16), and the description repeats it. The code takes
`max(settings.num_ctx or 0, EXPLAIN_NUM_CTX)` (diff line 52): a user who sets `SLOP_NUM_CTX=4096`
because their GPU is smaller gets 16,384 anyway. The only setting that "wins" is one larger
than 16K, which is the one nobody on a budget would set. The test only checks the unset case.

Fix: if explain needs its own value, make it a setting with the documented precedence and
test both directions; better, see problem 1 and do not raise it at all.

## Fine as it is

- The new window applies to explain's call only; `model_copy` leaves the runtime's settings
  alone, and the test checks that.
- Raising `MAX_RELATED` and the character budgets is consistent with a larger window, if a
  larger window were the right call.

## A review comment that would do the job

> Requesting changes. (1) A per-request `num_ctx` of 16K doubles the chat model's KV cache
> (about 1.1 GB more for the default model), which takes it over the VRAM budget and makes
> Ollama reload the model whenever explain and anything else alternate; the README warns
> against exactly this. Please stay within the Modelfile's window and trim or section the
> target instead. (2) Please keep the indirect-injection guard on related excerpts: explain
> takes `--source`, so related text can come from upstream docs, and the repo docs contain
> attack strings on purpose. If a Python chunk of `checks.py` was dropped, exempt that case
> narrowly, with a test. (3) The comment says `SLOP_NUM_CTX` caps the window, but `max()` means
> it can only raise it.
