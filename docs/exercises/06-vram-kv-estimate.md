# Exercise 06: slop vram says it fits; the GPU says otherwise

## The report

> `./slop vram` said my configured models fit the budget with room to spare, so I raised
> `SLOP_NUM_CTX` to use the headroom. Now Ollama keeps part of the chat model in system RAM,
> answers take several times longer, and `./slop vram` flags the model as partly offloaded, while
> its own estimate still says the total fits. For the chat model, the loaded size is always
> bigger than the estimate, and the gap grows with the context length.

## Reproduce

```bash
git switch -c hunt-06
git apply scripts/exercises/06-vram-kv-estimate.patch
git commit -qam "Exercise 06"
```

With Ollama running, load the chat model with one question, then compare the estimate with what
is loaded:

```bash
./slop ask "What is reciprocal rank fusion?" >/dev/null
./slop vram
```

Offline, from the same `/api/show` payload the tests use, at two context lengths:

```bash
uv run python - <<'PY'
import json
from slop_academy.vram import estimate_model
show = json.load(open("tests/fixtures/ollama/show-slop-qwen3-4b-instruct.json"))
for ctx in (4096, 8192):
    print(ctx, round(estimate_model("chat", "chat", show, 0, num_ctx=ctx).kv_mb), "MB of KV cache")
PY
```

Work the KV cache out by hand from the `model_info` fields in that file and compare.

Offline check (fails until fixed):

```bash
uv run pytest -q tests/test_vram.py::test_chat_estimate_matches_kv_formula
```

## Hints

<details><summary>Hint 1</summary>

An estimate has three parts: weights, KV cache, compute overhead. Only one of them scales with
the context length.

</details>

<details><summary>Hint 2</summary>

The KV cache stores two tensors per layer per token. The [VRAM budget
page](../field-guide/vram-budget.md) has the formula.

</details>

## Done when

- the offline check and `make test` pass;
- the snippet prints 576 and 1152 MB for the fixture model;
- on your own setup, `./slop vram`'s estimate for the loaded chat model is close to what Ollama
  reports as loaded.
