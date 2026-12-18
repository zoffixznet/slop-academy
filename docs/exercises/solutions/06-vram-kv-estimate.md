# Solution 06: the KV-cache estimate counted K but not V

## Diagnosis path

1. **Find the part that scales.** The gap between estimate and loaded size grows with
   `num_ctx`. Weights are the model file and the compute overhead is a constant, so the error is
   in the KV-cache term.
2. **Compute it by hand.** The fixture `/api/show` payload
   (`tests/fixtures/ollama/show-slop-qwen3-4b-instruct.json`, the same fields `ollama show
   --verbose` prints) gives 36 layers (`block_count`), 8 KV heads (`attention.head_count_kv`)
   and 128 for both `attention.key_length` and `attention.value_length`. At f16 (2 bytes) and
   8192 tokens:

   2 (K and V) x 36 x 8 x 128 x 2 bytes x 8192 = 1,207,959,552 bytes = 1152 MiB

   `estimate_model()` returns 576 MiB: exactly half, at every context length.
3. **Read the formula.** In `src/slop_academy/vram.py`, `estimate_model()` computes
   `kv = layers * kv_heads * head_dim * kv_bytes * ctx`. The module docstring still documents
   the factor of 2 for K and V; the code lost it when `key_length` and `value_length` were
   folded into one `head_dim`.

## Root cause

A "simplification" merged two per-head sizes, the key length and the value length, into one
`head_dim` and used it once, so the KV cache was counted for keys only. Under-estimates are the
dangerous direction: the budget check passes, and the excess appears as partial offload to
system RAM, which Ollama does silently and which costs a large share of generation speed.

## Fix

Count both tensors, from their own lengths:

```python
k_len = field_("attention.key_length") or (embed // heads if heads else 0)
v_len = field_("attention.value_length") or k_len
kv = layers * kv_heads * (k_len + v_len) * kv_bytes * ctx
```

Keeping `k_len + v_len` rather than `2 * head_dim` also stays correct for architectures where
the value length differs from the key length.

## Why the suite caught it

`test_chat_estimate_matches_kv_formula` in `tests/test_vram.py` pins the estimate to the
formula written out in the test, with numbers from a real `/api/show` payload. A test that only
checked "the estimate grows with num_ctx" or "fits the budget" would have passed.

## Takeaways

- Check an estimator against the measured value it predicts. `./slop vram` puts the estimate and
  Ollama's loaded size side by side for this reason; a consistent ratio between them is a bug,
  not noise.
- Pin formulas with worked numbers, not only with monotonic properties.
