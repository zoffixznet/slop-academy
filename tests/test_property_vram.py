"""Property tests for the VRAM estimator: the KV-cache term follows its formula, grows with
context length and layer count (linearly), is zero for encoder-only models, and a report flags
exactly the plans that exceed the budget."""

from __future__ import annotations

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from slop_academy.config import Settings
from slop_academy.vram import (
    COMPUTE_OVERHEAD_MB,
    ENCODER_ARCHS,
    MB,
    build_report,
    estimate_model,
    parse_num_ctx,
)

SETTINGS = settings(
    max_examples=200, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture]
)


@st.composite
def decoder_shows(draw):
    """An /api/show payload for a decoder model with a plausible attention shape. Key and value
    lengths are sometimes left out, as older GGUF files do."""
    arch = draw(st.sampled_from(["llama", "qwen3", "gemma3", "phi3", "mistral"]))
    heads = draw(st.sampled_from([8, 16, 24, 32, 40, 64]))
    kv_heads = draw(st.sampled_from([h for h in (1, 2, 4, 8, heads) if heads % h == 0]))
    head_dim = draw(st.sampled_from([64, 80, 96, 128, 256]))
    info = {
        "general.architecture": arch,
        f"{arch}.block_count": draw(st.integers(1, 80)),
        f"{arch}.attention.head_count": heads,
        f"{arch}.attention.head_count_kv": kv_heads,
        f"{arch}.embedding_length": heads * head_dim,
    }
    if draw(st.booleans()):
        info[f"{arch}.attention.key_length"] = head_dim
        info[f"{arch}.attention.value_length"] = head_dim
    params = draw(st.one_of(st.none(), st.integers(256, 131072).map(lambda n: f"num_ctx {n}")))
    return {"model_info": info, "parameters": params}


contexts = st.integers(1, 131072)
file_sizes = st.integers(0, 20 * 1024 * MB)
kv_bytes = st.sampled_from([0.5, 1.0, 2.0])


def _field(show: dict, name: str) -> int:
    info = show["model_info"]
    return info[f"{info['general.architecture']}.{name}"]


@SETTINGS
@given(show=decoder_shows(), ctx=contexts, size=file_sizes, kvb=kv_bytes)
def test_estimate_follows_the_formula(show, ctx, size, kvb):
    est = estimate_model("m", "chat", show, size, num_ctx=ctx, kv_bytes=kvb)
    head_dim = _field(show, "embedding_length") // _field(show, "attention.head_count")
    kv = (
        2
        * _field(show, "block_count")
        * _field(show, "attention.head_count_kv")
        * head_dim
        * kvb
        * ctx
    )
    assert est.num_ctx == ctx
    assert abs(est.kv_mb - kv / MB) <= 1e-9 * max(1.0, kv / MB)
    assert est.weights_mb == size / MB
    assert est.overhead_mb == COMPUTE_OVERHEAD_MB
    assert est.estimate_mb == est.weights_mb + est.kv_mb + est.overhead_mb


@SETTINGS
@given(show=decoder_shows(), a=contexts, b=contexts)
def test_estimate_is_monotone_in_context_length(show, a, b):
    lo, hi = sorted((a, b))
    small = estimate_model("m", "chat", show, 0, num_ctx=lo)
    large = estimate_model("m", "chat", show, 0, num_ctx=hi)
    assert small.estimate_mb <= large.estimate_mb
    if lo < hi:
        assert small.kv_mb < large.kv_mb


@SETTINGS
@given(show=decoder_shows(), ctx=st.integers(1, 65536), factor=st.integers(2, 4))
def test_kv_cache_is_linear_in_context_length(show, ctx, factor):
    one = estimate_model("m", "chat", show, 0, num_ctx=ctx)
    many = estimate_model("m", "chat", show, 0, num_ctx=ctx * factor)
    assert abs(many.kv_mb - factor * one.kv_mb) <= 1e-9 * many.kv_mb


@SETTINGS
@given(show=decoder_shows(), ctx=contexts, extra=st.integers(1, 40))
def test_estimate_is_monotone_in_layers(show, ctx, extra):
    deeper = {"model_info": dict(show["model_info"]), "parameters": show["parameters"]}
    arch = show["model_info"]["general.architecture"]
    deeper["model_info"][f"{arch}.block_count"] += extra
    base = estimate_model("m", "chat", show, 0, num_ctx=ctx)
    more = estimate_model("m", "chat", deeper, 0, num_ctx=ctx)
    assert more.kv_mb > base.kv_mb
    per_layer = base.kv_mb / _field(show, "block_count")
    assert abs(more.kv_mb - base.kv_mb - extra * per_layer) <= 1e-6 * more.kv_mb


@SETTINGS
@given(show=decoder_shows(), ctx=contexts)
def test_quantised_kv_cache_scales_the_kv_term(show, ctx):
    f16 = estimate_model("m", "chat", show, 0, num_ctx=ctx, kv_bytes=2.0)
    q8 = estimate_model("m", "chat", show, 0, num_ctx=ctx, kv_bytes=1.0)
    q4 = estimate_model("m", "chat", show, 0, num_ctx=ctx, kv_bytes=0.5)
    assert abs(f16.kv_mb - 2 * q8.kv_mb) <= 1e-9 * f16.kv_mb
    assert abs(q8.kv_mb - 2 * q4.kv_mb) <= 1e-9 * f16.kv_mb


@SETTINGS
@given(show=decoder_shows(), arch=st.sampled_from(ENCODER_ARCHS), ctx=contexts, size=file_sizes)
def test_encoder_models_keep_no_kv_cache(show, arch, ctx, size):
    info = {
        k.replace(show["model_info"]["general.architecture"], arch, 1): v
        for k, v in show["model_info"].items()
        if k != "general.architecture"
    }
    encoder = {"model_info": {"general.architecture": arch, **info}}
    est = estimate_model("e", "embedding", encoder, size, num_ctx=ctx)
    assert est.kv_mb == 0
    assert est.estimate_mb == size / MB + est.overhead_mb


@SETTINGS
@given(show=decoder_shows())
def test_context_falls_back_to_the_model_parameters_then_2048(show):
    est = estimate_model("m", "chat", show, 0)
    assert est.num_ctx == (parse_num_ctx(show["parameters"]) or 2048)


@SETTINGS
@given(
    n=st.integers(1, 10**7),
    noise=st.lists(st.sampled_from(["num_gpu 99", "temperature 0.7", "stop <|im_end|>"])),
)
def test_parse_num_ctx_finds_the_line(n, noise):
    text = "\n".join([*noise, f"num_ctx                        {n}", *noise])
    assert parse_num_ctx(text) == n


@SETTINGS
@given(
    chat=decoder_shows(),
    chat_size=file_sizes,
    embed_size=st.integers(0, 2048 * MB),
    budget=st.integers(500, 24000),
    ctx=st.integers(512, 32768),
)
def test_report_flags_exactly_the_plans_over_budget(chat, chat_size, embed_size, budget, ctx):
    s = Settings(
        chat_model="ollama:chat-model",
        embed_model="embed-model",
        vram_budget_mb=budget,
        num_ctx=ctx,
    )
    embed = {"model_info": {"general.architecture": "nomic-bert"}}
    shows = {"chat-model:latest": chat, "embed-model:latest": embed}
    sizes = {"chat-model:latest": chat_size, "embed-model:latest": embed_size}
    report = build_report(s, shows, sizes, loaded=[])
    total = sum(m.estimate_mb for m in report.models)
    assert abs(report.estimate_mb - total) <= 1e-6
    over = any("over the" in p and "configured" in p for p in report.problems())
    assert over == (report.estimate_mb > budget)
    assert {m.role for m in report.models} == {"chat", "embedding"}
