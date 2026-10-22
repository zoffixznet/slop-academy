import json

import pytest

from conftest import FIXTURES
from slop_academy.config import Settings
from slop_academy.errors import VramBudgetExceeded
from slop_academy.vram import (
    MB,
    build_report,
    estimate_model,
    parse_num_ctx,
    preflight,
)

CHAT = "slop-qwen3-4b-instruct:latest"
EMBED = "slop-nomic-embed-text:latest"
SIZES = {CHAT: 2497293495, EMBED: 274302204}


def show(name):
    return json.loads((FIXTURES / "ollama" / f"show-{name.split(':')[0]}.json").read_text())


SHOWS = {CHAT: show(CHAT), EMBED: show(EMBED)}


def test_parse_num_ctx():
    assert parse_num_ctx("num_gpu 99\nnum_ctx                        8192") == 8192
    assert parse_num_ctx("temperature 0.7") is None


def test_chat_estimate_matches_kv_formula():
    est = estimate_model(CHAT, "chat", SHOWS[CHAT], SIZES[CHAT])
    # 2 (K,V) x 36 layers x 8 KV heads x 128 dims x 2 bytes x 8192 tokens
    assert est.num_ctx == 8192
    assert est.kv_mb == pytest.approx(2 * 36 * 8 * 128 * 2 * 8192 / MB)
    assert 3500 < est.estimate_mb < 4300  # measured: about 3.9 GB fully on the GPU
    half = estimate_model(CHAT, "chat", SHOWS[CHAT], SIZES[CHAT], num_ctx=4096)
    assert half.kv_mb == pytest.approx(est.kv_mb / 2)
    q8 = estimate_model(CHAT, "chat", SHOWS[CHAT], SIZES[CHAT], kv_bytes=1.0)
    assert q8.kv_mb == pytest.approx(est.kv_mb / 2)


def test_encoder_embedding_model_has_no_kv_cache():
    est = estimate_model(EMBED, "embedding", SHOWS[EMBED], SIZES[EMBED])
    assert est.kv_mb == 0 and est.estimate_mb < 500


def settings(**kw):
    return Settings(
        chat_model="ollama:slop-qwen3-4b-instruct", embed_model="slop-nomic-embed-text", **kw
    )


def test_report_within_budget_and_loaded():
    loaded = [{"name": CHAT, "size": 3_900 * MB, "size_vram": 3_900 * MB}]
    report = build_report(settings(vram_budget_mb=5000), SHOWS, SIZES, loaded)
    assert report.estimate_mb < 5000 and report.loaded_mb == pytest.approx(3900)
    assert report.problems() == []


def test_report_flags_over_budget_offload_and_missing():
    loaded = [
        {"name": CHAT, "size": 4_000 * MB, "size_vram": 3_000 * MB},
        {"name": "someone-else:7b", "size": 2_500 * MB, "size_vram": 2_500 * MB},
    ]
    report = build_report(settings(vram_budget_mb=4000), SHOWS, SIZES, loaded)
    problems = " | ".join(report.problems())
    assert "over the 4000 MB budget" in problems
    assert "partly offloaded" in problems
    assert report.other_loaded == [("someone-else:7b", 2500)]
    missing = build_report(settings(guard_classifier=True), SHOWS, SIZES, [])
    assert any("not found" in p for p in missing.problems())


def test_preflight_strict_refuses(monkeypatch):
    import slop_academy.vram as vram

    monkeypatch.setattr(vram, "collect", lambda s, client=None: build_report(s, SHOWS, SIZES, []))
    warnings = []
    preflight(settings(vram_budget_mb=1000), warn=warnings.append)
    assert warnings and "budget" in warnings[0]
    with pytest.raises(VramBudgetExceeded):
        preflight(settings(vram_budget_mb=1000, vram_strict=True))
    assert preflight(settings(vram_budget_mb=8000)).problems() == []


def test_num_ctx_override_applies_to_the_chat_model_only():
    judge = "slop-judge:latest"
    shows, sizes = {**SHOWS, judge: SHOWS[CHAT]}, {**SIZES, judge: SIZES[CHAT]}
    report = build_report(settings(num_ctx=4096, judge_model="ollama:slop-judge"), shows, sizes, [])
    ctx = {e.role: e.num_ctx for e in report.models}
    assert ctx["chat"] == 4096
    assert ctx["judge"] == 8192 and ctx["embedding"] != 4096  # their Modelfiles' values
