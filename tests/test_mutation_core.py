"""Exact-behaviour tests for the chunkers and the VRAM estimator, written against the mutants
`make mutate` found alive: window and size boundaries, line ranges, missing model metadata,
and the request shape of the VRAM collector."""

from __future__ import annotations

import ast
import json
from types import SimpleNamespace

import pytest

from conftest import FIXTURES
from slop_academy.config import Settings
from slop_academy.corpus.chunk import (
    MIN_CHUNK_CHARS,
    _line_windows,
    _segments,
    chunk_document,
    chunk_markdown,
    chunk_python,
    chunk_text,
)
from slop_academy.corpus.load import Document
from slop_academy.errors import VramBudgetExceeded
from slop_academy.vram import (
    MB,
    ModelEstimate,
    VramReport,
    build_report,
    collect,
    configured_models,
    estimate_model,
    preflight,
)


def doc(path: str, text: str, url: str | None = None) -> Document:
    return Document(source="s", path=path, title="T", url=url, text=text)


# --- line windows ----------------------------------------------------------------------------


def test_line_windows_fill_up_to_exactly_the_chunk_size():
    # Each line costs its length plus one newline: 5 + 5 == 10.
    assert list(_line_windows(["aaaa", "bbbb"], 1, 10)) == [(1, 2, "aaaa\nbbbb")]
    assert list(_line_windows(["aaaa", "bbbb", "c"], 1, 10)) == [(1, 2, "aaaa\nbbbb"), (3, 3, "c")]


def test_line_windows_only_cut_at_a_blank_line_when_more_follows():
    assert list(_line_windows(["a", "", "b"], 1, 100)) == [(1, 3, "a\n\nb")]
    assert list(_line_windows(["a", "", "b", "cccccc"], 5, 8)) == [
        (5, 6, "a"),
        (7, 7, "b"),
        (8, 8, "cccccc"),
    ]


def test_line_windows_do_not_cut_at_a_blank_first_line():
    assert list(_line_windows(["", "aa", "bb", "cc"], 1, 7)) == [(1, 3, "aa\nbb"), (4, 4, "cc")]


def test_line_windows_strip_only_newlines():
    assert list(_line_windows(["X", "aX"], 1, 100)) == [(1, 2, "X\naX")]


# --- python segments ----------------------------------------------------------------------------


def test_segments_cover_every_line_once():
    source = "import os\n\ndef f():\n    pass\nx = 1\n"
    body = ast.parse(source).body
    assert list(_segments(body, 1, 5)) == [("module", 1, 2), ("f", 3, 4), ("module", 5, 5)]
    starts_with_def = ast.parse("def f():\n    pass\nx = 1\n").body
    assert list(_segments(starts_with_def, 1, 3)) == [("f", 1, 2), ("module", 3, 3)]


def test_segments_name_loose_class_lines_after_the_class():
    cls = ast.parse("class BoxX:\n    a = 1\n\n    def m(self):\n        pass\n").body[0]
    assert list(_segments(cls.body, 1, 5, prefix="BoxX.")) == [("BoxX", 1, 3), ("BoxX.m", 4, 5)]


def test_chunk_python_keeps_a_trailing_x_and_the_url():
    body = "def f():\n    value = 'a docstring-ish line long enough to be kept as a chunk'\n    return X\n"
    [c] = chunk_python(doc("m.py", body, url="https://example.com/m.py"), 1200)
    assert c.text.endswith("return X") and c.url == "https://example.com/m.py"
    assert (c.heading, c.line_start, c.line_end) == ("f", 1, 3)


def test_chunk_python_size_boundaries():
    method = "    def m(self):\n        return 'some text to make the method long enough'\n"
    cls = "class C:\n" + method + method.replace("m(", "n(")
    size = len(cls.strip("\n"))
    whole = chunk_python(doc("c.py", cls), size)
    assert [c.heading for c in whole] == ["C"]
    assert [c.heading for c in chunk_python(doc("c.py", cls), size - 1)] == ["C.m", "C.n"]

    fn = "def f():\n" + "    x = 'abcdefghijklmnopqrstuvwxyz0123456789'\n" * 6
    length = len(fn.strip("\n"))
    assert length % 2 == 0
    one = chunk_python(doc("f.py", fn), length // 2)
    assert len(one) == 1 and one[0].text == fn.strip("\n")
    assert len(chunk_python(doc("f.py", fn), length // 2 - 1)) > 1


def test_chunk_python_keeps_a_window_of_exactly_the_minimum_size():
    line = '    s = "' + "a" * 54 + '"'
    assert len(line.strip()) == MIN_CHUNK_CHARS
    fn = "def f():\n" + "\n".join([line] * 3) + "\n"
    pieces = chunk_python(doc("f.py", fn), len(line) + 1)
    assert [(c.line_start, c.line_end) for c in pieces] == [(2, 2), (3, 3), (4, 4)]


def test_chunk_text_and_markdown_keep_exactly_min_chunk_chars():
    exact = "y" * MIN_CHUNK_CHARS
    assert [c.text for c in chunk_text(doc("f.txt", exact), 1200)] == [exact]
    assert [c.text for c in chunk_markdown(doc("f.md", "# H\n\n" + exact), 1200, 0)] == [exact]
    assert chunk_text(doc("f.txt", exact[:-1]), 1200) == []


def test_chunk_document_default_size_is_1200():
    lines = ["z" * 99] * 11 + ["w" * 100]  # 11 x 100 + 101 = 1201 characters with newlines
    chunks = chunk_document(doc("notes.txt", "\n".join(lines)))
    assert [(c.line_start, c.line_end) for c in chunks] == [(1, 11), (12, 12)]


# --- VRAM estimator --------------------------------------------------------------------------------


def show(arch: str = "llama", **fields) -> dict:
    info = {"general.architecture": arch}
    info.update({f"{arch}.{k.replace('__', '.')}": v for k, v in fields.items()})
    return {"model_info": info}


def kv(estimate: ModelEstimate) -> float:
    return estimate.kv_mb * MB / (2.0 * estimate.num_ctx)  # per token, f16


def test_estimate_model_defaults_for_missing_metadata():
    no_layers = estimate_model("m", "chat", show(embedding_length=64), 0, num_ctx=10)
    assert no_layers.kv_mb == 0
    kv_heads_only = show(block_count=2, embedding_length=64, attention__head_count_kv=1)
    # one head by default, so the key length is the whole embedding
    assert kv(estimate_model("m", "chat", kv_heads_only, 0, num_ctx=1)) == 2 * 1 * (64 + 64)
    no_embed = show(block_count=2, attention__head_count=1)
    assert estimate_model("m", "chat", no_embed, 0, num_ctx=1).kv_mb == 0
    odd = show(block_count=1, embedding_length=65, attention__head_count=2)
    assert kv(estimate_model("m", "chat", odd, 0, num_ctx=1)) == 1 * 2 * (32 + 32)
    split = show(
        block_count=1, attention__head_count=1, attention__key_length=8, attention__value_length=2
    )
    assert kv(estimate_model("m", "chat", split, 0, num_ctx=1)) == 1 * 1 * (8 + 2)


def test_encoder_overhead_is_fixed():
    est = estimate_model("e", "embedding", show("bert", block_count=12), 100 * MB)
    assert (est.weights_mb, est.kv_mb, est.overhead_mb) == (100, 0, 50)


def settings(**kw) -> Settings:
    return Settings(
        chat_model="ollama:slop-qwen3-4b-instruct", embed_model="slop-nomic-embed-text", **kw
    )


CHAT = "slop-qwen3-4b-instruct:latest"
EMBED = "slop-nomic-embed-text:latest"
GUARD = "slop-llama-guard3:latest"


def fixture_show(name: str) -> dict:
    return json.loads((FIXTURES / "ollama" / f"show-{name.split(':')[0]}.json").read_text())


SHOWS = {CHAT: fixture_show(CHAT), EMBED: fixture_show(EMBED)}
SIZES = {CHAT: 2_000 * MB, EMBED: 300 * MB}


def test_configured_models_roles():
    roles = dict((role, tag) for tag, role in configured_models(settings(guard_classifier=True)))
    assert set(roles) == {"embedding", "chat", "guard"}


def test_report_problems_are_strictly_over_budget():
    est = ModelEstimate("m", "chat", 1000, 0, 0, 0, loaded_mb=1000, loaded_total_mb=1000)
    assert VramReport(1000, [est]).problems() == []
    assert len(VramReport(999, [est]).problems()) == 2


def test_build_report_missing_model_does_not_stop_the_rest():
    report = build_report(settings(), {CHAT: SHOWS[CHAT]}, {CHAT: SIZES[CHAT]}, [])
    embed, chat = report.models
    assert (embed.tag, embed.role, embed.error) == (
        "slop-nomic-embed-text",
        "embedding",
        "not found in Ollama",
    )
    assert (embed.weights_mb, embed.kv_mb, embed.overhead_mb, embed.num_ctx) == (0, 0, 0, 0)
    assert chat.error is None and chat.weights_mb == 2000
    assert chat.kv_mb == estimate_model(CHAT, "chat", SHOWS[CHAT], SIZES[CHAT], 8192, 2.0).kv_mb


def test_build_report_reads_loaded_models_by_name_or_model_key():
    loaded = [
        {"model": CHAT, "size": 10 * MB},
        {"model": "other:7b", "size": 5 * MB},
        {"name": EMBED, "size_vram": 4 * MB},
    ]
    report = build_report(settings(), SHOWS, SIZES, loaded)
    by_role = {m.role: m for m in report.models}
    assert (by_role["chat"].loaded_mb, by_role["chat"].loaded_total_mb) == (0, 10)
    assert (by_role["embedding"].loaded_mb, by_role["embedding"].loaded_total_mb) == (4, 0)
    assert report.other_loaded == [("other:7b", 0)]


class FakeClient:
    def __init__(self) -> None:
        self.calls: list[tuple] = []

    def _request(self, method, path, json=None, timeout=None):
        self.calls.append((method, path, json, timeout))
        if path == "/api/tags":
            body = {"models": [{"name": CHAT, "size": 2 * MB}, {"name": "slop-nomic-embed-text"}]}
            return SimpleNamespace(status_code=200, json=lambda: body)
        if json["model"] == "slop-nomic-embed-text":
            return SimpleNamespace(status_code=404, json=dict)
        return SimpleNamespace(status_code=200, json=lambda: SHOWS[CHAT])

    def loaded(self):
        return []


def test_collect_request_shape():
    client = FakeClient()
    report = collect(settings(), client)
    assert client.calls == [
        ("GET", "/api/tags", None, 10.0),
        ("POST", "/api/show", {"model": "slop-nomic-embed-text"}, 10.0),
        ("POST", "/api/show", {"model": "slop-qwen3-4b-instruct"}, 10.0),
    ]
    embed, chat = report.models
    assert embed.error == "not found in Ollama"
    assert chat.weights_mb == 2


def test_collect_without_a_models_key(monkeypatch):
    client = FakeClient()
    client._request = lambda *a, **k: SimpleNamespace(status_code=500, json=dict)
    assert all(m.error for m in collect(settings(), client).models)


def test_preflight_runs_for_a_cloud_chat_model_with_a_local_embedder(monkeypatch):
    import slop_academy.vram as vram

    monkeypatch.setattr(vram, "collect", lambda s, client=None: VramReport(100, []))
    assert preflight(Settings(chat_model="openai:gpt-4o-mini")) is not None
    assert preflight(Settings(chat_model="openai:gpt-4o-mini", embed_model="")) is None


def test_preflight_at_exactly_the_budget_and_the_strict_error(monkeypatch):
    import slop_academy.vram as vram

    est = ModelEstimate("m", "chat", 1000, 0, 0, 0)
    monkeypatch.setattr(vram, "collect", lambda s, client=None: VramReport(s.vram_budget_mb, [est]))
    warnings: list[str] = []
    preflight(settings(vram_budget_mb=1000), warn=warnings.append)
    assert warnings == []
    with pytest.raises(VramBudgetExceeded) as err:
        preflight(settings(vram_budget_mb=999, vram_strict=True))
    assert err.value.message == (
        "the configured models need about 1000 MB of VRAM, over the 999 MB budget (see `./slop vram`)"
    )
    assert err.value.hint == "pick smaller models or a smaller num_ctx"


def test_build_report_tolerates_a_loaded_entry_without_a_name():
    report = build_report(settings(), SHOWS, SIZES, [{"size": 3 * MB}])
    assert [m.loaded_total_mb for m in report.models] == [None, None]
    assert len(report.other_loaded) == 1


def test_collect_talks_to_the_configured_server(monkeypatch):
    import slop_academy.vram as vram

    made: list[str] = []

    class Client(FakeClient):
        def __init__(self, base_url):
            super().__init__()
            made.append(base_url)

    monkeypatch.setattr(vram, "OllamaClient", Client)
    collect(settings(ollama_base_url="http://ollama.example:11434"))
    assert made == ["http://ollama.example:11434"]


def test_collect_counts_a_model_without_a_size_as_zero_weights():
    client = FakeClient()
    body = {"models": [{"name": CHAT}]}
    original = client._request

    def request(method, path, json=None, timeout=None):
        if path == "/api/tags":
            return SimpleNamespace(status_code=200, json=lambda: body)
        return original(method, path, json, timeout)

    client._request = request
    chat = next(m for m in collect(settings(), client).models if m.role == "chat")
    assert chat.weights_mb == 0


def test_preflight_logs_its_numbers(monkeypatch, caplog):
    import logging

    import slop_academy.vram as vram

    est = ModelEstimate("m", "chat", 1500.4, 0, 0, 0)
    report = VramReport(1000, [est])
    monkeypatch.setattr(vram, "collect", lambda s, client=None: report)
    with caplog.at_level(logging.INFO, logger="slop"):
        preflight(settings(vram_budget_mb=1000))
    (rec,) = [r.slop for r in caplog.records if getattr(r, "slop", {}).get("event")]
    assert rec == {
        "event": "vram.preflight",
        "estimate_mb": round(report.estimate_mb),
        "loaded_mb": round(report.loaded_mb),
        "budget_mb": 1000,
        "over": True,
    }


def test_preflight_runs_for_a_local_chat_model_without_an_embedder(monkeypatch):
    import slop_academy.vram as vram

    monkeypatch.setattr(vram, "collect", lambda s, client=None: VramReport(100, []))
    assert preflight(settings().model_copy(update={"embed_model": ""})) is not None


def test_chunk_python_keeps_a_definition_of_exactly_the_minimum_size():
    fn = "def f():\n    return '" + "a" * (MIN_CHUNK_CHARS - 22) + "'\n"
    assert len(fn.strip()) == MIN_CHUNK_CHARS
    assert [c.heading for c in chunk_python(doc("f.py", fn), 1200)] == ["f"]
    assert chunk_python(doc("f.py", fn.replace("aa'", "a'")), 1200) == []
