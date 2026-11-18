"""The engine registry: which engines exist, how a missing or broken engine module is
reported, and the wrapping every engine's `answer()` gets (tracing, the answer cache)."""

from __future__ import annotations

import sys

import pytest

from slop_academy.engines import base
from slop_academy.engines.base import (
    REGISTRY,
    Engine,
    available_engines,
    build_engine,
    engine_class,
)
from slop_academy.errors import ConfigError
from slop_academy.schemas import Answer, EngineResult, Usage


@pytest.fixture
def registry(monkeypatch):
    """A private copy of the registry the test can add entries to."""
    reg = dict(REGISTRY)
    monkeypatch.setattr(base, "REGISTRY", reg)
    return reg


def test_every_shipped_engine_is_available():
    assert available_engines() == list(REGISTRY)


def test_an_engine_whose_module_is_missing_is_left_out(registry):
    registry["ghost"] = "slop_academy.engines.ghost:GhostEngine"
    assert "ghost" not in available_engines()
    assert "chain" in available_engines()


def test_an_engine_in_a_missing_subpackage_is_left_out_not_a_crash(registry):
    registry["ghost"] = "slop_academy.engines.ghostpkg.engine:GhostEngine"
    assert "ghost" not in available_engines()


def test_an_unknown_engine_name_lists_the_choices():
    with pytest.raises(ConfigError, match="unknown engine 'nope'") as info:
        engine_class("nope")
    assert "chain" in str(info.value) and "lc-agent" in str(info.value)


@pytest.mark.parametrize(
    "target",
    ["slop_academy.engines.ghost:GhostEngine", "slop_academy.engines.ghostpkg.engine:GhostEngine"],
)
def test_a_registered_engine_without_a_module_is_not_implemented_yet(registry, target):
    registry["ghost"] = target
    with pytest.raises(ConfigError, match="engine 'ghost' is not implemented yet"):
        engine_class("ghost")


def test_a_missing_dependency_inside_an_engine_module_is_not_disguised(
    registry, tmp_path, monkeypatch
):
    # The module exists but imports something that is not installed: that is a broken
    # install, and saying "not implemented yet" would send the user the wrong way.
    (tmp_path / "broken_engine_mod.py").write_text("import not_installed_dep_xyz\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, "broken_engine_mod", raising=False)
    registry["broken"] = "broken_engine_mod:BrokenEngine"
    with pytest.raises(ModuleNotFoundError) as info:
        engine_class("broken")
    assert info.value.name == "not_installed_dep_xyz"


class EchoEngine(Engine):
    name = "echo"

    def __init__(self, rt, model=None):
        super().__init__(rt, model)
        self.calls = 0
        self.status = "answered"

    def answer(self, question: str) -> EngineResult:
        self.calls += 1
        answer = Answer(answer=f"echo: {question}", citations=[], refused=False)
        return EngineResult(
            engine=self.name,
            question=question,
            status=self.status,
            answer=answer if self.status == "answered" else None,
            error="it broke" if self.status == "error" else None,
            usage=Usage(llm_calls=1, latency_s=0.5),
            trace=["generate"],
        )


def test_build_engine_builds_the_registered_class_with_the_given_model(runtime):
    from fakes import FakeStructuredChat

    built = build_engine("chain", runtime, model=FakeStructuredChat(responses=[]))
    assert type(built) is engine_class("chain")
    assert built.rt is runtime and built.settings is runtime.settings


def test_the_default_stream_yields_only_the_final_result(runtime):
    events = list(EchoEngine(runtime).stream("q?"))
    assert [e for e, _ in events] == ["result"]
    assert events[0][1].answer.answer == "echo: q?"


def test_the_answered_by_model_defaults_to_the_settings_chat_model(runtime):
    result = EchoEngine(runtime).answer("q?")
    assert result.model == runtime.settings.chat_model
    assert result.trace_id is None  # tracing is off


class DictCache:
    def __init__(self):
        self.stored: dict[tuple[str, str], EngineResult] = {}
        self.lookups: list[tuple[str, str]] = []

    def lookup(self, engine, question):
        self.lookups.append((engine, question))
        return self.stored.get((engine, question.lower()))

    def store(self, engine, question, result):
        self.stored[(engine, question.lower())] = result


def test_a_cache_hit_is_a_fresh_copy_with_its_own_usage(runtime, monkeypatch):
    cache = DictCache()
    monkeypatch.setattr(runtime, "answer_cache", cache, raising=False)
    engine = EchoEngine(runtime)
    first = engine.answer("What is RAG?")
    assert engine.calls == 1 and not first.cache_hit
    hit = engine.answer("WHAT IS RAG?")
    assert engine.calls == 1, "a hit must not run the engine"
    assert hit.cache_hit and hit.question == "WHAT IS RAG?"
    assert hit.usage.llm_calls == 0 and hit.trace[0] == "cache_hit"
    # The stored result is not changed by the hit, and the hit is not the stored object.
    assert not first.cache_hit and first.question == "What is RAG?"
    hit.answer.answer = "edited"
    assert first.answer.answer == "echo: What is RAG?"


def test_an_error_result_marks_the_engine_span_failed(runtime):
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
    from opentelemetry.trace import StatusCode

    from slop_academy import tracing
    from slop_academy.config import Settings

    exporter = InMemorySpanExporter()
    tracing.configure_tracing(Settings(), exporter=exporter)
    try:
        engine = EchoEngine(runtime)
        engine.status = "error"
        result = engine.answer("q?")
        ok = EchoEngine(runtime).answer("fine?")
    finally:
        tracing.shutdown_tracing()
    spans = [s for s in exporter.get_finished_spans() if s.name == "engine.answer"]
    assert spans[0].status.status_code == StatusCode.ERROR
    assert spans[0].status.description == "it broke"
    assert spans[1].status.status_code != StatusCode.ERROR
    assert spans[0].attributes["status"] == "error" and spans[0].attributes["engine"] == "echo"
    assert result.trace_id == format(spans[0].context.trace_id, "032x")
    assert ok.trace_id == format(spans[1].context.trace_id, "032x")


def test_the_engine_span_records_the_error_redacted(runtime, monkeypatch):
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    from slop_academy import tracing
    from slop_academy.config import Settings

    class MailingEngine(EchoEngine):
        def answer(self, question: str) -> EngineResult:
            return EngineResult(
                engine=self.name,
                question=question,
                status="error",
                error="could not send to jane.doe@example.com",
            )

    recorded: list[str | None] = []
    set_error = tracing.set_error

    def record(s, description):
        recorded.append(description)
        set_error(s, description)

    monkeypatch.setattr(tracing, "set_error", record)
    exporter = InMemorySpanExporter()
    tracing.configure_tracing(Settings(), exporter=exporter)
    try:
        result = MailingEngine(runtime).answer("q?")
    finally:
        tracing.shutdown_tracing()
    assert recorded == ["could not send to [EMAIL]"]
    (got,) = [s for s in exporter.get_finished_spans() if s.name == "engine.answer"]
    assert got.status.description == "could not send to [EMAIL]"
    assert result.error == "could not send to jane.doe@example.com"  # the result is the engine's
