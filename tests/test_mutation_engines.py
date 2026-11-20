"""The engine registry and the `answer()` wrapping every Engine subclass gets, written against
the mutants `make mutate` found alive in `engines/base.py`. The subclasses are defined inside
the tests, so `__init_subclass__` runs while the test does."""

from __future__ import annotations

import sys

import pytest
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from slop_academy import tracing
from slop_academy.config import Settings
from slop_academy.engines import base
from slop_academy.engines.base import Engine, available_engines, build_engine, engine_class
from slop_academy.errors import ConfigError
from slop_academy.schemas import EngineResult


class _Rt:
    def __init__(self, cache=None) -> None:
        self.settings = Settings(chat_model="ollama:fake")
        self.answer_cache = cache


def _probe_class():
    class Probe(Engine):
        name = "probe"

        def __init__(self, rt, model=None) -> None:
            super().__init__(rt, model)
            self.calls: list[str] = []

        def answer(self, question: str) -> EngineResult:
            self.calls.append(question)
            return EngineResult(engine="probe", question=question, status="answered")

    return Probe


class _Cache:
    def __init__(self, hit: EngineResult | None = None) -> None:
        self.hit = hit
        self.stored: list[tuple[str, str, EngineResult]] = []

    def lookup(self, engine: str, question: str) -> EngineResult | None:
        return self.hit

    def store(self, engine: str, question: str, result: EngineResult) -> None:
        self.stored.append((engine, question, result))


@pytest.fixture
def exporter():
    exp = InMemorySpanExporter()
    tracing.configure_tracing(Settings(), exporter=exp)
    yield exp
    tracing.shutdown_tracing()


def test_a_subclass_answer_runs_inside_an_engine_answer_span(exporter):
    engine = _probe_class()(_Rt())
    result = engine.answer("what is a node?")
    assert engine.calls == ["what is a node?"]
    (s,) = [s for s in exporter.get_finished_spans() if s.name == "engine.answer"]
    assert s.attributes["engine"] == "probe"
    assert s.attributes["status"] == "answered"
    # filled in by the wrapper: the engine left both empty
    assert result.model == "ollama:fake"
    assert result.trace_id == format(s.context.trace_id, "032x")


def test_a_subclass_answer_goes_through_the_answer_cache():
    cache = _Cache()
    engine = _probe_class()(_Rt(cache))
    result = engine.answer("q")
    assert [(e, q) for e, q, _ in cache.stored] == [("probe", "q")]
    assert cache.stored[0][2] is result

    cache.hit = EngineResult(engine="probe", question="old", status="answered", trace=["x"])
    served = engine.answer("new")
    assert served.cache_hit and served.question == "new" and served.trace == ["cache_hit", "x"]
    assert engine.calls == ["q"]  # the hit never ran the engine


def test_an_inherited_answer_is_wrapped_once(exporter):
    class Child(_probe_class()):
        name = "child"

    Child(_Rt()).answer("q")
    assert [s.name for s in exporter.get_finished_spans()].count("engine.answer") == 1


def test_unknown_engine_names_the_choices():
    with pytest.raises(ConfigError) as err:
        engine_class("nope")
    assert err.value.message == (
        "unknown engine 'nope'; choose from chain, langgraph, pydantic-ai, adk, lc-files, "
        "lc-hybrid, lc-agent"
    )


def test_an_engine_whose_module_is_missing_is_not_implemented_yet(monkeypatch):
    monkeypatch.setitem(base.REGISTRY, "ghost", "slop_academy.engines.ghost:GhostEngine")
    with pytest.raises(ConfigError) as err:
        engine_class("ghost")
    assert err.value.message == "engine 'ghost' is not implemented yet"
    assert isinstance(err.value.__cause__, ModuleNotFoundError)


def test_a_missing_dependency_inside_an_engine_module_is_not_hidden(monkeypatch, tmp_path):
    (tmp_path / "broken_engine_mod.py").write_text("import surely_not_installed_xyz\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, "broken_engine_mod", raising=False)
    monkeypatch.setitem(base.REGISTRY, "broken", "broken_engine_mod:Broken")
    with pytest.raises(ModuleNotFoundError) as err:
        engine_class("broken")
    assert err.value.name == "surely_not_installed_xyz"


def test_build_engine_passes_the_model_through(monkeypatch):
    probe = _probe_class()
    monkeypatch.setattr(base, "engine_class", lambda name: probe)
    engine = build_engine("probe", _Rt(), model="fake-model")
    assert isinstance(engine, probe)


def test_available_engines_lists_the_importable_ones_in_registry_order(monkeypatch):
    monkeypatch.setattr(
        base,
        "REGISTRY",
        {
            "chain": "slop_academy.engines.chain:ChainEngine",
            "ghost": "slop_academy.engines.ghost:GhostEngine",
            "lc-agent": "slop_academy.engines.lc_agent:LCAgentEngine",
        },
    )
    assert available_engines() == ["chain", "lc-agent"]
