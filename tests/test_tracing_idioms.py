"""How the app drives the OpenTelemetry SDK: provider lifecycle, resource, span kinds, status
and attribute values the SDK would otherwise drop."""

from __future__ import annotations

import pytest
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode

from fakes import FakeStructuredChat, ai
from slop_academy import tracing
from slop_academy.config import Settings
from slop_academy.engines.base import build_engine
from test_tracing import Q, fake_for, span


@pytest.fixture
def exporter():
    exp = InMemorySpanExporter()
    tracing.configure_tracing(Settings(trace_project="idioms"), exporter=exp)
    yield exp
    tracing.shutdown_tracing()


def test_the_provider_is_shut_down_by_the_app_not_by_the_sdk_atexit_hook(exporter):
    # Reconfiguring must not leave the replaced provider registered for a second shutdown.
    first = tracing._provider
    assert first._atexit_handler is None
    tracing.configure_tracing(Settings(), exporter=InMemorySpanExporter())
    assert tracing._provider is not first and tracing._provider._atexit_handler is None


def test_resource_names_the_service_and_the_phoenix_project(exporter):
    with tracing.span("x"):
        pass
    attrs = span(exporter, "x").resource.attributes
    assert attrs["service.name"] == "slop-academy"
    assert attrs["openinference.project.name"] == "idioms"


def test_app_spans_carry_an_openinference_span_kind(runtime, exporter):
    fake = fake_for("chain", runtime)
    exporter.clear()
    build_engine("chain", runtime, model=fake).answer(Q)
    kind = "openinference.span.kind"
    assert span(exporter, "engine.answer").attributes[kind] == "CHAIN"
    assert span(exporter, "retrieval").attributes[kind] == "RETRIEVER"
    for name in ("guard.input", "guard.context", "guard.output"):
        assert span(exporter, name).attributes[kind] == "GUARDRAIL", name


def test_list_attributes_reach_the_exporter_even_when_their_items_mix_types(exporter):
    with tracing.span("lists", same=["a", "b"], numbers=(1, 2), mixed=[1, "a"]) as s:
        tracing.set_attributes(s, flags=[True, 1], empty=[], other=object.__name__)
    attrs = span(exporter, "lists").attributes
    assert list(attrs["same"]) == ["a", "b"] and list(attrs["numbers"]) == [1, 2]
    # The SDK refuses a list whose items differ in type, bool and int included.
    assert list(attrs["mixed"]) == ["1", "a"]
    assert list(attrs["flags"]) == ["True", "1"]
    assert list(attrs["empty"]) == [] and attrs["other"] == "object"


def test_an_exception_leaving_a_span_is_recorded_and_marks_it_failed(exporter):
    with pytest.raises(RuntimeError), tracing.span("boom"):
        raise RuntimeError("model went away")
    s = span(exporter, "boom")
    assert s.status.status_code == StatusCode.ERROR
    assert [e.name for e in s.events] == ["exception"]
    assert s.events[0].attributes["exception.message"] == "model went away"


def test_a_failed_engine_run_is_an_error_span(runtime, exporter):
    model = FakeStructuredChat(responses=[ai("{"), ai("nope"), ai("[]")])
    result = build_engine("chain", runtime, model=model).answer(Q)
    assert result.status == "error"
    run = span(exporter, "engine.answer")
    assert run.status.status_code == StatusCode.ERROR
    assert run.status.description == result.error
    # Runs that end in an answer, a refusal or a block are not errors.
    exporter.clear()
    build_engine("chain", runtime, model=fake_for("chain", runtime)).answer(Q)
    assert span(exporter, "engine.answer").status.status_code != StatusCode.ERROR


def test_marking_an_error_is_a_no_op_when_tracing_is_off():
    assert not tracing.enabled()
    with tracing.span("off") as s:
        tracing.set_error(s, "ignored")
    assert tracing.current_trace_id() is None


def test_shutdown_detaches_every_framework_instrumentor():
    from pydantic_ai import Agent

    tracing.configure_tracing(Settings(), exporter=InMemorySpanExporter())
    attached = list(tracing._instrumentors)
    assert {type(i).__name__ for i in attached} == {
        "LangChainInstrumentor",
        "GoogleADKInstrumentor",
        "LiteLLMInstrumentor",
    }
    assert all(i.is_instrumented_by_opentelemetry for i in attached)
    assert Agent._instrument_default not in (None, False)
    tracing.shutdown_tracing()
    assert not any(i.is_instrumented_by_opentelemetry for i in attached)
    assert Agent._instrument_default is False
