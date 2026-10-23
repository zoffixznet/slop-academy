"""Tracing switched on and off: the mode it reports, the OTLP exporter path with a collector
that is down, instrumentors something else attached first, attribute cleaning, the no-op
span, and the Phoenix project lookup over HTTP."""

from __future__ import annotations

import logging

import httpx
import pytest
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from slop_academy import tracing
from slop_academy.config import Settings


@pytest.fixture(autouse=True)
def _tracing_off_after():
    yield
    tracing.shutdown_tracing()
    tracing.forget_project_ids()


def test_off_by_default_and_turning_it_off_drops_the_previous_provider():
    assert tracing.mode() == "off" and not tracing.enabled()
    exporter = InMemorySpanExporter()
    assert tracing.configure_tracing(Settings(), exporter=exporter)
    assert tracing.mode() == "memory" and tracing.enabled()
    # Reconfiguring with tracing off (and no test exporter) switches it off entirely.
    assert tracing.configure_tracing(Settings(tracing="off")) is False
    assert tracing.mode() == "off" and not tracing.enabled()
    with tracing.span("ignored") as s:
        s.set_attribute("k", "v")
    assert exporter.get_finished_spans() == ()
    assert tracing.current_trace_id() is None


def test_an_exporter_keeps_the_configured_mode_name():
    tracing.configure_tracing(Settings(tracing="phoenix"), exporter=InMemorySpanExporter())
    assert tracing.mode() == "phoenix"


def test_otlp_with_a_collector_that_is_down_never_breaks_the_app(caplog):
    s = Settings(tracing="otlp", otel_endpoint="http://127.0.0.1:9/v1/traces")
    assert tracing.configure_tracing(s) is True
    assert tracing.mode() == "otlp"
    processors = tracing._provider._active_span_processor._span_processors
    batch = [p for p in processors if type(p).__name__ == "BatchSpanProcessor"]
    assert len(batch) == 1
    assert batch[0]._batch_processor._exporter._endpoint == "http://127.0.0.1:9/v1/traces"
    # The exporter's own complaints about the collector are silenced.
    exporter_log = "opentelemetry.exporter.otlp.proto.http.trace_exporter"
    assert logging.getLogger(exporter_log).level == logging.CRITICAL
    with tracing.span("engine.answer", engine="chain") as sp:
        assert tracing.current_trace_id() is not None
        sp.set_attribute("status", "answered")
    tracing.flush()  # the export fails; nothing is raised
    tracing.shutdown_tracing()
    assert not tracing.enabled() and tracing.mode() == "off"


def test_an_instrumentor_attached_elsewhere_is_moved_to_the_app_provider():
    from langchain_core.runnables import RunnableLambda
    from openinference.instrumentation.langchain import LangChainInstrumentor
    from opentelemetry.sdk.trace import TracerProvider

    elsewhere = InMemorySpanExporter()
    other = TracerProvider(shutdown_on_exit=False)
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor

    other.add_span_processor(SimpleSpanProcessor(elsewhere))
    LangChainInstrumentor().instrument(tracer_provider=other)
    try:
        ours = InMemorySpanExporter()
        tracing.configure_tracing(Settings(), exporter=ours)
        RunnableLambda(lambda x: x + 1).invoke(1)
        assert [s.name for s in ours.get_finished_spans()], "LangChain spans reach the app"
        assert elsewhere.get_finished_spans() == ()
        tracing.shutdown_tracing()
        assert not LangChainInstrumentor().is_instrumented_by_opentelemetry
    finally:
        inst = LangChainInstrumentor()
        if inst.is_instrumented_by_opentelemetry:
            inst.uninstrument()
        other.shutdown()


def test_attribute_values_are_cleaned_for_the_sdk():
    class Thing:
        def __str__(self) -> str:
            return "thing!"

    cleaned = tracing._clean(
        {
            "none": None,
            "text": "x",
            "flag": True,
            "num": 2.5,
            "same": (1, 2),
            "mixed": [1, "a"],
            "bools_and_ints": [True, 1],
            "obj": Thing(),
            "nested": [[1], [2]],
        }
    )
    assert "none" not in cleaned
    assert cleaned["same"] == [1, 2] and cleaned["obj"] == "thing!"
    assert cleaned["mixed"] == ["1", "a"]
    assert cleaned["bools_and_ints"] == ["True", "1"]
    assert cleaned["nested"] == ["[1]", "[2]"]


def test_span_kinds():
    assert tracing._span_kind("retrieval") == "RETRIEVER"
    assert tracing._span_kind("guard.output") == "GUARDRAIL"
    assert tracing._span_kind("engine.answer") == "CHAIN"


def test_the_no_op_span_accepts_everything_a_real_span_does():
    with tracing.span("off", a=1) as s:
        s.set_attribute("a", 1)
        s.set_attributes({"b": 2})
        s.add_event("e", {"c": 3})
        s.set_status(object(), "why")
        assert s.get_span_context() is None
        tracing.set_attributes(s, d=[1, "x"])
        tracing.set_error(s, "ignored")


def test_no_trace_id_outside_a_span_while_tracing_is_on():
    tracing.configure_tracing(Settings(), exporter=InMemorySpanExporter())
    assert tracing.current_trace_id() is None
    with tracing.span("x"):
        assert len(tracing.current_trace_id()) == 32
    assert tracing.current_trace_id() is None


def test_the_case_id_is_scoped_to_its_token():
    assert tracing.current_case_id() is None
    token = tracing.set_case_id("golden-007")
    assert tracing.current_case_id() == "golden-007"
    tracing.reset_case_id(token)
    assert tracing.current_case_id() is None


# --- the Phoenix project lookup -----------------------------------------------------------


def _reply(status: int = 200, json_body=None, text: str | None = None):
    request = httpx.Request("GET", "http://phoenix.test/v1/projects")
    if text is not None:
        return httpx.Response(status, text=text, request=request)
    return httpx.Response(status, json=json_body, request=request)


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        (_reply(json_body={"data": [{"name": "other", "id": "A"}, {"name": "p", "id": "B"}]}), "B"),
        (_reply(json_body={"data": [{"name": "other", "id": "A"}]}), None),
        (_reply(json_body={}), None),
        (_reply(500, json_body={"error": "boom"}), None),
        (_reply(text="<html>not json</html>"), None),
    ],
    ids=["found", "not-created-yet", "no-data", "server-error", "not-json"],
)
def test_project_lookup_reads_phoenix_projects_api(monkeypatch, reply, expected):
    seen = []

    def fake_get(url, timeout):
        seen.append((url, timeout))
        return reply

    monkeypatch.setattr(httpx, "get", fake_get)
    assert tracing._lookup_project_id("http://phoenix.test", "p") == expected
    assert seen == [("http://phoenix.test/v1/projects", 1)]


def test_project_lookup_with_phoenix_down_is_none(monkeypatch):
    def refuse(url, timeout):
        raise httpx.ConnectError("connection refused")

    monkeypatch.setattr(httpx, "get", refuse)
    assert tracing._lookup_project_id("http://phoenix.test", "p") is None


def test_no_phoenix_link_without_a_trace_id():
    assert tracing.phoenix_trace_url(Settings(tracing="phoenix"), None) is None
    assert tracing.phoenix_trace_url(Settings(tracing="phoenix"), "") is None
