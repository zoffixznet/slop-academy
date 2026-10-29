"""Replay the recorded model cassettes through the real engines, with the network guard on.

Each case builds its engine with no model given, so the real ChatOllama and PydanticAI
clients build the requests, parse the recorded responses and run the citation checks and
retries. A request with no recording fails the test with what changed; `make cassettes`
re-records (see tests/smoke/test_cassette_drift.py). The cassette machinery itself is tested
below on canned exchanges.
"""

from __future__ import annotations

import json

import httpx
import pytest

from cassette_cases import CANARY, CASES, CASSETTES, Case, outcome, run_case
from cassettes import (
    Cassette,
    CassetteMiss,
    CassetteTransport,
    compact_stream,
    compare,
    report,
    request_body,
)
from slop_academy.guardrails.checks import redact_pii


@pytest.fixture
def replaying(monkeypatch):
    """PydanticAI refuses every model request in unit tests; a replayed one is let through,
    and the socket guard still stops anything that falls past the cassette."""
    import pydantic_ai.models

    monkeypatch.setattr(pydantic_ai.models, "ALLOW_MODEL_REQUESTS", True)


@pytest.mark.parametrize("case", CASES, ids=lambda c: c.id)
def test_the_engine_replays_its_cassette(case: Case, settings, fixture_docs, replaying):
    cassette = Cassette.load(case.path)
    assert cassette.outcome is not None, f"{case.path} is missing; run `make cassettes`"
    transport = CassetteTransport(cassette, mode="none")
    result = run_case(case, transport, settings, fixture_docs)
    assert outcome(result) == cassette.outcome
    assert transport.unplayed() == 0, "the run asked for fewer requests than were recorded"


def test_every_engine_path_has_a_cassette():
    on_disk = {p.relative_to(CASSETTES).as_posix() for p in CASSETTES.rglob("*.json")}
    expected = {c.path.relative_to(CASSETTES).as_posix() for c in CASES}
    assert on_disk == expected


def test_the_committed_cassettes_hold_no_pii_and_no_headers():
    for path in CASSETTES.rglob("*.json"):
        text = path.read_text()
        assert redact_pii(text)[1] == [], f"{path} holds PII"
        for interaction in json.loads(text)["interactions"]:
            assert "headers" not in interaction["request"], path
            assert set(interaction["response"]) <= {
                "status",
                "content-type",
                "json",
                "ndjson",
                "text",
                "error",
            }


def test_the_question_with_an_email_was_recorded_redacted():
    """The engine redacts the question itself; the cassette's redaction would have caught it
    otherwise, and a live request with the address in it would still match."""
    (case,) = [c for c in CASES if c.name == "pii-in-question"]
    text = case.path.read_text()
    assert "jane.doe@example.com" not in text and "[EMAIL]" in text


# --- the machinery, on canned exchanges --------------------------------------------------


def _chat(content: str, **extra) -> bytes:
    return json.dumps(
        {"model": "m", "messages": [{"role": "user", "content": content}], **extra}
    ).encode()


def _request(content: bytes, path: str = "/api/chat") -> httpx.Request:
    return httpx.Request(
        "POST",
        f"http://localhost:11434{path}",
        content=content,
        headers={"Authorization": "Bearer sk-secret", "User-Agent": "ollama/1"},
    )


def _cassette(tmp_path, *responses, content: bytes = b"") -> Cassette:
    body = request_body(content or _chat("hello"))
    return Cassette(
        tmp_path / "c.json",
        [
            {"request": {"method": "POST", "path": "/api/chat", "body": body}, "response": r}
            for r in responses
        ],
    )


def test_matching_ignores_keep_alive_and_key_order():
    a = request_body(json.dumps({"model": "m", "keep_alive": "5m", "messages": []}).encode())
    b = request_body(json.dumps({"messages": [], "model": "m", "keep_alive": "2m"}).encode())
    assert a == b


def test_a_live_request_with_pii_matches_its_redacted_recording(tmp_path):
    reply = {"status": 200, "json": {"ok": True}}
    cassette = _cassette(tmp_path, reply, content=_chat("mail jane.doe@example.com"))
    assert "[EMAIL]" in json.dumps(cassette.interactions)
    transport = CassetteTransport(cassette)
    response = transport.handle_request(_request(_chat("mail jane.doe@example.com")))
    assert response.json() == {"ok": True}


def test_a_miss_names_the_field_and_the_words_that_changed(tmp_path):
    cassette = _cassette(
        tmp_path,
        {"status": 200, "json": {}},
        content=_chat("Use only facts stated in the excerpts."),
    )
    transport = CassetteTransport(cassette)
    with pytest.raises(CassetteMiss) as miss:
        transport.handle_request(_request(_chat("Use only facts given in the excerpts.")))
    message = str(miss.value)
    assert "messages[0].content" in message and "[stated -> given]" in message
    assert "make cassettes" in message


def test_identical_requests_replay_in_order_and_then_miss(tmp_path):
    cassette = _cassette(tmp_path, {"status": 500, "text": "busy"}, {"status": 200, "json": {}})
    transport = CassetteTransport(cassette)
    assert transport.handle_request(_request(_chat("hello"))).status_code == 500
    assert transport.handle_request(_request(_chat("hello"))).status_code == 200
    with pytest.raises(CassetteMiss):
        transport.handle_request(_request(_chat("hello")))


async def test_a_recorded_timeout_is_raised_again(tmp_path):
    transport = CassetteTransport(_cassette(tmp_path, {"error": "ReadTimeout"}))
    with pytest.raises(httpx.ReadTimeout):
        await transport.handle_async_request(_request(_chat("hello")))


def test_recording_drops_headers_and_redacts(tmp_path, monkeypatch):
    def real(self, request):
        return httpx.Response(
            200,
            headers={"content-type": "application/json", "set-cookie": "s=1"},
            json={"reply": "write to jane.doe@example.com"},
        )

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", real)
    transport = CassetteTransport(Cassette(tmp_path / "c.json"), mode="all")
    assert transport.handle_request(_request(_chat("hi"))).json()["reply"].endswith("example.com")
    transport.recording().save()
    text = (tmp_path / "c.json").read_text()
    assert "sk-secret" not in text and "ollama/1" not in text and "set-cookie" not in text
    assert "[EMAIL]" in text and "jane.doe" not in text


def test_an_ollama_stream_is_compacted_into_one_message():
    lines = [
        {"message": {"role": "assistant", "content": w}, "done": False} for w in ("a", "b", "c")
    ]
    lines.append({"message": {"role": "assistant", "content": ""}, "done": True, "eval_count": 3})
    merged, final = compact_stream(lines)
    assert merged["message"]["content"] == "abc" and final["eval_count"] == 3


def test_drift_tells_code_changes_from_model_changes(tmp_path):
    def cassette(prompt: str, model: str, status: str) -> Cassette:
        body = request_body(json.dumps({"model": model, "messages": [prompt]}).encode())
        return Cassette(
            tmp_path / "x.json",
            [
                {
                    "request": {"method": "POST", "path": "/api/chat", "body": body},
                    "response": {"status": 200, "json": {}},
                }
            ],
            {"status": status},
        )

    base = cassette("Use only facts", "a", "answered")
    assert compare(base, cassette("Use only facts", "a", "answered")).clean
    code = compare(base, cassette("Use just facts", "a", "answered"))
    assert code.request_changes and not code.answer_changes
    model = compare(base, cassette("Use only facts", "b", "refused"))
    assert model.model_changed and model.answer_changes == ["status: 'answered' -> 'refused'"]
    assert "answer drift" in report([model])


def test_the_canary_in_the_recorded_prompts_is_the_fixed_one():
    text = (CASSETTES / "chain" / "answer.json").read_text()
    assert CANARY in text


def test_adk_models_on_ollama_send_through_the_transport(settings):
    from slop_academy import llm

    assert "client" not in llm.adk_model(settings.chat, settings)._additional_args
    with llm.model_transport(httpx.MockTransport(lambda r: httpx.Response(200))):
        model = llm.adk_model(settings.chat, settings)
    handler = model._additional_args["client"]
    assert isinstance(handler.client._transport, httpx.MockTransport)


@pytest.mark.parametrize("engine", ["pydantic-ai", "adk"])
def test_a_miss_is_reported_even_when_the_client_wraps_it(
    engine, settings, fixture_docs, replaying, tmp_path
):
    """The OpenAI SDK and LiteLLM turn a transport's exception into a connection error, which
    the app reports as "cannot reach Ollama"; the case still fails with the miss."""
    transport = CassetteTransport(Cassette(tmp_path / "empty.json"))
    with pytest.raises(CassetteMiss, match="no recording for POST"):
        run_case(
            Case(engine, "x", "How does interrupt and Command resume work?"),
            transport,
            settings,
            fixture_docs,
        )


def test_requests_that_follow_a_changed_answer_are_not_code_drift(tmp_path):
    """The second request carries the first answer back (a tool call id, a draft): when the
    answer changed, the request after it differs without the code having changed."""

    def cassette(first_answer: str) -> Cassette:
        def turn(messages, reply):
            body = request_body(json.dumps({"model": "m", "messages": messages}).encode())
            return {
                "request": {"method": "POST", "path": "/api/chat", "body": body},
                "response": {"status": 200, "ndjson": [{"message": {"content": reply}}]},
            }

        return Cassette(
            tmp_path / "x.json",
            [turn(["q"], first_answer), turn(["q", first_answer], "done")],
            {"status": "answered"},
        )

    drift = compare(cassette("call_abc"), cassette("call_xyz"))
    assert drift.clean and drift.diverged_at == 1 and drift.responses_changed == 1
    assert "diverged at answer 1" in report([drift])
