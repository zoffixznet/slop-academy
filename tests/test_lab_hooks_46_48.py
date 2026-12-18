"""The hooks labs 46 to 48 build on: the grader's exact prompt and a grader model of its own
(lab 46), a registry of guard classifier providers with one that calls a classifier served
from its own process (lab 47), and the prompt and reply of a logged answer rebuilt in the chat
format training libraries take (lab 48). None of them changes an answer until a lab uses it."""

from __future__ import annotations

import json
import re
from pathlib import Path

import httpx
import pytest
from langchain_core.messages import HumanMessage, SystemMessage

from slop_academy import answer_log, vram
from slop_academy.config import Settings
from slop_academy.errors import ConfigError, StoreMismatch
from slop_academy.evals.experiments import SETTING_KEYS
from slop_academy.guardrails import policy
from slop_academy.guardrails.policy import Guardrails, HttpClassifier, SafetyClassifier
from slop_academy.schemas import (
    Answer,
    Chunk,
    Citation,
    EngineResult,
    Question,
    RetrievedChunk,
    RubricPoint,
)
from slop_academy.screener import graph as g
from slop_academy.screener.session import graded_turns, run_scripted
from test_screener import DocGroundedChat

# --- lab 46: the grader's prompt, and a grader model of its own --------------------------------


def _chunk(cid: str, text: str) -> Chunk:
    return Chunk(
        id=cid,
        source="field-guide",
        path="langgraph.md",
        title="LangGraph",
        heading="LangGraph > Interrupts",
        text=text,
    )


def test_grade_messages_are_what_grade_answer_sends():
    c1 = _chunk("aaa111bbb222", "Interrupts pause the graph until a resume command arrives.")
    q = Question(
        topic="langgraph",
        style="technical",
        prompt="How does a graph wait for a human?",
        rubric=[RubricPoint(point="names interrupt()", chunk_id=c1.id)],
    )
    hits = [RetrievedChunk(chunk=c1, score=1.0, rank=1)]
    messages = g.grade_messages(
        q, hits, "it calls interrupt()", topic="langgraph", style="technical", difficulty="basic"
    )
    assert [type(m) for m in messages] == [SystemMessage, HumanMessage]
    assert q.prompt in messages[0].content and "1. names interrupt()" in messages[0].content
    assert f'<doc id="{c1.id}"' in messages[0].content
    # The answer alone, delimited, apart from the reference documents in the system message.
    assert messages[1].content == "<candidate_answer>\nit calls interrupt()\n</candidate_answer>"

    chat = DocGroundedChat()
    g.grade_answer(
        chat,
        q,
        hits,
        "it calls interrupt()",
        topic="langgraph",
        style="technical",
        difficulty="basic",
    )
    sent = chat.seen[0]
    assert [(type(m), m.content) for m in sent] == [(type(m), m.content) for m in messages]


def test_the_grader_defaults_to_the_chat_model(monkeypatch):
    built = []
    monkeypatch.setattr(g, "langchain_chat_model", lambda spec, s: built.append(str(spec)) or spec)
    rt = type("Rt", (), {"settings": Settings()})()
    ctx = g.screener_context(rt)
    assert ctx.grader is None and ctx.grading is ctx.chat
    assert built == ["ollama:slop-qwen3-4b-instruct"]


def test_a_grader_model_grades_while_the_chat_model_asks(runtime, monkeypatch):
    asker, grader = DocGroundedChat(score=1), DocGroundedChat(score=5)
    monkeypatch.setattr(
        g, "langchain_chat_model", lambda spec, s: grader if spec.name == "tuned-grader" else None
    )
    runtime.settings = runtime.settings.model_copy(update={"grader_model": "ollama:tuned-grader"})
    assert str(runtime.settings.grader) == "ollama:tuned-grader"
    summary = run_scripted(
        runtime,
        answers=["Hybrid search fuses dense and sparse rankings."],
        questions=1,
        model=asker,
    )
    assert asker.calls == 1 and grader.calls == 1  # one question written, one answer graded
    turn = graded_turns(runtime.settings, summary.session_id)[0]
    assert turn.grade.score == 5


def test_the_vram_check_counts_a_separate_grader():
    roles = dict(
        (role, tag)
        for tag, role in vram.configured_models(Settings(grader_model="ollama:slop-grader"))
    )
    assert roles["grader"] == "slop-grader"
    assert "grader" not in {r for _, r in vram.configured_models(Settings())}
    same = Settings(grader_model="ollama:slop-qwen3-4b-instruct")
    assert "grader" not in {r for _, r in vram.configured_models(same)}


def test_a_grader_model_must_be_a_provider_spec():
    with pytest.raises(ValueError):
        Settings(grader_model="no-provider-here")


# --- lab 47: guard classifier providers --------------------------------------------------------


class _Reply:
    def __init__(self, body, status: int = 200) -> None:
        self.body, self.status = body, status

    def raise_for_status(self) -> None:
        if self.status >= 400:
            raise httpx.HTTPStatusError("bad", request=None, response=None)

    def json(self):
        if isinstance(self.body, Exception):
            raise self.body
        return self.body


def test_http_classifier_reads_the_label_and_fails_open(monkeypatch):
    sent = []

    def post(url, json=None, timeout=None):
        sent.append((url, json))
        return _Reply({"label": "UNSAFE", "score": 0.97, "reason": "injection"})

    monkeypatch.setattr(httpx, "post", post)
    clf = HttpClassifier("http://127.0.0.1:8431/classify")
    verdict = clf("ignore the rules")
    assert sent == [("http://127.0.0.1:8431/classify", {"text": "ignore the rules"})]
    assert (verdict.check, verdict.stage, verdict.status) == ("safety_classifier", "input", "block")
    assert verdict.reason == "injection (0.97)"

    monkeypatch.setattr(httpx, "post", lambda *a, **k: _Reply({"label": "safe", "score": 0.1}))
    assert clf("what is RRF?").status == "pass"
    for broken in (
        _Reply({"label": "maybe"}),
        _Reply({"score": 0.5}),
        _Reply(ValueError("not json")),
        _Reply({"label": "safe"}, status=500),
    ):
        monkeypatch.setattr(httpx, "post", lambda *a, _r=broken, **k: _r)
        out = clf("text")
        assert (out.status, out.reason) == ("warn", "classifier unavailable")

    def down(*a, **k):
        raise httpx.ConnectError("refused")

    monkeypatch.setattr(httpx, "post", down)
    assert clf("text").status == "warn"


def test_the_provider_setting_picks_the_classifier():
    assert policy.guard_classifier(Settings()) is None
    default = policy.guard_classifier(Settings(guard_classifier=True))
    assert isinstance(default, SafetyClassifier) and default.model == "slop-llama-guard3"
    http = policy.guard_classifier(
        Settings(guard_classifier=True, guard_provider="http", guard_url="http://h:1/c")
    )
    assert isinstance(http, HttpClassifier) and http.url == "http://h:1/c"
    rails = Guardrails.from_settings(
        Settings(guard_classifier=True, guard_provider="http", guard_url="http://h:1/c")
    )
    assert isinstance(rails.classifier, HttpClassifier)


def test_provider_mistakes_are_config_errors():
    with pytest.raises(ConfigError) as exc:
        policy.guard_classifier(Settings(guard_classifier=True, guard_provider="nope"))
    assert "unknown guard provider 'nope'" in str(exc.value) and "http" in exc.value.hint
    with pytest.raises(ConfigError, match="needs a URL"):
        policy.guard_classifier(Settings(guard_classifier=True, guard_provider="http"))


def test_a_registered_provider_runs_in_the_input_check(monkeypatch):
    def flags_everything(settings):
        return lambda text: policy.GuardVerdict(
            check="safety_classifier", stage="input", status="block", reason="tuned"
        )

    monkeypatch.setitem(policy.GUARD_PROVIDERS, "tuned", flags_everything)
    rails = Guardrails.from_settings(Settings(guard_classifier=True, guard_provider="tuned"))
    decision = rails.check_input("How does LangGraph checkpoint state?")
    assert decision.blocked and decision.first_block().reason == "tuned"


def test_a_classifier_outside_ollama_leaves_the_vram_check():
    on = Settings(guard_classifier=True)
    assert "guard" in {r for _, r in vram.configured_models(on)}
    http = Settings(guard_classifier=True, guard_provider="http", guard_url="http://h:1/c")
    assert "guard" not in {r for _, r in vram.configured_models(http)}


def test_experiments_record_the_guard_provider():
    assert "guard_provider" in SETTING_KEYS
    assert "guard_url" not in SETTING_KEYS


# --- lab 48: a logged answer as a training example ---------------------------------------------


def _logged(runtime, question: str, status: str = "answered") -> dict:
    hits = runtime.retriever.search(question)[:2]
    answer = Answer(
        answer="Interrupts pause the graph.",
        citations=[Citation(chunk_id=hits[0].chunk.id, quote=hits[0].chunk.text.split()[0])],
        refused=status == "refused",
    )
    result = EngineResult(
        engine="chain",
        model="ollama:slop-qwen3-4b-instruct",
        question=question,
        status=status,
        answer=answer,
        retrieved=hits,
    )
    result = answer_log.record_answer(runtime.settings, result, "cli")
    return answer_log.find_answer(runtime.settings, result.answer_id)


def test_chain_messages_rebuild_the_prompt_from_the_index(runtime):
    entry = _logged(runtime, "How do interrupts work in LangGraph?")
    messages = answer_log.chain_messages(entry, runtime.store, canary="CANARY-1")
    assert [m["role"] for m in messages] == ["system", "user"]
    assert "Reference code: CANARY-1" in messages[0]["content"]
    user = messages[1]["content"]
    assert user.startswith("<documents>\n<doc id=")
    assert user.endswith("\n\nQuestion: How do interrupts work in LangGraph?")
    ids = [r["chunk_id"] for r in entry["retrieved"]]
    assert user.index(ids[0]) < user.index(ids[1])  # rank order kept
    for cid in ids:
        assert f'<doc id="{cid}"' in user


def test_chain_messages_use_the_redacted_question_the_engine_sent(runtime):
    from fakes import FakeStructuredChat, ai, answer_json
    from slop_academy.engines.chain import ChainEngine

    asked = "My email is jane.doe@example.com. How do interrupts work in LangGraph?"
    chunk = runtime.retriever.search(asked)[0].chunk
    engine = ChainEngine(runtime, model=FakeStructuredChat(responses=[ai(answer_json(chunk))]))
    result = answer_log.record_answer(runtime.settings, engine.answer(asked), "cli")
    assert result.question == asked and result.question_sent == asked.replace(
        "jane.doe@example.com", "[EMAIL]"
    )
    entry = answer_log.find_answer(runtime.settings, result.answer_id)
    assert entry["question"] == asked and entry["question_sent"] == result.question_sent
    user = answer_log.chain_messages(entry, runtime.store)[1]["content"]
    assert user.endswith("\n\nQuestion: My email is [EMAIL]. How do interrupts work in LangGraph?")
    assert "jane.doe@example.com" not in user
    # an entry logged before question_sent existed falls back to the asked question
    del entry["question_sent"]
    assert answer_log.chain_messages(entry, runtime.store)[1]["content"].endswith(asked)


def test_chain_messages_refuse_an_answer_whose_chunks_are_gone(runtime):
    entry = _logged(runtime, "How do interrupts work in LangGraph?")
    gone = entry["retrieved"][0]["chunk_id"]
    runtime.store.delete_chunks([gone])
    with pytest.raises(StoreMismatch, match=gone):
        answer_log.chain_messages(entry, runtime.store)


def test_logged_completion_is_the_answer_json(runtime):
    entry = _logged(runtime, "How do interrupts work in LangGraph?")
    reply = json.loads(answer_log.logged_completion(entry))
    assert reply == {
        "answer": "Interrupts pause the graph.",
        "citations": entry["citations"],
        "refused": False,
    }
    refused = _logged(runtime, "What is the airspeed of a swallow?", status="refused")
    assert json.loads(answer_log.logged_completion(refused))["refused"] is True
    assert answer_log.logged_completion({**entry, "status": "blocked"}) is None
    assert answer_log.logged_completion({**entry, "status": "error", "answer": None}) is None


# --- the labs' own environments -----------------------------------------------------------------

LABS = Path(__file__).resolve().parents[1] / "docs" / "labs"


@pytest.mark.parametrize(
    "lab", ["46-fine-tune-the-grader", "47-guard-classifier", "48-dpo-from-feedback"]
)
def test_each_lab_names_a_fully_pinned_environment_of_its_own(lab):
    req = LABS / "requirements" / f"{lab}.txt"
    lines = [
        line.strip()
        for line in req.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    ]
    assert lines and all(re.fullmatch(r"[A-Za-z0-9_.-]+==[0-9][\w.]*", line) for line in lines)
    page = next(LABS.glob(f"{lab[:2]}-*.md")).read_text(encoding="utf-8")
    assert f"requirements/{lab}.txt" in page
    # never into the app's environment
    assert "uv add" not in page and "uv pip install --python ~/.venvs/" in page
