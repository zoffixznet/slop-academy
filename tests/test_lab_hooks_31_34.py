"""The hooks labs 31 to 34 build on: the steps each run took in a paired diff, the committed
price table, a hook around every eval case, the model recorded on each result, and unloading
a model to swap it for another. None of them changes an answer until a lab uses it."""

from __future__ import annotations

import httpx
import pytest
import yaml

from fakes import FakeStructuredChat, ai, answer_json
from slop_academy.engines import base
from slop_academy.engines.base import Engine, build_engine
from slop_academy.errors import ConfigError
from slop_academy.evals.prices import PRICES_PATH, Price, load_prices
from slop_academy.evals.report import PATH_ROWS, diff_results, render_diff, render_run
from slop_academy.evals.runner import run_eval
from slop_academy.ollama_api import OllamaClient
from slop_academy.schemas import Answer, EngineResult

Q1 = "How does interrupt and Command resume work in LangGraph?"
Q2 = "What does a LangGraph checkpointer store?"
Q3 = "How do you define a tool in PydanticAI?"


def _dataset(tmp_path, questions):
    path = tmp_path / "set.yaml"
    cases = [
        {"id": f"c-{i:02d}", "question": q, "topic": "langgraph"}
        for i, q in enumerate(questions, start=1)
    ]
    path.write_text(yaml.safe_dump({"kind": "golden", "name": "set", "cases": cases}))
    return str(path)


# --- labs 32 and 34: the model on each result ---------------------------------------------------


class Alternating(Engine):
    """Stands in for a router: answers alternate between two models and say which one."""

    name = "alternating"
    calls = 0

    def answer(self, question: str) -> EngineResult:
        Alternating.calls += 1
        model = "ollama:small" if Alternating.calls % 2 else None  # None: the default model
        return EngineResult(
            engine=self.name,
            question=question,
            status="answered",
            answer=Answer(answer="ok", citations=[], refused=False),
            model=model,
            trace=["route", "small" if model else "large"],
        )


def test_results_record_the_configured_model(runtime):
    chunk = runtime.retriever.search(Q1)[0].chunk
    model = FakeStructuredChat(responses=[ai(answer_json(chunk))])
    result = build_engine("chain", runtime, model=model).answer(Q1)
    assert result.model == runtime.settings.chat_model


def test_an_engine_can_name_the_model_it_used(runtime, tmp_path, monkeypatch):
    monkeypatch.setitem(base.REGISTRY, "alternating", "test_lab_hooks_31_34:Alternating")
    Alternating.calls = 0
    result = run_eval(runtime, "alternating", _dataset(tmp_path, [Q1, Q2, Q3]))
    default = runtime.settings.chat_model
    assert [r["model"] for r in result["cases"]] == ["ollama:small", default, "ollama:small"]
    assert result["summary"]["models"] == {"ollama:small": 2, default: 1}
    md = render_run(result)
    assert "## Models" in md and "| `ollama:small` | 2 |" in md


def test_a_single_model_run_has_no_models_section(runtime, tmp_path):
    chunk = runtime.retriever.search(Q1)[0].chunk
    model = FakeStructuredChat(responses=[ai(answer_json(chunk))] * 2)
    result = run_eval(runtime, "chain", _dataset(tmp_path, [Q1, Q2]), engine_model=model)
    assert result["summary"]["models"] == {runtime.settings.chat_model: 2}
    assert "## Models" not in render_run(result)


# --- lab 32: a hook around every case -----------------------------------------------------------


class Recorder:
    def __init__(self, stop_after: int | None = None) -> None:
        self.events: list[tuple] = []
        self.stop_after = stop_after
        self.tokens = 0

    def before_case(self, case_id, question):
        self.events.append(("before", case_id, question))
        if self.stop_after is not None and len(self.events) > 2 * self.stop_after:
            raise RuntimeError(f"budget spent after {self.stop_after} cases")

    def after_case(self, case_id, result):
        self.events.append(("after", case_id, result.status))
        self.tokens += (result.usage.input_tokens or 0) + (result.usage.output_tokens or 0)


def test_case_hook_sees_every_case_in_order(runtime, tmp_path):
    chunk = runtime.retriever.search(Q1)[0].chunk
    model = FakeStructuredChat(responses=[ai(answer_json(chunk))] * 2)
    hook = Recorder()
    result = run_eval(
        runtime, "chain", _dataset(tmp_path, [Q1, Q2]), engine_model=model, case_hook=hook
    )
    assert hook.events == [
        ("before", "c-01", Q1),
        ("after", "c-01", result["cases"][0]["status"]),
        ("before", "c-02", Q2),
        ("after", "c-02", result["cases"][1]["status"]),
    ]
    assert hook.tokens == result["summary"]["total_tokens"] > 0


def test_a_hook_that_raises_ends_that_case_only(runtime, tmp_path):
    chunk = runtime.retriever.search(Q1)[0].chunk
    model = FakeStructuredChat(responses=[ai(answer_json(chunk))] * 3)
    hook = Recorder(stop_after=1)
    result = run_eval(
        runtime, "chain", _dataset(tmp_path, [Q1, Q2, Q3]), engine_model=model, case_hook=hook
    )
    rows = {r["id"]: r for r in result["cases"]}
    assert rows["c-01"]["status"] != "crashed"
    for cid in ("c-02", "c-03"):
        assert rows[cid]["status"] == "crashed"
        assert "budget spent after 1 cases" in rows[cid]["error"]
    assert result["summary"]["errored"] == 2
    assert [e[0] for e in hook.events].count("after") == 1


# --- lab 31: the steps each run took ------------------------------------------------------------


def _run(label, traces):
    return {
        "label": label,
        "dataset": "set",
        "created": "2026-01-01T00:00:00+00:00",
        "summary": {},
        "cases": [
            {
                "id": cid,
                "question": f"question {cid}",
                "status": "answered",
                "trace": trace,
                "scores": {},
                "assertions": {"schema_valid": True},
                "latency_s": 1.0,
                "llm_calls": 2,
            }
            for cid, trace in traces.items()
        ],
    }


def test_diff_lists_cases_whose_path_changed():
    same = ["input_guard", "retrieve", "grade_documents", "generate", "validate"]
    a = _run("langgraph", {"c-01": same, "c-02": same, "c-03": []})
    b = _run(
        "ported",
        {
            "c-01": same,
            "c-02": ["input_guard", "retrieve", "grade_documents", "rewrite_query", "refuse"],
            "c-03": same,  # no trace on one side: nothing to compare
        },
    )
    diff = diff_results(a, b)
    assert [p["id"] for p in diff["path_changes"]] == ["c-02"]
    assert diff["path_changes"][0]["b"][-1] == "refuse"
    md = render_diff(diff)
    assert "## Path changes" in md
    assert "| c-02 | input_guard > retrieve > grade_documents > generate > validate |" in md


def test_long_path_change_lists_are_cut_in_markdown():
    n = PATH_ROWS + 3
    a = _run("a", {f"c-{i:03d}": ["retrieve", "generate"] for i in range(n)})
    b = _run("b", {f"c-{i:03d}": ["retrieve", "rewrite", "generate"] for i in range(n)})
    diff = diff_results(a, b)
    assert len(diff["path_changes"]) == n
    md = render_diff(diff)
    assert md.count("retrieve > rewrite > generate") == PATH_ROWS
    assert "3 more in the JSON diff" in md


# --- lab 32: the price table --------------------------------------------------------------------


def test_committed_price_table_loads_and_prices_the_default_models():
    table = load_prices()
    assert table.as_of and table.currency == "USD"
    assert table.price_for("ollama:slop-qwen3-4b-instruct") == Price(0.0, 0.0)
    assert table.price_for("google:gemini-2.5-flash") is not None
    for provider in ("google", "anthropic", "openai"):
        assert provider in table.sources
        assert any(key.startswith(f"{provider}:") for key in table.models)
    assert table.price_for("openai:not-a-model") is None  # unknown is not free


@pytest.mark.parametrize(
    ("entry", "message"),
    [
        ({"nope:x": {"input": 1, "output": 1}}, "nope:x"),
        ({"ollama:*": {"input": 0}}, "exactly `input` and `output`"),
        ({"google:g": {"input": -1, "output": 1}}, "non-negative"),
        ({"google:g": {"input": "cheap", "output": 1}}, "non-negative"),
        ({"bad:*": {"input": 0, "output": 0}}, "unknown provider"),
    ],
)
def test_price_table_problems_name_the_entry(tmp_path, entry, message):
    path = tmp_path / "prices.yaml"
    path.write_text(yaml.safe_dump({"as_of": "2026-01-01", "models": entry}))
    with pytest.raises(ConfigError, match=message):
        load_prices(path)


def test_missing_price_table_is_a_config_error(tmp_path):
    with pytest.raises(ConfigError, match="cannot read"):
        load_prices(tmp_path / "absent.yaml")
    assert PRICES_PATH.name == "prices.yaml"


# --- lab 34: swapping models inside the budget --------------------------------------------------


def test_unload_sends_keep_alive_zero(monkeypatch):
    sent = []

    def fake_request(method, url, timeout=None, **kwargs):
        sent.append((method, url, kwargs.get("json")))
        status = 404 if kwargs["json"]["model"] == "missing" else 200
        return httpx.Response(status, request=httpx.Request(method, url), content=b"{}")

    monkeypatch.setattr(httpx, "request", fake_request)
    client = OllamaClient("http://ollama.invalid:11434/")
    assert client.unload("slop-qwen3-4b-instruct") is True
    assert client.unload("missing") is False
    assert sent[0] == (
        "POST",
        "http://ollama.invalid:11434/api/generate",
        {"model": "slop-qwen3-4b-instruct", "keep_alive": 0},
    )
