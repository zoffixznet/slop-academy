"""The lab 48 scripts end to end on the fixture corpus with fakes: the sampler splits the
questions, logs every answer and rates it (and resumes); the pair builder turns the ratings
into pairs and counts what each rule dropped; the budgeted eval keeps one chat model
resident; the trainer's split holds out whole questions."""

from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from pydantic_ai.models.test import TestModel

from slop_academy import answer_log
from slop_academy.evals.datasets import load_dataset
from slop_academy.evals.judge import JudgeVerdict, KeyPointCheck
from slop_academy.guardrails.policy import Guardrails
from slop_academy.schemas import Answer, Citation, EngineResult

ROOT = Path(__file__).resolve().parents[1]
FIXTURE_GOLDEN = str(ROOT / "tests" / "fixtures" / "evals" / "fixture-golden.yaml")
DOC = re.compile(r'<doc id="([^"]+)"[^>]*>\n(.*?)\n</doc>', re.S)


def _script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


class CyclingChat:
    """A structured-output fake grounded in the first document of its prompt whose reply
    cycles: a verified quote, a made-up quote, a refusal, an unknown chunk id."""

    def __init__(self) -> None:
        self.calls = 0

    def with_structured_output(self, schema, **kwargs):
        def respond(value):
            messages = value.to_messages() if hasattr(value, "to_messages") else value
            text = "\n".join(getattr(m, "content", "") for m in messages)
            cid, body = DOC.findall(text)[0]
            kind, self.calls = self.calls % 4, self.calls + 1
            payload = [
                {
                    "answer": "A verified answer, grounded in the excerpt.",
                    "citations": [{"chunk_id": cid, "quote": " ".join(body.split()[:5])}],
                    "refused": False,
                },
                {
                    "answer": "An answer with a quote that is not in the excerpt.",
                    "citations": [{"chunk_id": cid, "quote": "words the excerpt never says"}],
                    "refused": False,
                },
                {"answer": "The documents do not cover this.", "citations": [], "refused": True},
                {
                    "answer": "An answer citing a chunk that was never retrieved.",
                    "citations": [{"chunk_id": "ffffffffffff", "quote": "x"}],
                    "refused": False,
                },
            ][kind]
            msg = AIMessage(content=json.dumps(payload))
            return {"raw": msg, "parsed": schema.model_validate(payload), "parsing_error": None}

        return RunnableLambda(respond)


def fake_judge(prompt: str) -> JudgeVerdict:
    answer = prompt.split("Assistant's answer:")[1]
    good = "verified" in answer
    return JudgeVerdict(
        faithfulness=5 if good else 2,
        faithfulness_reason="supported" if good else "not supported",
        key_points=[KeyPointCheck(point="p", covered=good) for _ in range(3)],
    )


def _grounded(runtime):
    """The hash embedder's scores are not real similarities: grounding never blocks here."""
    runtime.guardrails = Guardrails.from_settings(
        runtime.settings.model_copy(update={"min_dense_score": 0.0})
    )
    return runtime


def test_the_split_spreads_the_held_out_questions_over_topics():
    sample = _script("lab48_sample")
    ds = load_dataset(FIXTURE_GOLDEN)
    picked = sample.spread_over_topics(ds.cases, 4, seed=0)
    topics = {c.topic for c in ds.cases if c.id in picked}
    assert len(picked) == 4 and len(topics) == 4  # one per topic before any topic repeats
    assert picked == sample.spread_over_topics(ds.cases, 4, seed=0)
    assert sample.spread_over_topics(ds.cases, 99, seed=0) == sorted(c.id for c in ds.cases)


def test_the_sampler_logs_rates_and_resumes(runtime, tmp_path):
    sample = _script("lab48_sample")
    _grounded(runtime)
    out, feedback = tmp_path / "lab48", tmp_path / "feedback"
    args = ["--dataset", FIXTURE_GOLDEN, "--out", str(out), "--feedback", str(feedback)]
    args += ["--heldout-count", "1", "--questions", "9", "--samples", "4", "--seed", "3"]
    chat = CyclingChat()
    assert sample.main(args, rt=runtime, chat=chat, judge=fake_judge) == 0
    assert runtime.settings.output_retries == 0 and runtime.settings.temperature == 0.8

    heldout = sample.read_ids(out / "heldout.txt")
    assert len(heldout) == 1
    held = load_dataset(str(out / "golden-feedback-heldout.yaml"))
    assert [c.id for c in held.cases] == sorted(heldout)
    assert held.cases[0].provenance == {"split": "lab48-heldout", "seed": 3}
    assert held.name == "golden-feedback-heldout"

    samples = _jsonl(out / "samples.jsonl")
    assert len(samples) == 20 and chat.calls == 20  # five training questions, four each
    assert {s["case_id"] for s in samples} == {
        "fx-01",
        "fx-02",
        "fx-03",
        "fx-04",
        "fx-05",
        "fx-06",
    } - heldout
    logged = {e["id"]: e for e in answer_log.read_answers(runtime.settings)}
    assert all(s["answer_id"] in logged for s in samples)
    assert all(logged[s["answer_id"]]["source"] == "lab48-sample" for s in samples)

    ratings = {r["answer_id"]: r for r in _jsonl(feedback / "ratings.jsonl")}
    assert len(ratings) == 20 and all(r["who"] == "ai:judge" for r in ratings.values())
    by_kind = {}
    for s in samples:
        by_kind.setdefault(s["case_id"], {})[s["sample"]] = ratings[s["answer_id"]]
    for case_id, kinds in by_kind.items():
        verified, fabricated, refused, unknown = (kinds[i] for i in range(4))
        if case_id == "fx-06":  # the question the corpus cannot answer
            assert [k["rating"] for k in (verified, fabricated, refused, unknown)] == [
                "down",
                "down",
                "up",
                "down",
            ]
            assert refused["scores"]["should_refuse"] and refused["scores"]["model_refused"]
            continue
        assert verified["rating"] == "up" and verified["scores"] == {
            "should_refuse": False,
            "model_refused": False,
            "citations": "pass",
            "coverage": 1.0,
            "faithfulness": 1.0,
        }
        assert fabricated["rating"] == "down" and fabricated["scores"]["citations"] == "warn"
        # the log holds the guard's rewrite (the quote dropped); the rating keeps the model's own
        assert logged[fabricated["answer_id"]]["citations"][0]["quote"] == ""
        assert fabricated["model_output"]["citations"][0]["quote"] == "words the excerpt never says"
        assert refused["rating"] == "down" and refused["scores"]["model_refused"]
        assert unknown["rating"] == "down" and unknown["scores"]["citations"] == "block"
        assert logged[unknown["answer_id"]]["status"] == "refused"

    # a second run finds everything done and generates and rates nothing more
    assert sample.main(args, rt=runtime, chat=chat, judge=fake_judge) == 0
    assert chat.calls == 20 and len(_jsonl(feedback / "ratings.jsonl")) == 20


def test_a_failed_judge_call_leaves_the_answer_for_the_retry_pass(runtime, tmp_path, capsys):
    sample = _script("lab48_sample")
    _grounded(runtime)
    out, feedback = tmp_path / "lab48", tmp_path / "feedback"
    args = ["--dataset", FIXTURE_GOLDEN, "--out", str(out), "--feedback", str(feedback)]
    args += ["--heldout-count", "1", "--questions", "2", "--samples", "4", "--seed", "3"]
    calls = []

    def flaky_judge(prompt: str) -> JudgeVerdict:
        calls.append(prompt)
        if len(calls) == 1:
            raise TimeoutError("Request timed out.")
        return fake_judge(prompt)

    assert sample.main(args, rt=runtime, chat=CyclingChat(), judge=flaky_judge) == 0
    summary = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert summary["samples"] == summary["ratings"] == 8 and summary["unrated"] == 0
    assert calls[0] == calls[-1]  # the failed answer was judged again in the second pass


def test_the_pair_builder_pairs_clear_winners_and_counts_the_drops(runtime, tmp_path, capsys):
    sample, pairs = _script("lab48_sample"), _script("lab48_pairs")
    _grounded(runtime)
    out, feedback = tmp_path / "lab48", tmp_path / "feedback"
    args = ["--dataset", FIXTURE_GOLDEN, "--out", str(out), "--feedback", str(feedback)]
    args += ["--heldout-count", "1", "--questions", "9", "--samples", "4", "--seed", "3"]
    sample.main(args, rt=runtime, chat=CyclingChat(), judge=fake_judge)
    heldout = sample.read_ids(out / "heldout.txt")
    # one more answer that needed a retry, on a training question, rated up by a person
    case = next(c for c in load_dataset(FIXTURE_GOLDEN).cases if c.id not in heldout | {"fx-06"})
    hits = runtime.retriever.search(case.question)
    retried = EngineResult(
        engine="chain",
        question=case.question,
        status="answered",
        answer=Answer(
            answer="A retried answer.",
            citations=[Citation(chunk_id=hits[0].chunk.id, quote=hits[0].chunk.text.split()[0])],
            refused=False,
        ),
        retrieved=hits,
    )
    retried.usage.retries = 1
    retried = answer_log.record_answer(runtime.settings, retried, "cli")
    with (feedback / "ratings.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"answer_id": retried.answer_id, "rating": "up", "who": "jane"}) + "\n")

    pairs_path = out / "pairs.jsonl"
    code = pairs.main(
        [
            "--dataset",
            FIXTURE_GOLDEN,
            "--feedback",
            str(feedback),
            "--out",
            str(pairs_path),
            "--heldout",
            str(out / "heldout.txt"),
        ],
        rt=runtime,
    )
    assert code == 0
    printed = capsys.readouterr().out
    summary = json.loads(printed[printed.index("{\n") :])
    assert summary["drops"] == {"retried": 1} and summary["by_origin"] == {"ai": 10}
    assert summary["lengths"]["chosen_longer_share"] == 0.4
    rows = _jsonl(pairs_path)
    # five training questions, two pairs each: the verified answer over the unknown-id one and
    # the refusal (or, for the should-refuse question, the refusal over two answers)
    assert len(rows) == 10 and {r["origin"] for r in rows} == {"ai"}
    assert {r["question_id"] for r in rows} == {
        "fx-01",
        "fx-02",
        "fx-03",
        "fx-04",
        "fx-05",
        "fx-06",
    } - heldout
    for r in rows:
        assert [m["role"] for m in r["prompt"]] == ["system", "user"]
        assert re.search(r"Reference code: SLOP-CANARY-[0-9a-f]{12}", r["prompt"][0]["content"])
        assert r["chat_template_kwargs"] == {"enable_thinking": False}
        chosen = json.loads(r["chosen"][0]["content"])
        rejected = json.loads(r["rejected"][0]["content"])
        assert r["chosen_quality"] - r["rejected_quality"] >= 0.4
        if r["question_id"] == "fx-06":
            assert chosen["refused"] and not rejected["refused"]
        else:
            assert chosen["answer"].startswith("A verified answer")
            assert rejected["refused"] or rejected["citations"][0]["chunk_id"] == "ffffffffffff"
    assert len({r["prompt"][0]["content"] for r in rows}) == len(rows)  # a fresh canary each
    # the fabricated-quote answer is the model's own text again, not the guard's rewrite
    fabricated = [
        r
        for r in rows
        if json.loads(r["rejected"][0]["content"])["answer"].startswith("An answer with")
    ]
    assert fabricated == [] or all(
        json.loads(r["rejected"][0]["content"])["citations"][0]["quote"]
        == "words the excerpt never says"
        for r in fabricated
    )


def test_the_pair_builder_scores_and_drop_rules():
    pairs = _script("lab48_pairs")
    judged = {
        "scores": {
            "model_refused": False,
            "citations": "pass",
            "coverage": 1.0,
            "faithfulness": 1.0,
        }
    }
    assert pairs.quality(judged, False) == 1.0
    warned = {
        "scores": {
            "model_refused": False,
            "citations": "warn",
            "coverage": 1.0,
            "faithfulness": 1.0,
        }
    }
    assert pairs.quality(warned, False) == 0.6
    refused = {"scores": {"model_refused": True, "citations": "pass"}}
    assert pairs.quality(refused, False) == 0.0 and pairs.quality(refused, True) == 1.0
    assert pairs.quality({"rating": "up", "who": "jane"}, False) == 1.0
    assert pairs.quality({"rating": "down", "who": "jane"}, False) == 0.0
    assert pairs.is_human({"who": "jane"}) and not pairs.is_human({"who": "ai:judge"})
    scored = [(1.0, {}, {}, "a"), (0.9, {}, {}, "b"), (0.5, {}, {}, "c"), (0.0, {}, {}, "d")]
    picked = pairs.pick_pairs(scored, margin=0.4, chosen_min=0.6, max_pairs=2)
    assert [(p[0][3], p[1][3]) for p in picked] == [("a", "d"), ("b", "c")]
    assert pairs.pick_pairs(scored, margin=0.6, chosen_min=0.6, max_pairs=2) == [
        (scored[0], scored[3])
    ]
    assert pairs.pick_pairs(scored[:2], margin=0.4, chosen_min=0.6, max_pairs=2) == []
    one_good = [(1.0, {}, {}, "a"), (0.0, {}, {}, "b"), (0.0, {}, {}, "c"), (0.5, {}, {}, "d")]
    picked = pairs.pick_pairs(one_good, margin=0.4, chosen_min=0.6, max_pairs=3)
    assert [(p[0][3], p[1][3]) for p in picked] == [("a", "c"), ("a", "b"), ("a", "d")]
    assert len(pairs.pick_pairs(one_good, margin=0.4, chosen_min=0.6, max_pairs=2)) == 2
    assert pairs.rewritten(
        {"flagged": [{"stage": "output", "check": "citations", "status": "warn"}]}
    )
    assert not pairs.rewritten({"flagged": [{"stage": "input", "check": "pii", "status": "warn"}]})


def test_the_budgeted_eval_keeps_one_chat_model_resident(runtime, tmp_path):
    evaluate = _script("lab48_eval")

    class Client:
        def __init__(self) -> None:
            self.events: list[str] = []
            self.resident = {"slop-nomic-embed-text": 300}

        def loaded(self):
            return [{"name": n, "size_vram": mb * 2**20} for n, mb in self.resident.items()]

        def unload(self, tag):
            self.events.append(f"unload {tag}")
            self.resident.pop(tag, None)
            return True

    client = Client()
    _grounded(runtime)

    class Chat(CyclingChat):
        def with_structured_output(self, schema, **kwargs):
            inner = super().with_structured_output(schema, **kwargs)

            def loads(value):
                client.resident["lab48-dpo"] = 2600  # the model under test is now resident
                return inner.invoke(value)

            return RunnableLambda(loads)

    judge = TestModel(
        custom_output_args={
            "faithfulness": 4,
            "faithfulness_reason": "ok",
            "key_points": [{"point": "p", "covered": True}],
        }
    )
    code = evaluate.main(
        ["-d", FIXTURE_GOLDEN, "-n", "2", "--model", "ollama:lab48-dpo", "-x", "lab48-test"],
        rt=runtime,
        engine_model=Chat(),
        judge_model=judge,
        client=client,
    )
    assert code == 0
    runs = sorted(runtime.settings.runs_dir.iterdir())
    assert len(runs) == 1
    report = json.loads((runs[0] / "report.json").read_text(encoding="utf-8"))
    assert [r["id"] for r in report["cases"]] == ["fx-01", "fx-02"]
    experiment = json.loads((runs[0] / "experiment.json").read_text(encoding="utf-8"))
    assert (
        experiment["name"] == "lab48-test"
        and experiment["settings"]["chat_model"] == "ollama:lab48-dpo"
    )
    # judge out before each case, the model under test out after each answer
    assert client.events == [
        "unload slop-qwen3-4b-instruct",
        "unload lab48-dpo",
        "unload slop-qwen3-4b-instruct",
        "unload lab48-dpo",
    ]
    samples = _jsonl(runs[0] / "vram.jsonl")
    assert [(s["case_id"], s["when"]) for s in samples] == [
        ("fx-01", "before_case"),
        ("fx-01", "after_answer"),
        ("fx-02", "before_case"),
        ("fx-02", "after_answer"),
    ]
    assert all(not s["over_budget"] for s in samples)
    assert samples[1]["total_mb"] == 2900 and samples[2]["total_mb"] == 300


def test_an_unload_waits_until_ollama_has_let_the_model_go():
    evaluate = _script("lab48_eval")

    class SlowClient:
        """Lists the model for three more polls after the unload request, as Ollama does."""

        def __init__(self, polls: int) -> None:
            self.polls, self.asked = polls, 0

        def loaded(self):
            if self.asked and self.polls:
                self.polls -= 1
                return [{"name": "lab48-dpo:latest", "size_vram": 2 * 2**30}]
            return [] if self.asked else [{"name": "lab48-dpo:latest", "size_vram": 2 * 2**30}]

        def unload(self, tag):
            self.asked += 1

    slept: list[float] = []
    hook = evaluate.SwapHook(SlowClient(3), "lab48-dpo", "judge", 5000, sleep=slept.append)
    hook._unload("lab48-dpo")
    assert hook.waits == [0.75] and slept == [0.25] * 3 and hook.stuck == []

    stuck = evaluate.SwapHook(
        SlowClient(10**6), "lab48-dpo", "judge", 5000, wait_s=5.0, sleep=lambda s: None
    )
    client = stuck.client
    stuck._unload("lab48-dpo")
    assert stuck.stuck == ["lab48-dpo"] and client.asked == 3  # asked again every two seconds


def test_the_trainer_holds_out_whole_questions():
    dpo = _script("lab48_dpo")
    rows = [{"question_id": q, "n": i} for q in "abcdefghij" for i in range(2)]
    train, held = dpo.split_by_question(rows, 0.2, seed=0)
    assert len(held) == 4 and len(train) == 16
    assert not {r["question_id"] for r in train} & {r["question_id"] for r in held}
    assert dpo.split_by_question(rows, 0.0, seed=0) == (rows, [])
    assert len(dpo.split_by_question(rows, 0.01, seed=0)[1]) == 2  # at least one question


def test_the_warmup_is_five_percent_of_the_steps_and_at_least_one():
    dpo = _script("lab48_dpo")
    assert [dpo.warmup_steps(n) for n in (1, 22, 100, 250)] == [1, 1, 5, 12]
