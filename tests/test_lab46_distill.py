"""The ladder, the split, the training rows and the statistics behind a fine-tuned grader
(lab 46), with the fixture bank and the fake structured chat; nothing here needs a model."""

from __future__ import annotations

import json

import pytest

from slop_academy.evals.stats import Interval
from slop_academy.schemas import Grade
from slop_academy.screener import distill as d
from slop_academy.screener.bank import REFERENCE_SOURCE, load_bank
from slop_academy.screener.graph import grade_answer, grade_messages
from slop_academy.screener.session import run_scripted, session_options
from test_question_bank import _fixture_bank
from test_screener import DocGroundedChat

# --- the ladder -------------------------------------------------------------------------------


def test_half_answer_cuts_at_a_sentence_boundary():
    four = "First sentence. Second one! Third one? Fourth."
    assert d.half_answer(four) == "First sentence. Second one!"
    assert d.half_answer("One. Two. Three.") == "One. Two."
    assert d.half_answer("a single sentence of eight words here now") == "a single sentence of"
    assert d.half_answer("one") == "one"


def test_the_ladder_is_deterministic_and_never_the_question_s_own_answer(tmp_path):
    bank = load_bank(_fixture_bank(tmp_path))
    q = bank.get("rag-technical-01")
    rungs = d.ladder(q, bank)
    assert list(rungs) == list(d.RUNGS)
    assert rungs == d.ladder(q, bank)
    assert rungs["strong"] == "Run both searches and fuse their rankings with RRF."
    assert rungs["half"] == "Run both searches and"
    # The other rag question's answer: same topic and style, a different question.
    assert rungs["neighbour"] == bank.get("rag-technical-02").model_answer
    assert rungs["weak"] == d.WEAK_ANSWER and rungs["empty"] == ""
    # A topic with one question borrows from another topic rather than itself.
    lone = bank.get("langgraph-debugging-01")
    assert d.ladder(lone, bank)["neighbour"] != lone.model_answer


def test_the_split_holds_out_whole_questions_spread_over_topics(tmp_path):
    bank = load_bank(_fixture_bank(tmp_path))
    held = d.split_heldout(bank, per_topic=1, seed=0)
    assert len(held) == 2 and held == sorted(held)
    assert {bank.get(i).topic for i in held} == {"rag", "langgraph"}
    assert held == d.split_heldout(bank, per_topic=1, seed=0)
    assert len(d.split_heldout(bank, per_topic=5)) == len(bank.questions)
    assert d.read_ids("# held out\nrag-technical-01\n\nrag-technical-02\n") == [
        "rag-technical-01",
        "rag-technical-02",
    ]


# --- turns and training rows ------------------------------------------------------------------


def test_bank_turns_are_grounded_like_a_bank_session(runtime, tmp_path):
    bank = load_bank(_fixture_bank(tmp_path))
    (turn,) = d.bank_turns(runtime, bank, ["rag-technical-01"])
    assert (turn.question_id, turn.topic, turn.style, turn.difficulty) == (
        "rag-technical-01",
        "rag",
        "technical",
        "basic",
    )
    assert len(turn.question.rubric) == 3
    assert turn.retrieved[-1].chunk.source == REFERENCE_SOURCE
    assert set(turn.answers) == set(d.RUNGS)
    assert d.Turn.from_dict(json.loads(json.dumps(turn.to_dict()))) == turn


def test_a_training_row_is_the_grader_s_prompt_and_its_tidied_grade(runtime, tmp_path):
    bank = load_bank(_fixture_bank(tmp_path))
    (turn,) = d.bank_turns(runtime, bank, ["rag-technical-01"])
    chat = DocGroundedChat(score=3)
    answer = "Run both searches, mail me at jane.doe@example.com for the fusion code."
    outcome = grade_answer(
        chat,
        turn.question,
        turn.retrieved,
        answer,
        topic=turn.topic,
        style=turn.style,
        difficulty=turn.difficulty,
    )
    row = d.training_row(turn, "strong", outcome.clean_answer, outcome.grade, heldout=False)
    # The prompt is what the grader was sent: redacted answer included.
    sent = [m.content for m in chat.seen[0]]
    assert [m["content"] for m in row["prompt"]] == sent
    assert [m["role"] for m in row["prompt"]] == ["system", "user"]
    assert "jane.doe@example.com" not in row["prompt"][1]["content"]
    assert row["completion"] == [{"role": "assistant", "content": d.grade_json(outcome.grade)}]
    assert Grade.model_validate_json(row["completion"][0]["content"]) == outcome.grade
    assert row["chat_template_kwargs"] == {"enable_thinking": False}
    assert (row["question_id"], row["rung"], row["score"], row["heldout"]) == (
        "rag-technical-01",
        "strong",
        3,
        False,
    )
    # Keys come out in the order Ollama's constrained decoding forces, not the declared one.
    assert list(json.loads(row["completion"][0]["content"])) == [
        "covered",
        "feedback",
        "missed",
        "model_answer",
        "score",
        "summary",
        "citations",
        "follow_up",
    ]
    assert d.score_counts([row, {"score": 3}, {"score": 0}]) == {0: 1, 1: 0, 2: 0, 3: 2, 4: 0, 5: 0}


def test_session_turns_are_keyed_by_the_bank_question_they_asked(runtime, tmp_path):
    bank_path = _fixture_bank(tmp_path)
    runtime.settings.question_bank = bank_path
    opts = session_options(["rag"], ["technical"], "basic", "bank", bank_path)
    summary = run_scripted(
        runtime, ["dense plus sparse, fused"], 1, model=DocGroundedChat(score=4), options=opts
    )
    bank = load_bank(bank_path)
    (turn,) = d.session_turns(runtime.settings, [summary.session_id], bank)
    assert turn.question_id == "rag-technical-01"
    assert turn.answers == {"typed": "dense plus sparse, fused"}
    assert turn.recorded_score == 4
    assert turn.retrieved[-1].chunk.source == REFERENCE_SOURCE
    # The prompt rebuilt from the turn is the one the session's grader saw.
    system, _user = grade_messages(
        turn.question,
        turn.retrieved,
        "x",
        topic=turn.topic,
        style=turn.style,
        difficulty=turn.difficulty,
    )
    assert "1. runs a dense and a sparse search" in system.content


# --- statistics -------------------------------------------------------------------------------


def test_agreement_statistics_on_hand_values():
    assert d.exact_agreement([(1, 1), (1, 2)]) == 0.5
    assert d.within_one([(1, 1), (1, 2), (0, 5)]) == pytest.approx(2 / 3)
    assert d.mean_abs_error([(0, 5), (5, 5)]) == 2.5
    assert d.exact_agreement([]) is None
    # The textbook 2x2 table whose plain and weighted kappa are both 0.40.
    table = [(0, 0)] * 20 + [(0, 1)] * 5 + [(1, 0)] * 10 + [(1, 1)] * 15
    assert d.weighted_kappa(table) == pytest.approx(0.4)
    assert d.weighted_kappa([(5, 5)] * 3) == 1.0  # nothing varies, nothing disagrees
    assert d.weighted_kappa([(5, 5)]) is None
    # Quadratic weights: a one-point miss costs a 25th of a five-point miss.
    near = [(0, 0), (5, 5)] * 10 + [(4, 5)]
    far = [(0, 0), (5, 5)] * 10 + [(0, 5)]
    assert d.weighted_kappa(near) > d.weighted_kappa(far)
    assert d.covered_agreement([1, 2], [1, 3], 4) == 0.5
    assert d.covered_agreement([], [], 0) == 1.0


def test_ladder_violations_count_the_pairs_with_a_known_order():
    assert d.ladder_violations({"strong": 5, "half": 3, "neighbour": 1, "weak": 0, "empty": 0}) == (
        0,
        9,
    )
    # The neighbour's answer and the dodge above the half answer are violations; the dodge
    # level with the strong answer, and above the neighbour, is not.
    assert d.ladder_violations({"strong": 5, "half": 3, "neighbour": 4, "weak": 5, "empty": 0}) == (
        2,
        9,
    )
    assert d.ladder_violations({"strong": 5, "typed": 2}) == (0, 0)


def test_the_cluster_bootstrap_resamples_questions_not_grades():
    clusters = {"a": [1.0, 1.0, 1.0], "b": [0.0, 0.0, 0.0]}
    mean = lambda v: sum(v) / len(v)  # noqa: E731
    got = d.cluster_bootstrap(clusters, mean, resamples=500, seed=1)
    assert got == Interval(mean=0.5, lo=0.0, hi=1.0, n=2)
    assert d.cluster_bootstrap({"a": [2.0]}, mean) == Interval(mean=2.0, lo=2.0, hi=2.0, n=1)
    assert d.cluster_bootstrap({}, mean) is None
    assert d.cluster_bootstrap({"a": []}, lambda v: None) is None


def _row(grader, qid, rung, repeat, score, covered=(1,), calls=1, dropped=0, latency=1.0):
    return {
        "grader": grader,
        "question_id": qid,
        "rung": rung,
        "repeat": repeat,
        "score": score,
        "covered": list(covered),
        "llm_calls": calls,
        "dropped_citations": dropped,
        "latency_s": latency,
    }


def test_grader_reports_compare_each_grader_with_the_reference():
    rows = []
    for rep in (1, 2):  # the reference agrees with itself on everything
        rows += [
            _row("T", "q1", "strong", rep, 5),
            _row("T", "q1", "empty", rep, 0),
            _row("T", "q2", "strong", rep, 4),
            _row("T", "q2", "empty", rep, 0),
        ]
    # The student matches on q1, is a point high on q2's strong answer in repeat 1, and in
    # repeat 2 scores q2's empty answer above its strong one.
    rows += [
        _row("S", "q1", "strong", 1, 5, calls=2),
        _row("S", "q1", "empty", 1, 0),
        _row("S", "q2", "strong", 1, 5, covered=(1, 2)),
        _row("S", "q2", "empty", 1, 0),
        _row("S", "q1", "strong", 2, 5),
        _row("S", "q1", "empty", 2, 0),
        _row("S", "q2", "strong", 2, 4),
        _row("S", "q2", "empty", 2, 5, dropped=1),
    ]
    sizes = {"q1": 2, "q2": 2}
    teacher = d.grader_report(rows, "T", "T", sizes, resamples=200)
    student = d.grader_report(rows, "S", "T", sizes, resamples=200)
    assert (teacher.questions, teacher.items, teacher.grades) == (2, 4, 8)
    assert teacher.exact.mean == 1.0 and teacher.retest_exact.mean == 1.0
    assert teacher.retest_sd == 0.0
    # 16 pairs: q1 all agree (8), q2 strong off by one twice and right twice, q2 empty right
    # twice and off by five twice.
    assert student.exact.mean == pytest.approx(12 / 16)
    assert student.within_one.mean == pytest.approx(14 / 16)
    assert student.abs_error.mean == pytest.approx((2 * 1 + 2 * 5) / 16)
    assert student.abs_error_by_question == {"q1": 0.0, "q2": pytest.approx(12 / 8)}
    # q2's strong answer marked point 2 covered where the reference did not, in repeat 1.
    assert student.covered.mean == pytest.approx(1 - (2 * 0.5) / 16)
    # One of four (question, repeat) ladders has the empty answer above the strong one.
    assert student.violations.mean == 0.25
    assert student.retest_exact.mean == 0.5 and student.retest_sd > 0
    assert student.llm_calls == 1.125 and student.dropped_citations == 0.125
    assert student.scores_by_rung == {"strong": 4.75, "empty": 1.25}
    assert student.exact.lo <= student.exact.mean <= student.exact.hi
    table = d.report_table([teacher, student], "T")
    assert "| `T` | `S` |" in table and "exact agreement with `T`" in table
    assert "| 2 / 4 / 8 | 2 / 4 / 8 |" in table
    assert "| strong | 4.50 | 4.75 |" in d.rung_table([teacher, student])
    assert "| half | - | - |" in d.rung_table([teacher, student])


def _turn(qid: str, topic: str, rungs=("strong", "empty")) -> d.Turn:
    from slop_academy.schemas import Question

    q = Question(topic=topic, style="technical", prompt=f"{qid}?", rubric=[])
    return d.Turn(qid, topic, "technical", "basic", q, [], dict.fromkeys(rungs, "x"))


def test_the_training_order_rotates_over_topics_and_finishes_started_questions():
    turns = [
        _turn("adk-1", "adk"),
        _turn("adk-2", "adk"),
        _turn("adk-3", "adk"),
        _turn("rag-1", "rag"),
        _turn("rag-2", "rag"),
        _turn("vram-1", "vram"),
    ]
    order = [t.question_id for t, _ in d.training_order(turns, set(), set())]
    assert order[::2] == ["adk-1", "rag-1", "vram-1", "adk-2", "rag-2", "adk-3"]
    assert order[1::2] == order[::2]  # both rungs of a question stay together
    # adk already has two questions in the set, one of them half done: that one first, then
    # the topics with nothing, then adk's third.
    done = {("adk-1", "strong"), ("adk-1", "empty"), ("adk-2", "strong")}
    order = [t.question_id for t, _ in d.training_order(turns, set(), done)]
    assert order == [
        "adk-2",
        "rag-1",
        "rag-1",
        "vram-1",
        "vram-1",
        "rag-2",
        "rag-2",
        "adk-3",
        "adk-3",
    ]


def test_constrained_key_order_is_required_then_optional_each_alphabetical():
    schema = {
        "properties": {"zeta": {}, "alpha": {}, "mid": {}, "beta": {}},
        "required": ["zeta", "mid"],
    }
    assert d.constrained_key_order(schema) == ["mid", "zeta", "alpha", "beta"]
    assert d.constrained_key_order({}) == []


def test_reorder_completion_rewrites_nested_citations_and_keeps_the_grade():
    grade = Grade(
        score=4,
        summary="Mostly there.",
        covered=[1, 2],
        missed=[3],
        feedback="Names the cause, not the check.",
        model_answer="An answer.",
        citations=[{"quote": "a span", "chunk_id": "abc123"}],
        follow_up=None,
    )
    declared = json.dumps(grade.model_dump())
    assert next(iter(json.loads(declared))) == "score"
    rewritten = d.reorder_completion(declared)
    assert list(json.loads(rewritten))[:5] == [
        "covered",
        "feedback",
        "missed",
        "model_answer",
        "score",
    ]
    assert list(json.loads(rewritten)["citations"][0]) == ["chunk_id", "quote"]
    assert Grade.model_validate_json(rewritten) == grade
    assert d.reorder_completion(rewritten) == rewritten
