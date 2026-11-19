"""The offline parts of scripts/lab65_tokens.py: samples, template rendering, report pairing,
the sweep table, the classifier's scoring and the calibration report."""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

import pytest

from slop_academy.ollama_api import Generation, TokenLogprob

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("lab65_tokens", ROOT / "scripts/lab65_tokens.py")
lab65 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lab65)


def tok(text: str, p: float = 1.0, *top: TokenLogprob) -> TokenLogprob:
    return TokenLogprob(token=text, logprob=math.log(p), top=tuple(top))


def test_prose_of_keeps_paragraphs_and_drops_code_tables_and_headings():
    page = (
        "# Title\n\nFirst paragraph.\n\n```py\nx = 1\n```\n| a | b |\n|---|---|\n\n- a list item\n"
    )
    assert lab65.prose_of(page) == "First paragraph.\n\n- a list item"


def test_code_of_starts_at_the_first_definition():
    src = '"""Docstring."""\n\nimport os\n\n\n@dataclass\nclass A:\n    pass\n'
    assert lab65.code_of(src).startswith("@dataclass")
    assert lab65.code_of("x = 1\n") == "x = 1\n"


def test_cut_ends_at_a_line_break():
    text = "a" * 1500 + "\n" + "b" * 1000
    assert lab65._cut(text) == "a" * 1500
    assert lab65._cut("short") == "short"


def test_spread_takes_evenly_spaced_items():
    assert lab65._spread(list(range(10)), 5) == [0, 2, 4, 6, 8]
    assert lab65._spread([1, 2], 5) == [1, 2]


def test_answer_json_is_the_answer_schema():
    case = {
        "answer": "x",
        "quotes": [{"chunk_id": "c1", "quote": "q", "where": "w"}],
        "status": "answered",
    }
    assert json.loads(lab65.answer_json(case)) == {
        "answer": "x",
        "citations": [{"chunk_id": "c1", "quote": "q"}],
        "refused": False,
    }


def test_the_samples_cover_every_kind(tmp_path):
    cases = [
        {"id": f"c{i}", "answer": f"answer {i}", "quotes": [], "status": "answered", "summary": {}}
        for i in range(15)
    ]
    run = tmp_path / "runs" / "20260101-000000-chain-golden"
    run.mkdir(parents=True)
    (run / "report.json").write_text(json.dumps({"cases": cases, "summary": {"hit@5": 0.5}}))
    samples = lab65.collect_samples(run / "report.json")
    kinds = {s["kind"] for s in samples}
    assert {"prose", "code", "json", "json-compact", "answer-json", "json-numbers"} <= kinds
    assert {"non-english-latin", "non-english-cyrillic", "non-english-cjk"} <= kinds
    assert sum(s["kind"] == "prose" for s in samples) == lab65.PER_KIND
    assert all(len(s["text"]) <= lab65.SAMPLE_CHARS for s in samples if s["kind"] == "code")


def test_rule_tokens():
    assert lab65.rule_tokens(4.0) == 8192
    assert lab65.rule_tokens(2.0) == 16384


def test_render_template_uses_a_plain_tojson_and_the_generation_prompt():
    template = (
        "{% for m in messages %}<{{ m.role }}>{{ m.content }}\n{% endfor %}"
        "{% if tools %}{{ tools[0] | tojson }}{% endif %}"
        "{% if add_generation_prompt %}<assistant>{% endif %}"
    )
    out = lab65.render_template(
        template, [{"role": "user", "content": "hi"}], tools=[{"name": "a<b"}]
    )
    # Jinja's own tojson would write \u003c for "<"
    assert out == '<user>hi\n{"name": "a<b"}<assistant>'
    assert lab65.render_template(template, [], add_generation_prompt=False) == ""


class FakeEncoding:
    def __init__(self, tokens, offsets):
        self.tokens, self.offsets, self.ids = tokens, offsets, list(range(len(tokens)))


class FakeTokenizer:
    """Splits on spaces and keeps <...> markers as one token, with character offsets."""

    def encode(self, text, add_special_tokens=False):
        import re

        tokens, offsets = [], []
        for m in re.finditer(r"<[^>]+>|\S+|\s", text):
            tokens.append(m.group())
            offsets.append((m.start(), m.end()))
        return FakeEncoding(tokens, offsets)


def test_scaffold_pieces_are_the_tokens_outside_the_contents():
    rendered = "<s>sys\nYou are terse.<e>\n<s>user\nHi there<e>\n<s>assistant\n"
    pieces = lab65.scaffold_pieces(FakeTokenizer(), rendered, ["You are terse.", "Hi there"])
    assert "You" not in pieces and "there" not in pieces
    assert pieces.count("<s>") == 3 and "assistant" in pieces


def report(cases):
    return {"cases": cases, "dataset": "golden"}


def row(cid, answer, **assertions):
    return {
        "id": cid,
        "answer": answer,
        "status": "answered",
        "assertions": assertions,
        "latency_s": 1.0,
        "output_tokens": 10,
    }


def test_distinct_answers_pairs_by_case_id_and_counts_flips():
    a = report([row("1", "x", schema_valid=True), row("2", "y", schema_valid=True), row("3", "z")])
    b = report([row("2", "y", schema_valid=False), row("1", "x2", schema_valid=True)])
    d = lab65.distinct_answers(a, b)
    assert d["cases"] == 2 and d["answers_differ"] == 1
    assert d["flips"]["schema_valid"] == 1 and d["flips"]["refusal_correct"] == 0


def test_twin_means_average_over_the_runs_that_have_a_value():
    a = report([row("1", "x", citations_valid=True), row("2", "y", citations_valid=None)])
    b = report([row("1", "x", citations_valid=False), row("2", "y", citations_valid=True)])
    assert lab65.twin_means([a, b], "citations_valid") == {"1": 0.5, "2": 1.0}
    assert lab65.twin_means([a, b], "latency_s") == {"1": 1.0, "2": 1.0}


def test_sweep_table_from_named_runs():
    def run(name, answers, valid):
        cases = [
            row(str(i), ans, schema_valid=v)
            for i, (ans, v) in enumerate(zip(answers, valid, strict=True))
        ]
        return {"run": name, "report": report(cases)}

    runs = {
        "lab65-t01-a": run("r1", "abc", [True] * 3),
        "lab65-t01-b": run("r2", "abd", [True] * 3),
        "lab65-t15-a": run("r3", "xyz", [True, False, False]),
        "lab65-t15-b": run("r4", "xyw", [True, True, False]),
    }
    t = lab65.sweep_table(runs)
    assert t["arms"]["t01"]["answers_differ"] == 1
    assert t["arms"]["t15"]["flips"]["schema_valid"] == 1
    assert t["arms"]["t01"]["schema_valid"][0] == 1.0
    mean = t["paired"]["t01 -> t15"]["schema_valid"][0]
    assert mean == pytest.approx((0 - 0.5 - 1.0) / 3)
    assert t["vs_t01_a"]["lab65-t15-b"] == 3


def test_score_record_reads_the_label_from_the_first_word():
    gen = Generation(
        text="No",
        prompt_tokens=100,
        output_tokens=2,
        done_reason="stop",
        logprobs=(
            tok("\n", 0.9),
            tok("No", 0.9, tok("No", 0.9), tok("Yes", 0.08), tok("no", 0.01)),
        ),
    )
    r = lab65.score_record(gen)
    assert r["position"] == 1 and r["decision"] == "refuse"
    assert r["p_refuse"] == pytest.approx(0.91 / 0.99)
    assert r["log_odds_answer"] == pytest.approx(math.log(0.08 / 0.91))
    empty = Generation(text="", prompt_tokens=1, output_tokens=0, done_reason="stop")
    assert lab65.score_record(empty) == {"position": None, "found": False, "decision": None}


def test_refused_position_finds_the_value_token():
    toks = [tok('{"'), tok("answer"), tok('":"hi","citations":[],"'), tok("ref"), tok("used")]
    toks += [tok('":'), tok(" false", 0.7), tok("}")]
    assert lab65.refused_position(toks) == 6
    assert lab65.refused_position([tok('{"refused": '), tok("true"), tok("}")]) == 1
    assert lab65.refused_position([tok('{"answer": "x"}')]) is None


def test_calibration_report_on_hand_made_rows():
    rows = [
        {"id": "a", "should_refuse": True, "p_refuse": 0.9, "log_odds_answer": math.log(1 / 9)},
        {"id": "b", "should_refuse": False, "p_refuse": 0.2, "log_odds_answer": math.log(4)},
        {"id": "c", "should_refuse": False, "p_refuse": 0.6, "log_odds_answer": math.log(4 / 6)},
        {"id": "d", "should_refuse": True, "p_refuse": None},
    ]
    r = lab65.calibration_report(rows, {"a": False, "b": True, "c": True})
    assert r["no_label_in_top"] == ["d"]
    assert r["accuracy"][0] == pytest.approx(2 / 3)
    assert r["accuracy_should_refuse"][0] == 1.0 and r["accuracy_should_answer"][0] == 0.5
    assert r["mean_confidence"] == pytest.approx((0.9 + 0.8 + 0.6) / 3)
    e = r["engine_vs_classifier"]
    assert e["engine_wrong_classifier_right"] == 1 and e["engine_right_classifier_wrong"] == 1
    assert sum(n for _, _, n, _, _ in r["table_10"]) == 3
    assert r["selective"][0] == [0.5, 3, pytest.approx(2 / 3)]


def test_first_divergence_and_logprob_drift():
    a = [tok("{", 0.9), tok('"', 0.8), tok("answer", 0.5)]
    b = [tok("{", 0.9), tok('"', 0.7), tok("refused", 0.4)]
    assert lab65.first_divergence(a, b) == 2
    assert lab65.logprob_drift(a, b) == pytest.approx(abs(math.log(0.8) - math.log(0.7)))
    assert lab65.first_divergence(a, a[:2]) is None
    assert lab65.logprob_drift(a, a) == 0.0
    same = lab65.compare_replies(
        Generation("x", 1, 3, "stop", tuple(a)), Generation("x", 1, 3, "stop", tuple(a))
    )
    assert same == {
        "same_text": True,
        "first_divergence": None,
        "tokens": [3, 3],
        "logprob_drift": 0.0,
    }


def test_temperature_scaling_reads_either_kind_of_log_odds():
    # Ids chosen so both halves of the fixed split have cases.
    ids = [f"case-{i}" for i in range(12)]
    assert {lab65._half(i) for i in ids} == {0, 1}
    classifier, stretch = [], []
    for n, case_id in enumerate(ids):
        refuse = n % 3 == 0
        z = 6.0 if refuse else -6.0  # log-odds of refusing, too sure on a few
        if n in (1, 4):
            z = 6.0
        p = 1 / (1 + math.exp(-z))
        classifier.append(
            {"id": case_id, "should_refuse": refuse, "p_refuse": p, "log_odds_answer": -z}
        )
        stretch.append(
            {"id": case_id, "should_refuse": refuse, "p_refuse": p, "log_odds_refuse_true": z}
        )
    a = lab65.calibration_report(classifier)["temperature_scaling"]
    b = lab65.calibration_report(stretch)["temperature_scaling"]
    assert a == b
    assert a["temperature"] > 1  # wrong at 0.998 on two cases: soften
