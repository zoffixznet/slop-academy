"""Label decisions from logprobs and their calibration (evals/calibration.py)."""

from __future__ import annotations

import math

import pytest

from slop_academy.evals.calibration import (
    brier_score,
    ece_interval,
    expected_calibration_error,
    fit_temperature,
    label_position,
    label_scores,
    normalise_label,
    reliability_table,
    scale,
)
from slop_academy.ollama_api import TokenLogprob

LABELS = {"answer": ["yes"], "refuse": ["no"]}


def tok(text: str, p: float, *top: TokenLogprob) -> TokenLogprob:
    return TokenLogprob(token=text, logprob=math.log(p), top=tuple(top))


def alt(text: str, p: float) -> TokenLogprob:
    return tok(text, p)


@pytest.mark.parametrize(
    ("text", "expected"),
    [("Yes", "yes"), (" yes", "yes"), ("YES", "yes"), ("**No", "no"), ("No.", "no"), ("\n", "")],
)
def test_normalise_label(text, expected):
    assert normalise_label(text) == expected


def test_variants_of_a_label_add_up_and_normalise_over_the_labels():
    position = tok(
        "Yes",
        0.6,
        alt("Yes", 0.6),
        alt("yes", 0.1),
        alt(" Yes", 0.05),
        alt("No", 0.15),
        alt("Maybe", 0.1),
    )
    s = label_scores(position, LABELS)
    assert s.mass["answer"] == pytest.approx(0.75)
    assert s.mass["refuse"] == pytest.approx(0.15)
    assert s.covered == pytest.approx(0.9)
    assert s.probs["answer"] == pytest.approx(0.75 / 0.9)
    assert s.decision == "answer" and s.emitted == "answer"
    assert s.confidence == pytest.approx(0.75 / 0.9)
    assert s.floor == pytest.approx(0.05)
    assert s.log_odds("answer", "refuse") == pytest.approx(math.log(0.75 / 0.15))


def test_a_label_missing_from_the_alternatives_is_bounded_by_the_least_likely_one():
    position = tok("No", 0.97, alt("No", 0.97), alt("no", 0.02), alt("The", 0.001))
    s = label_scores(position, LABELS)
    assert s.mass["answer"] == 0.0
    assert s.probs == {"answer": 0.0, "refuse": 1.0}
    assert s.confidence == 1.0
    # finite: the missing label counts as the 20th alternative's probability at most
    assert s.log_odds("answer", "refuse") == pytest.approx(math.log(0.001 / 0.99))


def test_the_model_answering_with_something_else():
    position = tok("I", 0.8, alt("I", 0.8), alt("The", 0.15), alt("Based", 0.05))
    s = label_scores(position, LABELS)
    assert not s.found and s.decision is None and s.confidence is None
    assert s.emitted is None and s.probs == {}
    with pytest.raises(ValueError):
        s.log_odds("answer", "refuse")


def test_another_word_emitted_while_a_label_is_among_the_alternatives():
    position = tok("Based", 0.5, alt("Based", 0.5), alt("No", 0.3), alt("Yes", 0.1))
    s = label_scores(position, LABELS)
    assert s.emitted is None and s.decision == "refuse"
    assert s.probs["refuse"] == pytest.approx(0.75)


def test_without_alternatives_the_sampled_token_alone_counts():
    s = label_scores(tok(" yes", 0.9), LABELS)
    assert s.mass == {"answer": pytest.approx(0.9), "refuse": 0.0}
    assert s.decision == "answer"


def test_a_sampled_token_left_out_of_its_alternatives_still_counts():
    position = tok("no", 0.04, alt("Yes", 0.9), alt("No", 0.05))
    s = label_scores(position, LABELS)
    assert s.mass["refuse"] == pytest.approx(0.09)


def test_bad_label_sets_are_refused():
    with pytest.raises(ValueError):
        label_scores(tok("Yes", 0.9), {})
    with pytest.raises(ValueError, match="both"):
        label_scores(tok("Yes", 0.9), {"answer": ["yes"], "refuse": ["Yes"]})


def test_label_position_skips_leading_filler():
    seq = [tok("\n", 0.9), tok("**", 0.8), tok("Yes", 0.7)]
    assert label_position(seq) == 2
    assert label_position(seq, skip=1) is None
    assert label_position([]) is None
    assert label_position([tok("No", 0.9)]) == 0


def test_a_calibrated_confidence_has_zero_error():
    conf = [0.8] * 10 + [0.3] * 10
    hits = [1] * 8 + [0] * 2 + [1] * 3 + [0] * 7
    assert expected_calibration_error(conf, hits) == pytest.approx(0.0)


def test_right_ninety_percent_of_the_time_at_099_is_overconfident():
    conf = [0.99] * 100
    hits = [1] * 90 + [0] * 10
    assert expected_calibration_error(conf, hits) == pytest.approx(0.09)
    assert expected_calibration_error(conf, hits, bins=5) == pytest.approx(0.09)


def test_reliability_table_lists_every_bin_and_puts_one_in_the_last():
    table = reliability_table([0.0, 0.05, 0.55, 1.0, 1.0], [0, 1, 1, 1, 0], bins=10)
    assert len(table) == 10
    assert [b.count for b in table] == [2, 0, 0, 0, 0, 1, 0, 0, 0, 2]
    assert table[0].confidence == pytest.approx(0.025) and table[0].accuracy == 0.5
    assert table[9].accuracy == 0.5 and table[9].gap == pytest.approx(-0.5)
    assert table[1].confidence is None and table[1].gap is None
    assert table[9].lo == 0.9 and table[9].hi == 1.0


def test_ece_weighs_each_bin_by_its_share_of_cases():
    # 0.95 bin: 4 cases, 2 right (gap 0.45); 0.55 bin: 1 case, right (gap 0.45 the other way)
    conf = [0.95] * 4 + [0.55]
    hits = [1, 1, 0, 0, 1]
    assert expected_calibration_error(conf, hits) == pytest.approx(0.45)


def test_ece_interval_brackets_the_point_and_is_reproducible():
    conf = [0.9, 0.8, 0.7, 0.95, 0.6, 0.85, 0.99, 0.75] * 5
    hits = [1, 1, 0, 1, 0, 1, 1, 1] * 5
    a = ece_interval(conf, hits, bins=5, resamples=300, seed=3)
    b = ece_interval(conf, hits, bins=5, resamples=300, seed=3)
    assert a == b
    assert a.lo <= a.mean <= a.hi and a.n == 40
    assert a.mean == pytest.approx(expected_calibration_error(conf, hits, bins=5))


def test_bad_inputs_are_refused():
    with pytest.raises(ValueError):
        expected_calibration_error([], [])
    with pytest.raises(ValueError):
        expected_calibration_error([0.5, 0.6], [1])
    with pytest.raises(ValueError):
        expected_calibration_error([1.2], [1])
    with pytest.raises(ValueError):
        reliability_table([0.5], [1], bins=0)


def test_brier_score():
    assert brier_score([0.5, 0.5], [1, 0]) == pytest.approx(0.25)
    assert brier_score([1.0, 0.0], [1, 0]) == 0.0
    assert brier_score([0.9], [0]) == pytest.approx(0.81)


def test_scale_and_fit_temperature_recover_an_overconfident_model():
    # True probability sigmoid(z / 4), reported log-odds z: the model is four times too sure.
    import numpy as np

    rng = np.random.default_rng(0)
    z = rng.normal(0, 6, size=4000)
    y = rng.random(4000) < 1 / (1 + np.exp(-z / 4))
    t = fit_temperature(z.tolist(), y.tolist())
    assert 3.4 < t < 4.7
    assert scale([0.0, 4.0], 4.0) == pytest.approx([0.5, 1 / (1 + math.exp(-1))])
    with pytest.raises(ValueError):
        scale([1.0], 0)
    with pytest.raises(ValueError):
        fit_temperature([], [])
