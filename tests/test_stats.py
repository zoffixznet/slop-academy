"""Bootstrap statistics checked against distributions whose answers are known."""

import random

import pytest

from slop_academy.evals.stats import (
    Interval,
    bootstrap_mean,
    fmt_interval,
    paired_bootstrap,
    unpaired_bootstrap,
    verdict,
)


def test_bootstrap_of_a_constant_is_degenerate():
    ci = bootstrap_mean([1.0] * 20)
    assert ci == Interval(mean=1.0, lo=1.0, hi=1.0, n=20)
    assert bootstrap_mean([]) is None
    assert bootstrap_mean([0.4]) == Interval(mean=0.4, lo=0.4, hi=0.4, n=1)


def test_bootstrap_interval_covers_the_mean_and_is_seeded():
    rng = random.Random(1)
    values = [rng.random() for _ in range(60)]  # uniform(0, 1): mean 0.5, sd 0.289
    ci = bootstrap_mean(values, seed=3)
    assert ci.lo <= ci.mean <= ci.hi
    assert ci == bootstrap_mean(values, seed=3)
    assert ci != bootstrap_mean(values, seed=4)
    # The normal approximation for n=60 gives a half-width of about 1.96 * 0.289 / sqrt(60)
    # = 0.073; the bootstrap should land close to that.
    half = (ci.hi - ci.lo) / 2
    assert 0.05 < half < 0.1


def test_bootstrap_of_bernoulli_matches_the_binomial_interval():
    # 90 passes out of 120: Wilson/normal 95% interval is roughly [0.67, 0.82].
    values = [1.0] * 90 + [0.0] * 30
    ci = bootstrap_mean(values, resamples=4000, seed=0)
    assert ci.mean == pytest.approx(0.75)
    assert 0.66 < ci.lo < 0.70
    assert 0.80 < ci.hi < 0.84


def test_interval_narrows_with_more_cases():
    rng = random.Random(2)
    small = [rng.random() for _ in range(20)]
    large = small * 8  # same distribution, eight times the cases
    assert (bootstrap_mean(large).hi - bootstrap_mean(large).lo) < (
        bootstrap_mean(small).hi - bootstrap_mean(small).lo
    ) / 2


def test_paired_bootstrap_detects_a_consistent_shift_the_unpaired_one_misses():
    rng = random.Random(5)
    before = {f"c{i}": rng.random() for i in range(40)}
    # Every case gains 0.05: small next to the spread of the cases, but perfectly consistent.
    after = {k: v + 0.05 for k, v in before.items()}
    paired = paired_bootstrap(before, after)
    assert paired.mean == pytest.approx(0.05)
    assert paired.lo == pytest.approx(0.05) and paired.hi == pytest.approx(0.05)
    assert not paired.contains_zero()
    unpaired = unpaired_bootstrap(list(before.values()), list(after.values()))
    assert unpaired.mean == pytest.approx(0.05)
    assert unpaired.contains_zero()  # the case-to-case spread swamps the shift


def test_paired_bootstrap_uses_only_shared_cases_and_reports_no_difference_for_noise():
    rng = random.Random(8)
    before = {f"c{i}": rng.random() for i in range(50)}
    after = {k: min(1.0, max(0.0, v + rng.gauss(0, 0.1))) for k, v in before.items()}
    after["extra"] = 1.0  # not in `before`, must be ignored
    ci = paired_bootstrap(before, after)
    assert ci.n == 50
    assert ci.contains_zero()
    assert verdict(ci) == "no detectable difference"
    assert paired_bootstrap({"a": 1.0}, {"b": 1.0}) is None


def test_verdict_wording_and_direction():
    worse = Interval(mean=-0.2, lo=-0.3, hi=-0.1, n=10)
    assert verdict(worse) == "B worse by 0.20 [-0.30, -0.10]"
    assert verdict(worse, higher_is_better=False) == "B better by 0.20 [-0.30, -0.10]"
    assert verdict(worse, label="this run").startswith("this run worse")
    assert verdict(None) == "not comparable (no shared cases)"
    assert fmt_interval(0.7188, [0.56, 0.86]) == "0.72 [0.56, 0.86]"
    assert fmt_interval(0.5, None) == "0.50" and fmt_interval(None, None) == "-"


def test_cohen_kappa_against_known_values():
    from slop_academy.evals.stats import cohen_kappa

    # The textbook 2x2 table: 20 yes/yes, 5 yes/no, 10 no/yes, 15 no/no. Observed agreement
    # 0.70, chance agreement 0.50, kappa 0.40.
    a = ["yes"] * 25 + ["no"] * 25
    b = ["yes"] * 20 + ["no"] * 5 + ["yes"] * 10 + ["no"] * 15
    assert cohen_kappa(a, b) == pytest.approx(0.4)
    assert cohen_kappa([1, 0, 1, 0], [1, 0, 1, 0]) == 1.0
    assert cohen_kappa([1, 0, 1, 0], [0, 1, 0, 1]) == -1.0
    assert cohen_kappa([True] * 5, [True] * 5) == 1.0  # both constant: no information, not NaN
    assert cohen_kappa([], []) is None
    with pytest.raises(ValueError):
        cohen_kappa([1, 2], [1])


def test_kappa_bootstrap_resamples_cases_not_points():
    from slop_academy.evals.stats import kappa_bootstrap

    rng = random.Random(3)
    truth = {f"c{i}": [rng.random() < 0.6 for _ in range(3)] for i in range(40)}
    # A rater that flips one mark in five: real but imperfect agreement.
    noisy = {k: [x if rng.random() < 0.8 else not x for x in v] for k, v in truth.items()}
    ci = kappa_bootstrap(truth, noisy, seed=1)
    assert ci.n == 40
    assert ci.lo <= ci.mean <= ci.hi
    assert 0.3 < ci.mean < 0.9 and not ci.contains_zero()
    assert ci == kappa_bootstrap(truth, noisy, seed=1)
    # A rater that ignores the item: kappa near zero, interval straddling it.
    coin = {k: [rng.random() < 0.5 for _ in v] for k, v in truth.items()}
    assert kappa_bootstrap(truth, coin, seed=1).contains_zero()
    # Eight times the cases: a narrower bracket.
    more = {f"{k}-{j}": v for j in range(8) for k, v in truth.items()}
    more_noisy = {f"{k}-{j}": v for j in range(8) for k, v in noisy.items()}
    wide, narrow = kappa_bootstrap(truth, noisy), kappa_bootstrap(more, more_noisy)
    assert (narrow.hi - narrow.lo) < (wide.hi - wide.lo) / 2
    assert kappa_bootstrap({"a": [True]}, {"b": [True]}) is None
    with pytest.raises(ValueError):
        kappa_bootstrap({"a": [True, False]}, {"a": [True]})
