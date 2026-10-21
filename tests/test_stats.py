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
