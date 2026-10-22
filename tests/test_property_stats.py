"""Property tests for the bootstrap intervals: well-formed, reproducible under a seed,
equivariant under shifts and sign flips, and close to nominal coverage on distributions whose
mean is known."""

from __future__ import annotations

import numpy as np
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from slop_academy.evals.stats import bootstrap_mean, paired_bootstrap, unpaired_bootstrap

SETTINGS = settings(
    max_examples=150, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture]
)
EPS = 1e-9

score = st.floats(-1e3, 1e3, allow_nan=False, allow_infinity=False)
scores = st.lists(score, min_size=1, max_size=60)
binary = st.lists(st.sampled_from([0.0, 1.0]), min_size=1, max_size=60)
seeds = st.integers(0, 2**32 - 1)
resamples = st.integers(1, 400)


@SETTINGS
@given(values=st.one_of(scores, binary), seed=seeds, n_boot=resamples)
def test_interval_is_well_formed(values, seed, n_boot):
    iv = bootstrap_mean(values, resamples=n_boot, seed=seed)
    assert iv is not None and iv.n == len(values)
    assert iv.lo <= iv.mean <= iv.hi
    assert abs(iv.mean - float(np.mean(values))) <= EPS * max(1.0, abs(iv.mean))
    # A resampled mean cannot leave the range of the data.
    span = max(values) - min(values)
    tol = EPS * max(1.0, abs(max(values)), abs(min(values)), span)
    assert min(values) - tol <= iv.lo and iv.hi <= max(values) + tol


@SETTINGS
@given(values=scores, seed=seeds, n_boot=resamples)
def test_same_seed_same_interval(values, seed, n_boot):
    assert bootstrap_mean(values, n_boot, seed) == bootstrap_mean(list(values), n_boot, seed)


@SETTINGS
@given(value=score, n=st.integers(1, 40), seed=seeds)
def test_constant_data_has_a_zero_width_interval(value, n, seed):
    iv = bootstrap_mean([value] * n, seed=seed, resamples=200)
    assert iv.hi - iv.lo <= EPS * max(1.0, abs(value))


@SETTINGS
@given(values=scores, shift=st.floats(-100, 100), seed=seeds)
def test_shifting_the_data_shifts_the_interval(values, shift, seed):
    a = bootstrap_mean(values, resamples=300, seed=seed)
    b = bootstrap_mean([v + shift for v in values], resamples=300, seed=seed)
    tol = 1e-6 * max(1.0, *[abs(v) for v in values], abs(shift))
    assert abs(b.mean - (a.mean + shift)) <= tol
    assert abs(b.lo - (a.lo + shift)) <= tol
    assert abs(b.hi - (a.hi + shift)) <= tol


@SETTINGS
@given(
    data=st.dictionaries(
        st.from_regex(r"c[0-9]{1,3}", fullmatch=True), st.tuples(score, score), min_size=1
    ),
    seed=seeds,
)
def test_swapping_paired_runs_mirrors_the_interval(data, seed):
    before = {k: v[0] for k, v in data.items()}
    after = {k: v[1] for k, v in data.items()}
    ab = paired_bootstrap(before, after, resamples=300, seed=seed)
    ba = paired_bootstrap(after, before, resamples=300, seed=seed)
    tol = 1e-6 * max(1.0, *[abs(x) for pair in data.values() for x in pair])
    assert abs(ab.mean + ba.mean) <= tol
    assert abs(ab.lo + ba.hi) <= tol and abs(ab.hi + ba.lo) <= tol


@SETTINGS
@given(
    before=st.dictionaries(st.sampled_from("abcdefgh"), score),
    after=st.dictionaries(st.sampled_from("efghijkl"), score),
)
def test_paired_uses_only_shared_cases(before, after):
    shared = sorted(set(before) & set(after))
    iv = paired_bootstrap(before, after, resamples=100)
    if not shared:
        assert iv is None
    else:
        assert iv.n == len(shared)
        diffs = [after[k] - before[k] for k in shared]
        assert abs(iv.mean - float(np.mean(diffs))) <= 1e-9 * max(1.0, *map(abs, diffs))


@SETTINGS
@given(a=scores, b=scores, seed=seeds)
def test_unpaired_interval_is_well_formed(a, b, seed):
    iv = unpaired_bootstrap(a, b, resamples=200, seed=seed)
    assert iv.lo <= iv.mean <= iv.hi
    assert abs(iv.mean - (float(np.mean(b)) - float(np.mean(a)))) <= 1e-9 * max(
        1.0, *map(abs, a), *map(abs, b)
    )
    assert iv == unpaired_bootstrap(a, b, resamples=200, seed=seed)


@SETTINGS
@given(a=scores, b=scores, n_boot=st.integers(-2, 3), seed=seeds)
def test_every_interval_survives_few_or_no_resamples(a, b, n_boot, seed):
    # resamples=0 is the documented way to turn the bracket off: every function honours it.
    pairs = dict(enumerate(zip(a, b, strict=False)))
    for iv in (
        bootstrap_mean(a, resamples=n_boot, seed=seed),
        paired_bootstrap(
            {k: x for k, (x, _) in pairs.items()}, {k: y for k, (_, y) in pairs.items()}, n_boot
        ),
        unpaired_bootstrap(a, b, resamples=n_boot, seed=seed),
    ):
        assert iv.lo <= iv.mean <= iv.hi
        if n_boot <= 0:
            assert iv.lo == iv.mean == iv.hi


# --- coverage on known distributions ----------------------------------------------------------
# Not Hypothesis: a fixed-seed simulation, so the result is the same on every run. A 95%
# percentile-bootstrap interval should contain the true mean in roughly 95% of samples; at
# these sample sizes it runs a little under, so the floor leaves room for that and for the
# simulation's own noise (300 trials give a standard error of about 1.3 points).

TRIALS = 300


def _coverage(draw_sample, true_mean: float, seed: int) -> float:
    rng = np.random.default_rng(seed)
    hits = 0
    for trial in range(TRIALS):
        iv = bootstrap_mean(list(draw_sample(rng)), resamples=1000, seed=trial)
        hits += iv.lo <= true_mean <= iv.hi
    return hits / TRIALS


def test_coverage_on_pass_fail_scores():
    # 0/1 assertions with a 70% pass rate, 60 cases: a typical eval column.
    cov = _coverage(lambda rng: (rng.random(60) < 0.7).astype(float), 0.7, seed=1)
    assert 0.89 <= cov <= 0.99


def test_coverage_on_judge_scores():
    # 0-1 judge scores from a Beta(2, 5) (mean 2/7), 40 cases.
    cov = _coverage(lambda rng: rng.beta(2, 5, 40), 2 / 7, seed=2)
    assert 0.89 <= cov <= 0.99


def test_coverage_on_paired_differences():
    # Per-case differences between two runs: normal noise around a true gain of 0.1.
    rng = np.random.default_rng(3)
    hits = 0
    for trial in range(TRIALS):
        base = rng.random(50)
        before = {f"c{i}": float(v) for i, v in enumerate(base)}
        after = {k: v + 0.1 + float(rng.normal(0, 0.2)) for k, v in before.items()}
        iv = paired_bootstrap(before, after, resamples=1000, seed=trial)
        hits += iv.lo <= 0.1 <= iv.hi
    assert 0.89 <= hits / TRIALS <= 0.99


def test_intervals_narrow_with_more_cases():
    rng = np.random.default_rng(4)
    widths = []
    for n in (20, 80, 320):
        iv = bootstrap_mean(list((rng.random(n) < 0.5).astype(float)), resamples=2000)
        widths.append(iv.hi - iv.lo)
    assert widths[0] > widths[1] > widths[2]
