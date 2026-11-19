"""Bootstrap confidence intervals for eval metrics.

Every aggregate in a report is a mean over cases, and a mean over 30 or 150 noisy cases is
itself noisy. The percentile bootstrap resamples the cases with replacement many times and
reports the 2.5th and 97.5th percentile of the resampled means as a 95% interval. It makes no
distributional assumption, which suits 0/1 assertions and 0-1 judge scores alike.

Two runs over the same case ids are compared with a paired bootstrap: resample the per-case
differences, not the two runs separately, so case difficulty cancels out. An interval on the
difference that contains zero means the runs are not distinguishable at this sample size.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

DEFAULT_RESAMPLES = 2000
DEFAULT_SEED = 0
CONFIDENCE = 0.95


@dataclass(frozen=True)
class Interval:
    mean: float
    lo: float
    hi: float
    n: int

    def contains_zero(self) -> bool:
        return self.lo <= 0.0 <= self.hi

    def as_list(self) -> list[float]:
        return [round(self.lo, 4), round(self.hi, 4)]

    def __str__(self) -> str:
        return f"{self.mean:.2f} [{self.lo:.2f}, {self.hi:.2f}]"


def _percentile_interval(
    samples: np.ndarray, means: np.ndarray, n: int, confidence: float
) -> Interval:
    tail = (1.0 - confidence) / 2.0 * 100.0
    lo, hi = np.percentile(means, [tail, 100.0 - tail])
    mean = float(samples.mean())
    # Floating error can put the point estimate a hair outside its own interval when every
    # resample agrees; clamp so the printed numbers never contradict each other.
    return Interval(mean=mean, lo=float(min(lo, mean)), hi=float(max(hi, mean)), n=n)


def bootstrap_mean(
    values: Sequence[float],
    resamples: int = DEFAULT_RESAMPLES,
    seed: int = DEFAULT_SEED,
    confidence: float = CONFIDENCE,
) -> Interval | None:
    """Mean of `values` with a percentile-bootstrap interval. None for no values."""
    if not values:
        return None
    samples = np.asarray(values, dtype=float)
    n = len(samples)
    if n == 1 or resamples <= 0:
        m = float(samples.mean())
        return Interval(mean=m, lo=m, hi=m, n=n)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(resamples, n))
    means = samples[idx].mean(axis=1)
    return _percentile_interval(samples, means, n, confidence)


def paired_bootstrap(
    before: Mapping[str, float],
    after: Mapping[str, float],
    resamples: int = DEFAULT_RESAMPLES,
    seed: int = DEFAULT_SEED,
    confidence: float = CONFIDENCE,
) -> Interval | None:
    """Interval on the mean of `after - before` over the case ids both runs have.

    None when fewer than one case is shared. A positive mean means `after` scored higher.
    """
    common = sorted(set(before) & set(after))
    if not common:
        return None
    diffs = [float(after[k]) - float(before[k]) for k in common]
    return bootstrap_mean(diffs, resamples=resamples, seed=seed, confidence=confidence)


def unpaired_bootstrap(
    a: Sequence[float],
    b: Sequence[float],
    resamples: int = DEFAULT_RESAMPLES,
    seed: int = DEFAULT_SEED,
    confidence: float = CONFIDENCE,
) -> Interval | None:
    """Interval on `mean(b) - mean(a)` when the two runs do not share case ids: each group is
    resampled on its own. Wider than the paired version for the same data."""
    if not a or not b:
        return None
    xa = np.asarray(a, dtype=float)
    xb = np.asarray(b, dtype=float)
    if resamples <= 0:  # no resampling: the bracket collapses to the point, as in bootstrap_mean
        point = float(xb.mean() - xa.mean())
        return Interval(mean=point, lo=point, hi=point, n=min(len(xa), len(xb)))
    rng = np.random.default_rng(seed)
    ma = xa[rng.integers(0, len(xa), size=(resamples, len(xa)))].mean(axis=1)
    mb = xb[rng.integers(0, len(xb), size=(resamples, len(xb)))].mean(axis=1)
    diffs = mb - ma
    point = float(xb.mean() - xa.mean())
    tail = (1.0 - confidence) / 2.0 * 100.0
    lo, hi = np.percentile(diffs, [tail, 100.0 - tail])
    return Interval(
        mean=point, lo=float(min(lo, point)), hi=float(max(hi, point)), n=min(len(xa), len(xb))
    )


@dataclass(frozen=True)
class Agreement:
    """Two raters' labels on the same items. `kappa` is None when chance agreement is 1 (both
    raters gave one and the same label to every item): there is nothing for chance correction
    to measure, so report `observed` instead."""

    kappa: float | None
    observed: float  # share of items both raters labelled alike
    expected: float  # share they would agree on by chance, from each rater's own label rates
    n: int


def _agreement_codes(a: np.ndarray, b: np.ndarray, k: int) -> Agreement:
    n = len(a)
    observed = float(np.mean(a == b))
    pa = np.bincount(a, minlength=k) / n
    pb = np.bincount(b, minlength=k) / n
    expected = float(np.dot(pa, pb))
    if expected >= 1.0 - 1e-12:
        return Agreement(kappa=None, observed=observed, expected=expected, n=n)
    return Agreement(
        kappa=(observed - expected) / (1.0 - expected),
        observed=observed,
        expected=expected,
        n=n,
    )


def _encode(a: Sequence[object], b: Sequence[object]) -> tuple[np.ndarray, np.ndarray, int]:
    if len(a) != len(b):
        raise ValueError(f"the two raters labelled {len(a)} and {len(b)} items")
    codes: dict[object, int] = {}
    xa = np.asarray([codes.setdefault(v, len(codes)) for v in a], dtype=int)
    xb = np.asarray([codes.setdefault(v, len(codes)) for v in b], dtype=int)
    return xa, xb, max(len(codes), 1)


def cohen_kappa(a: Sequence[object], b: Sequence[object]) -> Agreement:
    """Cohen's kappa for two raters over the same items, in the same order: observed agreement
    corrected for the agreement their label rates alone would produce,
    `(p_o - p_e) / (1 - p_e)`. 1 is perfect agreement, 0 is what chance gives, below 0 is
    worse than chance. Labels are any hashable values (`"pass"`/`"fail"`, True/False)."""
    if not a:
        raise ValueError("kappa needs at least one item")
    xa, xb, k = _encode(a, b)
    return _agreement_codes(xa, xb, k)


def kappa_interval(
    a: Sequence[object],
    b: Sequence[object],
    resamples: int = DEFAULT_RESAMPLES,
    seed: int = DEFAULT_SEED,
    confidence: float = CONFIDENCE,
) -> Interval | None:
    """Cohen's kappa with a percentile-bootstrap interval over the items (each resample draws
    items, keeping both raters' labels on an item together). None when kappa is undefined on
    the full set. Resamples where it is undefined (every drawn item labelled alike by both)
    are dropped; with a rare label that happens often, which is itself a sign the interval is
    not worth much."""
    point = cohen_kappa(a, b)
    if point.kappa is None:
        return None
    xa, xb, k = _encode(a, b)
    n = len(xa)
    if resamples <= 0 or n == 1:
        return Interval(mean=point.kappa, lo=point.kappa, hi=point.kappa, n=n)
    rng = np.random.default_rng(seed)
    kappas = []
    for idx in rng.integers(0, n, size=(resamples, n)):
        value = _agreement_codes(xa[idx], xb[idx], k).kappa
        if value is not None:
            kappas.append(value)
    if not kappas:
        return Interval(mean=point.kappa, lo=point.kappa, hi=point.kappa, n=n)
    tail = (1.0 - confidence) / 2.0 * 100.0
    lo, hi = np.percentile(np.asarray(kappas), [tail, 100.0 - tail])
    return Interval(
        mean=point.kappa, lo=float(min(lo, point.kappa)), hi=float(max(hi, point.kappa)), n=n
    )


def verdict(delta: Interval | None, higher_is_better: bool = True, label: str = "B") -> str:
    """Plain-language reading of a difference interval."""
    if delta is None:
        return "not comparable (no shared cases)"
    if delta.contains_zero():
        return "no detectable difference"
    improved = delta.mean > 0 if higher_is_better else delta.mean < 0
    word = "better" if improved else "worse"
    return f"{label} {word} by {abs(delta.mean):.2f} [{delta.lo:+.2f}, {delta.hi:+.2f}]"


def fmt_interval(mean: float | None, bounds: Sequence[float] | None, digits: int = 2) -> str:
    """`0.72 [0.61, 0.82]`, or just the mean when no interval is known."""
    if mean is None:
        return "-"
    text = f"{mean:.{digits}f}"
    if bounds and len(bounds) == 2:
        text += f" [{bounds[0]:.{digits}f}, {bounds[1]:.{digits}f}]"
    return text
