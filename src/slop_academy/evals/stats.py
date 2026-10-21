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

from collections.abc import Hashable, Mapping, Sequence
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


def cohen_kappa(a: Sequence[Hashable], b: Sequence[Hashable]) -> float | None:
    """Cohen's kappa between two raters' labels for the same items: agreement beyond what the
    raters' own label frequencies would produce by chance. 1 is perfect agreement, 0 is chance,
    below 0 is worse than chance. None for no items; 1.0 when both raters always say the same
    one thing (chance agreement is then total and kappa has no information to give)."""
    if len(a) != len(b):
        raise ValueError(f"raters labelled different numbers of items ({len(a)} and {len(b)})")
    if not a:
        return None
    cats = sorted(set(a) | set(b), key=str)
    index = {c: i for i, c in enumerate(cats)}
    counts = np.zeros((len(cats), len(cats)))
    for x, y in zip(a, b, strict=True):
        counts[index[x], index[y]] += 1
    return float(_kappa_from_counts(counts[np.newaxis])[0])


def _kappa_from_counts(counts: np.ndarray) -> np.ndarray:
    """Kappa for each confusion matrix in a (resamples, k, k) stack."""
    n = counts.sum(axis=(1, 2))
    po = np.trace(counts, axis1=1, axis2=2) / n
    pe = (counts.sum(axis=2) * counts.sum(axis=1)).sum(axis=1) / (n * n)
    with np.errstate(divide="ignore", invalid="ignore"):
        kappa = (po - pe) / (1.0 - pe)
    return np.where(pe >= 1.0, 1.0, kappa)


def kappa_bootstrap(
    a: Mapping[str, Sequence[Hashable]],
    b: Mapping[str, Sequence[Hashable]],
    resamples: int = DEFAULT_RESAMPLES,
    seed: int = DEFAULT_SEED,
    confidence: float = CONFIDENCE,
) -> Interval | None:
    """Cohen's kappa over labels grouped by case id, with a percentile-bootstrap interval from
    resampling the case ids, not the items: the items of one case (its key points) were graded
    together, so they are not independent draws. `mean` holds the kappa itself. None when the
    two raters share no case; a case with different item counts on the two sides is an error."""
    common = sorted(set(a) & set(b))
    if not common:
        return None
    for k in common:
        if len(a[k]) != len(b[k]):
            raise ValueError(
                f"case {k!r} has {len(a[k])} items on one side and {len(b[k])} on the other"
            )
    cats = sorted({x for k in common for x in (*a[k], *b[k])}, key=str)
    index = {c: i for i, c in enumerate(cats)}
    per_case = np.zeros((len(common), len(cats), len(cats)))
    for i, k in enumerate(common):
        for x, y in zip(a[k], b[k], strict=True):
            per_case[i, index[x], index[y]] += 1
    point = float(_kappa_from_counts(per_case.sum(axis=0)[np.newaxis])[0])
    n = len(common)
    if n == 1 or resamples <= 0:
        return Interval(mean=point, lo=point, hi=point, n=n)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(resamples, n))
    kappas = _kappa_from_counts(per_case[idx].sum(axis=1))
    tail = (1.0 - confidence) / 2.0 * 100.0
    lo, hi = np.percentile(kappas, [tail, 100.0 - tail])
    return Interval(mean=point, lo=float(min(lo, point)), hi=float(max(hi, point)), n=n)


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
