"""Confidence from logprobs, and whether it is calibrated.

Two halves. The first reads a label decision out of the log probabilities Ollama returns for
a reply (`ollama_api.TokenLogprob`): a model asked to answer with one word puts probability on
several spellings of each label ("Yes", "yes", " yes"), so `label_scores()` adds up every
variant among a position's alternatives and normalises over the labels. A label can be missing
from the alternatives altogether; its probability is then at most that of the least likely
alternative listed, which `LabelScore.floor` keeps for anything that needs a finite log-odds.

The second half is calibration: a reliability table (`reliability_table()`), the expected
calibration error (`expected_calibration_error()`, with a bootstrap interval in
`ece_interval()`), the Brier score, and temperature scaling for a two-label decision
(`fit_temperature()`). A confidence is calibrated when, among the cases it gives 0.8, about 80%
are right; accuracy alone says nothing about that.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from ..ollama_api import TokenLogprob
from .stats import DEFAULT_RESAMPLES, DEFAULT_SEED, Interval

_STRIP = " \t\r\n.,;:!?\"'`*()[]{}<>"


def normalise_label(text: str) -> str:
    """A token's text as a label spelling: no surrounding space, punctuation, quotes or
    markdown emphasis, lower case. "Yes", " yes", "YES" and "**Yes" are all "yes"; a token
    that is only whitespace or punctuation becomes ""."""
    return text.strip(_STRIP).lower()


@dataclass(frozen=True)
class LabelScore:
    """What one position's alternatives say about a set of labels.

    `mass` is the summed probability of each label's spellings among the alternatives, before
    normalising; `covered` their total, the share of the model's probability the labels hold.
    `probs` is `mass` normalised over the labels (empty when no label is among the
    alternatives). `emitted` is the label the sampled token spells, or None when the model
    wrote something else. `floor` is the probability of the least likely alternative listed:
    a label missing from the list has at most that much."""

    mass: dict[str, float]
    covered: float
    probs: dict[str, float]
    emitted: str | None
    floor: float

    @property
    def found(self) -> bool:
        return self.covered > 0.0

    @property
    def decision(self) -> str | None:
        """The label with the most probability, None when no label was among the
        alternatives. Ties go to the label listed first."""
        if not self.probs:
            return None
        return max(self.probs, key=lambda k: self.probs[k])

    @property
    def confidence(self) -> float | None:
        """The normalised probability of `decision`."""
        decision = self.decision
        return None if decision is None else self.probs[decision]

    def log_odds(self, positive: str, negative: str) -> float:
        """log(P(positive) / P(negative)) from the raw masses. A label missing from the
        alternatives counts as `floor`, so the result is finite but an underestimate of how
        sure the model was. Needs at least one of the two labels among the alternatives."""
        if not self.found:
            raise ValueError("neither label is among the alternatives")
        tiny = max(self.floor, 1e-12)
        return math.log(self.mass[positive] or tiny) - math.log(self.mass[negative] or tiny)


def _spellings(labels: Mapping[str, Iterable[str]]) -> dict[str, str]:
    """Each normalised spelling to its label; a spelling claimed by two labels is an error."""
    owner: dict[str, str] = {}
    for label, variants in labels.items():
        for v in [label, *variants]:
            key = normalise_label(v)
            if not key:
                raise ValueError(f"label {label!r} has an empty spelling {v!r}")
            if owner.get(key, label) != label:
                raise ValueError(f"spelling {v!r} belongs to both {owner[key]!r} and {label!r}")
            owner[key] = label
    return owner


def label_scores(position: TokenLogprob, labels: Mapping[str, Iterable[str]]) -> LabelScore:
    """Score `labels` (each label name to its extra spellings; the name itself counts as one)
    at one generated position. The alternatives are `position.top`; when the call asked for no
    alternatives, the sampled token alone. The sampled token is added if the list leaves it
    out, so its probability is never lost."""
    if not labels:
        raise ValueError("no labels to score")
    owner = _spellings(labels)
    alternatives = list(position.top) or [position]
    if all(a.token != position.token for a in alternatives):
        alternatives.append(position)
    mass = dict.fromkeys(labels, 0.0)
    for alt in alternatives:
        label = owner.get(normalise_label(alt.token))
        if label is not None:
            mass[label] += alt.prob
    covered = sum(mass.values())
    probs = {k: v / covered for k, v in mass.items()} if covered > 0 else {}
    return LabelScore(
        mass=mass,
        covered=covered,
        probs=probs,
        emitted=owner.get(normalise_label(position.token)),
        floor=min(a.prob for a in alternatives),
    )


def label_position(logprobs: Sequence[TokenLogprob], skip: int = 3) -> int | None:
    """Index of the position to score: the first generated token that is not only whitespace
    or punctuation (a leading newline, quote or `**`), looking at most `skip` tokens past the
    start. None when there are no tokens or every one looked at is filler."""
    for i, tok in enumerate(logprobs[: skip + 1]):
        if normalise_label(tok.token):
            return i
    return None


# --- calibration ----------------------------------------------------------------------


@dataclass(frozen=True)
class Bin:
    """One bin of a reliability table: confidences in [lo, hi) (the last bin includes 1.0),
    how many cases fell in it, their mean confidence and the share that were right. An empty
    bin has count 0 and None for both means."""

    lo: float
    hi: float
    count: int
    confidence: float | None
    accuracy: float | None

    @property
    def gap(self) -> float | None:
        """accuracy - confidence: negative when the bin is overconfident."""
        if self.count == 0:
            return None
        return self.accuracy - self.confidence  # type: ignore[operator]


def _arrays(confidences: Sequence[float], outcomes: Sequence[bool | float]):
    conf = np.asarray(confidences, dtype=float)
    hit = np.asarray(outcomes, dtype=float)
    if conf.shape != hit.shape or conf.ndim != 1:
        raise ValueError("confidences and outcomes must be two lists of the same length")
    if conf.size == 0:
        raise ValueError("no cases")
    if np.any((conf < 0) | (conf > 1)):
        raise ValueError("confidences must be between 0 and 1")
    return conf, hit


def _bin_index(conf: np.ndarray, bins: int) -> np.ndarray:
    if bins < 1:
        raise ValueError("bins must be at least 1")
    return np.minimum((conf * bins).astype(int), bins - 1)


def reliability_table(
    confidences: Sequence[float], outcomes: Sequence[bool | float], bins: int = 10
) -> list[Bin]:
    """Equal-width bins over [0, 1], every bin listed, empty ones included."""
    conf, hit = _arrays(confidences, outcomes)
    idx = _bin_index(conf, bins)
    table = []
    for b in range(bins):
        mask = idx == b
        n = int(mask.sum())
        table.append(
            Bin(
                lo=b / bins,
                hi=(b + 1) / bins,
                count=n,
                confidence=float(conf[mask].mean()) if n else None,
                accuracy=float(hit[mask].mean()) if n else None,
            )
        )
    return table


def _ece(conf: np.ndarray, hit: np.ndarray, bins: int) -> float:
    idx = _bin_index(conf, bins)
    total = 0.0
    for b in np.unique(idx):
        mask = idx == b
        total += mask.sum() * abs(hit[mask].mean() - conf[mask].mean())
    return float(total / conf.size)


def expected_calibration_error(
    confidences: Sequence[float], outcomes: Sequence[bool | float], bins: int = 10
) -> float:
    """Sum over bins of (share of cases in the bin) x |accuracy - mean confidence|. Zero for a
    perfectly calibrated confidence; it is not a measure of accuracy, and with few cases per
    bin it is biased upwards (a bin of two cases is rarely exactly right)."""
    conf, hit = _arrays(confidences, outcomes)
    return _ece(conf, hit, bins)


def ece_interval(
    confidences: Sequence[float],
    outcomes: Sequence[bool | float],
    bins: int = 10,
    resamples: int = DEFAULT_RESAMPLES,
    seed: int = DEFAULT_SEED,
    confidence: float = 0.95,
) -> Interval:
    """The expected calibration error with a percentile-bootstrap interval over cases. The
    point estimate is the error of the cases as given, not the mean of the resamples."""
    conf, hit = _arrays(confidences, outcomes)
    point = _ece(conf, hit, bins)
    n = conf.size
    if n == 1 or resamples <= 0:
        return Interval(mean=point, lo=point, hi=point, n=n)
    rng = np.random.default_rng(seed)
    draws = np.array([_ece(conf[i], hit[i], bins) for i in rng.integers(0, n, size=(resamples, n))])
    tail = (1.0 - confidence) / 2.0 * 100.0
    lo, hi = np.percentile(draws, [tail, 100.0 - tail])
    return Interval(mean=point, lo=float(min(lo, point)), hi=float(max(hi, point)), n=n)


def brier_score(probabilities: Sequence[float], outcomes: Sequence[bool | float]) -> float:
    """Mean squared distance between a predicted probability and what happened (1 or 0).
    Lower is better; always answering 0.5 scores 0.25."""
    p, y = _arrays(probabilities, outcomes)
    return float(np.mean((p - y) ** 2))


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))


def scale(log_odds: Sequence[float], temperature: float) -> list[float]:
    """P(positive) after dividing each log-odds by `temperature`. Above 1 softens the
    probabilities towards 0.5; below 1 sharpens them."""
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    return _sigmoid(np.asarray(log_odds, dtype=float) / temperature).tolist()


def _nll(z: np.ndarray, y: np.ndarray, temperature: float) -> float:
    p = np.clip(_sigmoid(z / temperature), 1e-12, 1 - 1e-12)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def fit_temperature(
    log_odds: Sequence[float],
    outcomes: Sequence[bool | float],
    grid: Sequence[float] | None = None,
) -> float:
    """The temperature that minimises the negative log-likelihood of `outcomes` (1 when the
    positive label was right) under sigmoid(log_odds / T), searched on a log-spaced grid from
    0.05 to 50. One parameter, so it can fix overconfidence but never change which label a
    case gets."""
    z = np.asarray(log_odds, dtype=float)
    y = np.asarray(outcomes, dtype=float)
    if z.shape != y.shape or z.size == 0:
        raise ValueError("log_odds and outcomes must be two non-empty lists of the same length")
    candidates = np.geomspace(0.05, 50.0, 400) if grid is None else np.asarray(grid, float)
    losses = [_nll(z, y, t) for t in candidates]
    return float(candidates[int(np.argmin(losses))])
