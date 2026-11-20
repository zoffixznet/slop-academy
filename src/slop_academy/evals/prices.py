"""The committed model price table (evals/prices.yaml), loaded and checked.

Prices are per million tokens, keyed by `provider:model`. An entry has an `input` and an
`output` rate and may add the rates for prompt caching: `cache_read` for input tokens served
from a provider's prompt cache, and `cache_write` for input tokens written to it (on a provider
that charges a surcharge for writes). The committed table lists base rates only. This module
only reads a table; turning token counts into money, and deciding what a run may spend, is
left to the code that uses it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

from ..config import PROVIDERS, ModelSpec
from ..errors import ConfigError

PRICES_PATH = Path(__file__).resolve().parents[3] / "evals" / "prices.yaml"
_BASE_RATES = ("input", "output")
_CACHE_RATES = ("cache_read", "cache_write")


@dataclass(frozen=True)
class Price:
    """List price of one model, per million tokens. `cache_read` and `cache_write` are None
    when the table does not give them, which means unknown, not the base rate and not free."""

    input: float
    output: float
    cache_read: float | None = None
    cache_write: float | None = None


@dataclass
class PriceTable:
    as_of: str
    currency: str
    models: dict[str, Price]
    sources: dict[str, str] = field(default_factory=dict)

    def price_for(self, model: str) -> Price | None:
        """The price of a `provider:model`: its own entry, else its provider's `provider:*`
        entry, else None (unknown, which is not the same as free)."""
        if model in self.models:
            return self.models[model]
        provider = model.partition(":")[0]
        return self.models.get(f"{provider}:*")


def load_prices(path: Path | None = None) -> PriceTable:
    """Read and validate the price table; any problem is a ConfigError naming the entry."""
    path = path or PRICES_PATH
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ConfigError(f"cannot read the price table {path.name}: {exc.strerror}") from exc
    except yaml.YAMLError as exc:
        raise ConfigError(f"the price table {path.name} is not valid YAML") from exc
    if not isinstance(raw, dict) or not isinstance(raw.get("models"), dict):
        raise ConfigError(f"the price table {path.name} needs a `models` mapping")
    models: dict[str, Price] = {}
    for key, entry in raw["models"].items():
        key = str(key)
        provider, sep, name = key.partition(":")
        if name != "*":
            try:
                ModelSpec(key)
            except ValueError as exc:
                raise ConfigError(f"price table entry {key!r}: {exc}") from exc
        elif not sep or provider not in PROVIDERS:
            raise ConfigError(f"price table entry {key!r}: unknown provider {provider!r}")
        if (
            not isinstance(entry, dict)
            or not {"input", "output"} <= set(entry)
            or not set(entry) <= {*_BASE_RATES, *_CACHE_RATES}
        ):
            raise ConfigError(
                f"price table entry {key!r} needs exactly `input` and `output`, "
                "plus `cache_read` and `cache_write` if it has cache rates"
            )
        values: dict[str, float] = {}
        for side in (*_BASE_RATES, *_CACHE_RATES):
            if side not in entry:
                continue
            value = entry[side]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
                raise ConfigError(
                    f"price table entry {key!r}: {side} must be a non-negative number"
                )
            values[side] = float(value)
        models[key] = Price(**values)
    return PriceTable(
        as_of=str(raw.get("as_of") or ""),
        currency=str(raw.get("currency") or "USD"),
        models=models,
        sources={str(k): str(v) for k, v in (raw.get("sources") or {}).items()},
    )
