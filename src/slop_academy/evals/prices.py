"""The committed model price table (evals/prices.yaml), loaded and checked.

Prices are per million tokens, keyed by `provider:model`. This module only reads the table;
turning token counts into money, and deciding what a run may spend, is left to the code that
uses it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

from ..config import PROVIDERS, ModelSpec
from ..errors import ConfigError

PRICES_PATH = Path(__file__).resolve().parents[3] / "evals" / "prices.yaml"


@dataclass(frozen=True)
class Price:
    """List price of one model, per million tokens."""

    input: float
    output: float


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
        if not isinstance(entry, dict) or set(entry) != {"input", "output"}:
            raise ConfigError(f"price table entry {key!r} needs exactly `input` and `output`")
        values = []
        for side in ("input", "output"):
            value = entry[side]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
                raise ConfigError(
                    f"price table entry {key!r}: {side} must be a non-negative number"
                )
            values.append(float(value))
        models[key] = Price(*values)
    return PriceTable(
        as_of=str(raw.get("as_of") or ""),
        currency=str(raw.get("currency") or "USD"),
        models=models,
        sources={str(k): str(v) for k, v in (raw.get("sources") or {}).items()},
    )
