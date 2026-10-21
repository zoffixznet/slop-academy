"""What a run cost, from its token counts and a price table keyed by `provider:model`.

Prices are dollars per million input and output tokens. A model is looked up by its full
spec first and then by `provider:*`, so one line covers every Ollama tag. Cost is None, not
zero, whenever either token count is missing: an engine that does not report tokens has an
unknown cost, not a free one.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .config import Settings
    from .schemas import Usage

Price = tuple[float, float]


def price_for(model: str, prices: Mapping[str, Sequence[float]]) -> Price | None:
    entry = prices.get(model)
    if entry is None:
        provider = model.split(":", 1)[0]
        entry = prices.get(f"{provider}:*")
    if entry is None or len(entry) != 2:
        return None
    return float(entry[0]), float(entry[1])


def token_cost(
    input_tokens: int | None, output_tokens: int | None, price: Price | None
) -> float | None:
    if price is None or input_tokens is None or output_tokens is None:
        return None
    return round((input_tokens * price[0] + output_tokens * price[1]) / 1_000_000, 8)


def run_cost(usage: Usage, settings: Settings) -> float | None:
    """The cost of one engine run under the configured price table."""
    price = price_for(settings.chat_model, settings.llm_prices)
    return token_cost(usage.input_tokens, usage.output_tokens, price)
