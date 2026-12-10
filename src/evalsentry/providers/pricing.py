"""Token prices, used to turn token counts into dollars.

Prices are US dollars per million tokens, from Anthropic's published list prices.
Writing to the prompt cache costs 1.25 times the input price. A model missing
from this table gets no cost, and its cost budgets are reported as not checked;
add it here (or with ``register_price``) to fix that.
"""

from __future__ import annotations

from dataclasses import dataclass

from evalsentry.providers.base import Usage


@dataclass(frozen=True)
class Price:
    input: float
    output: float
    cache_read: float

    @property
    def cache_write(self) -> float:
        return self.input * 1.25


_PRICES: dict[str, Price] = {
    "claude-fable-5-2": Price(8.00, 40.00, 0.20),
    "claude-opus-5-5": Price(4.00, 20.00, 0.20),
    "claude-sonnet-5-5": Price(2.00, 10.00, 0.10),
}


def register_price(model: str, price: Price) -> None:
    _PRICES[model] = price


def price_for(model: str) -> Price | None:
    return _PRICES.get(model)


def cost_usd(model: str, usage: Usage) -> float | None:
    price = price_for(model)
    if price is None:
        return None
    total = (
        usage.input_tokens * price.input
        + usage.output_tokens * price.output
        + usage.cache_read_tokens * price.cache_read
        + usage.cache_write_tokens * price.cache_write
    )
    return total / 1_000_000
