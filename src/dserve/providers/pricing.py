"""Token cost for API models, from ``config/pricing.yaml``. Money is ``Decimal``, never float."""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict


class TokenPrice(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    source: str
    input: Decimal
    cached_input: Decimal
    output: Decimal


class PriceBook(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    version: str
    currency: str
    per_tokens: int
    api: dict[str, TokenPrice]
    gpu_hourly: dict[str, Decimal]

    def api_cost(
        self, model: str, input_tokens: int, output_tokens: int, cached_input_tokens: int = 0
    ) -> Decimal:
        try:
            price = self.api[model]
        except KeyError:
            raise KeyError(
                f"no price for model {model!r} in pricing.yaml; refusing to report cost 0"
            ) from None
        uncached = input_tokens - cached_input_tokens
        total = (
            uncached * price.input + cached_input_tokens * price.cached_input + output_tokens * price.output
        )
        return total / self.per_tokens


def load_prices(path: Path) -> PriceBook:
    return PriceBook.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
