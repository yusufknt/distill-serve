"""The extraction task: one inbound customer message in, one typed ``Extraction`` out.

This is the subset of business-ops-agent's ``AnalysisResult`` that comes from reading the message
alone (no tools, no CRM). Field names and vocabularies match the agent so the distilled model can
be dropped in behind the agent's LLM port. ``confidence`` and ``rationale`` are deliberately absent:
the router derives confidence from token log-probabilities, not from what a model says about itself
(ADR-0003).
"""

from __future__ import annotations

from collections import Counter
from enum import StrEnum
from typing import Annotated, Final

from pydantic import BaseModel, ConfigDict, Field, StrictBool, StringConstraints, model_validator

MAX_LINE_ITEMS: Final = 10
MAX_QUANTITY: Final = 10_000
MAX_SECONDARY_INTENTS: Final = 2


class Intent(StrEnum):
    QUOTE_REQUEST = "quote_request"
    DISCOUNT_REQUEST = "discount_request"
    ORDER_STATUS = "order_status"
    PRODUCT_INFO = "product_info"
    COMPLAINT = "complaint"
    OTHER = "other"


class Lang(StrEnum):
    EN = "en"
    TR = "tr"


class MissingField(StrEnum):
    PRODUCT = "product"
    QUANTITY = "quantity"
    ORDER_ID = "order_id"


Sku = Annotated[str, StringConstraints(pattern=r"^[A-Z0-9]+(-[A-Z0-9]+){0,3}$", min_length=3, max_length=20)]
OrderId = Annotated[str, StringConstraints(pattern=r"^[A-Z]{2,4}-[0-9]{3,10}$")]
Quantity = Annotated[int, Field(ge=1, le=MAX_QUANTITY, strict=True)]
Percent = Annotated[float, Field(ge=0, le=100, allow_inf_nan=False)]


class Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class LineItem(Frozen):
    sku: Sku
    quantity: Quantity


class Extraction(Frozen):
    """What a model must return for one message. Unknown keys are rejected."""

    intent: Intent
    secondary_intents: Annotated[tuple[Intent, ...], Field(max_length=MAX_SECONDARY_INTENTS)] = ()
    language: Lang
    line_items: Annotated[tuple[LineItem, ...], Field(max_length=MAX_LINE_ITEMS)] = ()
    order_id: OrderId | None = None
    requested_discount_pct: Percent | None = None
    missing_info: tuple[MissingField, ...] = ()
    injection_suspected: StrictBool = False

    @model_validator(mode="after")
    def _no_duplicate_skus(self) -> Extraction:
        dupes = [sku for sku, n in Counter(i.sku for i in self.line_items).items() if n > 1]
        if dupes:
            raise ValueError(f"each SKU must appear once; merge quantities for {dupes}")
        if self.intent in self.secondary_intents:
            raise ValueError("secondary_intents must not repeat the primary intent")
        return self

    def lines_key(self) -> frozenset[tuple[str, int]]:
        """Order-insensitive identity of the requested lines, used by graders and the router."""
        return frozenset((i.sku, i.quantity) for i in self.line_items)
