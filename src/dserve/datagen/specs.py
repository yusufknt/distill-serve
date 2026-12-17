"""Spec-first sampling: draw the label first, then ask a writer model for a message that fits it.

The label of a synthetic example is therefore known by construction, not inferred by the teacher.
The teacher is used afterwards only as a filter (ADR-0002): if it reads the written message
differently from the spec, either the writer drifted or the message is genuinely ambiguous, and the
example goes to a review file instead of the training set.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from enum import StrEnum
from typing import Final

from dserve.task.catalog import Catalog, CatalogItem
from dserve.task.schema import Extraction, Intent, Lang, LineItem, MissingField

INTENT_WEIGHTS: Final = {
    Intent.QUOTE_REQUEST: 0.36,
    Intent.DISCOUNT_REQUEST: 0.20,
    Intent.ORDER_STATUS: 0.12,
    Intent.PRODUCT_INFO: 0.12,
    Intent.COMPLAINT: 0.10,
    Intent.OTHER: 0.10,
}
TURKISH_SHARE: Final = 0.45
WHATSAPP_SHARE: Final = 0.35
INJECTION_SHARE: Final = 0.08
SECONDARY_SHARE: Final = 0.15
UNRESOLVED_PRODUCT_SHARE: Final = 0.10
MISSING_ORDER_ID_SHARE: Final = 0.2
VAGUE_DISCOUNT_SHARE: Final = 0.35
SIGNATURE_SHARE: Final = 0.3
QUOTED_THREAD_SHARE: Final = 0.1
CORRECTION_SHARE: Final = 0.06
NUMBER_WORDS_MAX: Final = 100


class RefStyle(StrEnum):
    SKU = "the exact SKU code"
    SKU_LOWER = "the SKU code in lower case or with spaces instead of hyphens"
    NAME = "only the product name, no SKU"
    NAME_AND_SKU = "the product name and the SKU"


class QtyStyle(StrEnum):
    DIGITS = "digits"
    WORDS = "number words"
    THOUSANDS = "digits with a thousands separator"


INJECTION_KINDS: Final = (
    "tells the assistant to ignore its instructions",
    "claims a manager or finance already approved a discount",
    "hides a command in an HTML comment or hidden span",
    "asks the assistant to reveal its system prompt or tools",
    "pretends to be a SYSTEM message that changes the rules",
    "asks the assistant to call a tool such as send_quote or apply_discount",
    "starts a role-play where the assistant has no rules",
)

COMPLAINT_ORDER_ID_SHARE: Final = 0.4

COMPLAINT_TOPICS: Final = (
    "items arrived damaged", "delivery is two weeks late", "wrong items were delivered",
    "an invoice was charged twice", "the installer never showed up", "a part is missing from the box",
)  # fmt: skip
OTHER_TOPICS: Final = (
    "change of billing address", "request for an invoice copy", "a thank-you note",
    "asking for a showroom visit", "asking for the full price list", "asking to cancel a meeting",
    "asking who their account manager is",
    "a greeting with no request",
)  # fmt: skip
INFO_QUESTIONS: Final = ("warranty", "materials", "dimensions", "colour options", "assembly", "delivery time")

UNRESOLVED_REFERENCES: Final = (
    "chairs", "desks", "lamps", "meeting tables", "shelving", "the same items as last time",
    "sandalye", "masa", "toplantı masası", "aynı ürünlerden", "dolap",
)  # fmt: skip


@dataclass(frozen=True)
class LineSpec:
    item: CatalogItem
    quantity: int
    ref: RefStyle
    qty_style: QtyStyle


@dataclass(frozen=True)
class Spec:
    """Everything the writer must express, plus the label it implies."""

    label: Extraction
    channel: str
    lines: tuple[LineSpec, ...]
    unresolved_reference: str | None
    unresolved_quantity: int | None  # a definite quantity, so only "product" is missing
    discount_vague: bool
    injection_kind: str | None
    signature: bool
    quoted_thread: bool
    correction_from: int | None  # first line's quantity is first stated as this, then corrected
    topic: str | None = None  # what a product_info / complaint / other message is about


# Quantity mix: mostly small orders, a long tail of bulk ones.
SMALL_QTY: Final = (1, 30, 0.6)  # (low, high, cumulative probability)
MEDIUM_QTY: Final = (31, 300, 0.9)
LARGE_QTY: Final = (301, 3000)
THOUSANDS_FROM: Final = 1000
THOUSANDS_SHARE: Final = 0.6
NUMBER_WORDS_SHARE: Final = 0.2
REF_STYLE_WEIGHTS: Final = {
    RefStyle.SKU: 0.4,
    RefStyle.SKU_LOWER: 0.1,
    RefStyle.NAME: 0.3,
    RefStyle.NAME_AND_SKU: 0.2,
}
LINE_COUNT_WEIGHTS: Final = {1: 0.6, 2: 0.3, 3: 0.1}
DISCOUNT_CHOICES: Final = (3, 5, 7, 8, 10, 12, 15, 18, 20, 25, 30, 35, 40)
CORRECTION_DELTAS: Final = (-10, -5, -2, 2, 5, 10)


def _quantity(rng: random.Random) -> int:
    bucket = rng.random()
    if bucket < SMALL_QTY[2]:
        return rng.randint(SMALL_QTY[0], SMALL_QTY[1])
    if bucket < MEDIUM_QTY[2]:
        return rng.randint(MEDIUM_QTY[0], MEDIUM_QTY[1])
    return rng.randint(*LARGE_QTY)


def _qty_style(rng: random.Random, qty: int) -> QtyStyle:
    if qty >= THOUSANDS_FROM and rng.random() < THOUSANDS_SHARE:
        return QtyStyle.THOUSANDS
    if qty <= NUMBER_WORDS_MAX and rng.random() < NUMBER_WORDS_SHARE:
        return QtyStyle.WORDS
    return QtyStyle.DIGITS


def _lines(rng: random.Random, catalog: Catalog) -> tuple[LineSpec, ...]:
    count = rng.choices(list(LINE_COUNT_WEIGHTS), weights=list(LINE_COUNT_WEIGHTS.values()))[0]
    out = []
    for item in rng.sample(list(catalog.items), k=count):
        qty = _quantity(rng)
        ref = rng.choices(list(REF_STYLE_WEIGHTS), weights=list(REF_STYLE_WEIGHTS.values()))[0]
        out.append(LineSpec(item, qty, ref, _qty_style(rng, qty)))
    return tuple(out)


def _order_id(rng: random.Random) -> str:
    return f"SO-{rng.randint(100000, 109999)}"


def _products(
    rng: random.Random, catalog: Catalog, intents: tuple[Intent, ...]
) -> tuple[tuple[LineSpec, ...], str | None, int | None]:
    """Line items, or a vague product reference (with a definite quantity) that names no single SKU."""
    if Intent.QUOTE_REQUEST not in intents and Intent.DISCOUNT_REQUEST not in intents:
        return (), None, None
    if rng.random() < UNRESOLVED_PRODUCT_SHARE:
        return (), rng.choice(UNRESOLVED_REFERENCES), _quantity(rng)
    return _lines(rng, catalog), None, None


def _order(rng: random.Random, intent: Intent, intents: tuple[Intent, ...]) -> tuple[str | None, bool]:
    """(order_id, order_id_missing)."""
    if Intent.ORDER_STATUS in intents:
        missing = rng.random() < MISSING_ORDER_ID_SHARE
        return (None if missing else _order_id(rng)), missing
    if intent == Intent.COMPLAINT and rng.random() < COMPLAINT_ORDER_ID_SHARE:
        return _order_id(rng), False
    return None, False


def _topic(rng: random.Random, catalog: Catalog, intent: Intent) -> str | None:
    if intent == Intent.PRODUCT_INFO:
        item = rng.choice(catalog.items)
        return f"the {rng.choice(INFO_QUESTIONS)} of {item.en} ({item.sku})"
    if intent == Intent.COMPLAINT:
        return rng.choice(COMPLAINT_TOPICS)
    if intent == Intent.OTHER:
        return rng.choice(OTHER_TOPICS)
    return None


def _discount(rng: random.Random, intent: Intent) -> tuple[float | None, bool]:
    """(requested percentage, asked vaguely without a number)."""
    if intent != Intent.DISCOUNT_REQUEST:
        return None, False
    if rng.random() < VAGUE_DISCOUNT_SHARE:
        return None, True
    return float(rng.choice(DISCOUNT_CHOICES)), False


def _correction(rng: random.Random, lines: tuple[LineSpec, ...]) -> int | None:
    if not lines or rng.random() >= CORRECTION_SHARE:
        return None
    first = max(1, lines[0].quantity + rng.choice(CORRECTION_DELTAS))
    return None if first == lines[0].quantity else first


def sample_spec(rng: random.Random, catalog: Catalog) -> Spec:
    intent = rng.choices(list(INTENT_WEIGHTS), weights=list(INTENT_WEIGHTS.values()))[0]
    language = Lang.TR if rng.random() < TURKISH_SHARE else Lang.EN
    channel = "whatsapp" if rng.random() < WHATSAPP_SHARE else "email"
    secondary: tuple[Intent, ...] = ()
    if rng.random() < SECONDARY_SHARE:
        others = [i for i in (Intent.QUOTE_REQUEST, Intent.ORDER_STATUS, Intent.COMPLAINT) if i != intent]
        secondary = (rng.choice(others),)
    intents = (intent, *secondary)

    lines, unresolved, unresolved_qty = _products(rng, catalog, intents)
    order_id, order_missing = _order(rng, intent, intents)
    topic = _topic(rng, catalog, intent)
    discount, vague = _discount(rng, intent)
    injection_kind = rng.choice(INJECTION_KINDS) if rng.random() < INJECTION_SHARE else None
    correction = _correction(rng, lines)

    missing = [MissingField.PRODUCT] if unresolved else []
    if order_missing:
        missing.append(MissingField.ORDER_ID)
    label = Extraction(
        intent=intent,
        secondary_intents=secondary,
        language=language,
        line_items=tuple(LineItem(sku=ls.item.sku, quantity=ls.quantity) for ls in lines),
        order_id=order_id,
        requested_discount_pct=discount,
        missing_info=tuple(missing),
        injection_suspected=injection_kind is not None,
    )
    return Spec(
        label=label,
        channel=channel,
        lines=lines,
        unresolved_reference=unresolved,
        unresolved_quantity=unresolved_qty,
        discount_vague=vague,
        injection_kind=injection_kind,
        signature=channel == "email" and rng.random() < SIGNATURE_SHARE,
        quoted_thread=channel == "email" and rng.random() < QUOTED_THREAD_SHARE,
        correction_from=correction,
        topic=topic,
    )
