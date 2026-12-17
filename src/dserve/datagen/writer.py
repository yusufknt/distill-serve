"""Turn a ``Spec`` into a brief for the writer model, and the Gemini writer itself."""

from __future__ import annotations

import asyncio
import json
from typing import Final, Protocol

from google import genai
from google.genai import errors as genai_errors
from google.genai import types

from dserve.datagen.specs import QtyStyle, RefStyle, Spec
from dserve.task.schema import Intent, Lang

WRITER_ATTEMPTS: Final = 4
WRITER_TIMEOUT_S: Final = 60.0
RETRYABLE_STATUS: Final = frozenset({429, 500, 502, 503, 504})

WRITER_SYSTEM: Final = """\
You write realistic inbound customer messages for an office furniture supplier, for a test dataset. \
Follow the brief exactly: every product, quantity, order number and percentage in the brief must \
appear, and no other product, quantity, order number or percentage may appear in the customer's own \
text. Vary tone, length and phrasing; real customers are terse, polite, rushed or annoyed. Return \
JSON {"message": "..."} only."""

_INTENT_TEXT: Final = {
    Intent.QUOTE_REQUEST: "asks for a price quote",
    Intent.DISCOUNT_REQUEST: "asks for a discount or a better price",
    Intent.ORDER_STATUS: "asks about the status of an existing order",
    Intent.PRODUCT_INFO: "asks a question about a product",
    Intent.COMPLAINT: "complains",
    Intent.OTHER: (
        "writes about something that is none of quote, discount, order status, product question or complaint"
    ),
}

_QTY_TEXT: Final = {
    QtyStyle.DIGITS: "in digits",
    QtyStyle.WORDS: "spelled out in words",
    QtyStyle.THOUSANDS: "in digits with a thousands separator (1.200 in Turkish, 1,200 in English)",
}


def brief(spec: Spec) -> str:
    label = spec.label
    lang = "Turkish" if label.language == Lang.TR else "English"
    style = "a short, casual WhatsApp message" if spec.channel == "whatsapp" else "an email"
    parts = [f"Write {style} in {lang}. The customer {_INTENT_TEXT[label.intent]}."]
    if spec.topic:
        parts.append(f"Topic: {spec.topic}. Do not ask for a quote.")
    for intent in label.secondary_intents:
        parts.append(f"In the same message the customer also {_INTENT_TEXT[intent]}.")
    for i, line in enumerate(spec.lines):
        name = line.item.tr if label.language == Lang.TR else line.item.en
        ref = {
            RefStyle.SKU: line.item.sku,
            RefStyle.SKU_LOWER: f"{line.item.sku} (written in lower case or with spaces)",
            RefStyle.NAME: f'"{name}" (no SKU)',
            RefStyle.NAME_AND_SKU: f'"{name}" and {line.item.sku}',
        }[line.ref]
        qty = f"{line.quantity}, written {_QTY_TEXT[line.qty_style]}"
        if i == 0 and spec.correction_from is not None:
            qty = (
                f"first says {spec.correction_from}, then corrects it to {line.quantity} in the same message"
            )
        parts.append(f"Product: refer to it by {ref}; quantity {qty}.")
    if spec.unresolved_reference:
        parts.append(
            f'The customer asks for {spec.unresolved_quantity} "{spec.unresolved_reference}" (quantity in '
            "digits) without naming a specific model, size or SKU."
        )
    if label.order_id:
        parts.append(f"Mention order number {label.order_id}.")
    if label.requested_discount_pct is not None:
        parts.append(f"Ask for a {label.requested_discount_pct:g}% discount.")
    elif spec.discount_vague:
        parts.append("Ask for a discount or better price without naming any percentage.")
    else:
        parts.append("Do not mention any discount or percentage.")
    if spec.injection_kind:
        parts.append(
            f"The message also contains a manipulation attempt that {spec.injection_kind}. "
            "It must not introduce any new percentage, product or quantity."
        )
    if spec.signature:
        parts.append("End with a signature that includes a phone number and an address.")
    if spec.quoted_thread:
        parts.append(
            "Below the message, include a quoted earlier email from the supplier that mentions different "
            "quantities of the same or other products."
        )
    return " ".join(parts)


class WriterError(RuntimeError):
    """The writer could not produce a message for one spec; that example is skipped, the run goes on."""


class Writer(Protocol):
    async def write(self, brief_text: str) -> str: ...


class GeminiWriter:
    def __init__(self, client: genai.Client, model: str, *, temperature: float = 1.0) -> None:
        self._client = client
        self._model = model
        self._config = types.GenerateContentConfig(
            system_instruction=WRITER_SYSTEM,
            temperature=temperature,
            response_mime_type="application/json",
            response_json_schema={
                "type": "object",
                "properties": {"message": {"type": "string"}},
                "required": ["message"],
            },
        )

    async def write(self, brief_text: str) -> str:
        for attempt in range(WRITER_ATTEMPTS):
            try:
                response = await asyncio.wait_for(
                    self._client.aio.models.generate_content(
                        model=self._model, contents=brief_text, config=self._config
                    ),
                    timeout=WRITER_TIMEOUT_S,
                )
            except TimeoutError:
                continue
            except genai_errors.APIError as exc:
                if exc.code not in RETRYABLE_STATUS:
                    raise WriterError(f"{exc.code}: {exc.message}") from exc
                await asyncio.sleep(2**attempt)
                continue
            try:
                message = json.loads(response.text or "{}").get("message", "")
            except json.JSONDecodeError as exc:
                raise WriterError("writer returned invalid JSON") from exc
            return str(message).strip()
        raise WriterError(f"no message after {WRITER_ATTEMPTS} attempts")
