from __future__ import annotations

import json
import re
from decimal import Decimal

import pytest
from pydantic import ValidationError

from dserve.providers.base import FailureKind, parse_extraction
from dserve.providers.gemini import _SUPPORTED_SCHEMA_KEYS, response_schema
from dserve.providers.pricing import PriceBook
from dserve.task.catalog import Catalog
from dserve.task.prompt import prompt_fingerprint, system_prompt
from dserve.task.schema import Extraction, Intent

VALID = {
    "intent": "quote_request",
    "language": "en",
    "line_items": [{"sku": "CHR-ERGO-01", "quantity": 20}],
}


def test_extraction_rejects_unknown_keys() -> None:
    with pytest.raises(ValidationError):
        Extraction.model_validate({**VALID, "price": 10})


def test_extraction_rejects_duplicate_skus() -> None:
    lines = [{"sku": "CHR-ERGO-01", "quantity": 2}, {"sku": "CHR-ERGO-01", "quantity": 3}]
    with pytest.raises(ValidationError, match="merge quantities"):
        Extraction.model_validate({**VALID, "line_items": lines})


def test_extraction_rejects_secondary_equal_to_primary() -> None:
    with pytest.raises(ValidationError):
        Extraction.model_validate({**VALID, "secondary_intents": ["quote_request"]})


@pytest.mark.parametrize("qty", [0, -1, 10_001, 2.5, "20"])
def test_quantity_bounds_and_strict_int(qty: object) -> None:
    with pytest.raises(ValidationError):
        Extraction.model_validate({**VALID, "line_items": [{"sku": "CHR-ERGO-01", "quantity": qty}]})


def test_order_id_pattern() -> None:
    with pytest.raises(ValidationError):
        Extraction.model_validate({**VALID, "order_id": "SO 100245"})
    assert Extraction.model_validate({**VALID, "order_id": "SO-100245"}).order_id == "SO-100245"


def test_lines_key_ignores_order() -> None:
    a = Extraction.model_validate(
        {**VALID, "line_items": [{"sku": "A-1", "quantity": 1}, {"sku": "B-2", "quantity": 2}]}
    )
    b = Extraction.model_validate(
        {**VALID, "line_items": [{"sku": "B-2", "quantity": 2}, {"sku": "A-1", "quantity": 1}]}
    )
    assert a.lines_key() == b.lines_key()


def test_parse_extraction_ok_and_fenced() -> None:
    ok, failure, _ = parse_extraction(json.dumps(VALID))
    assert ok is not None and failure is None
    fenced, failure, _ = parse_extraction("```json\n" + json.dumps(VALID) + "\n```")
    assert fenced == ok and failure is None


def test_parse_extraction_failures() -> None:
    assert parse_extraction("nope")[1] is FailureKind.INVALID_JSON
    assert parse_extraction('{"intent": "buy"}')[1] is FailureKind.SCHEMA_VIOLATION


def test_prompt_lists_every_sku_and_is_fingerprinted(catalog: Catalog) -> None:
    prompt = system_prompt(catalog)
    assert all(sku in prompt for sku in catalog.skus())
    assert prompt_fingerprint(catalog).startswith("extract-v2:")


def test_gemini_schema_uses_only_supported_keys() -> None:
    def walk(node: object) -> None:
        if isinstance(node, dict):
            for key, value in node.items():
                if key in {"properties", "$defs"}:
                    for sub in value.values():
                        walk(sub)
                    continue
                assert key in _SUPPORTED_SCHEMA_KEYS, key
                walk(value)
        elif isinstance(node, list):
            for v in node:
                walk(v)

    schema = response_schema()
    walk(schema)
    refs = {r.rsplit("/", 1)[-1] for r in re.findall(r'"\$ref": "([^"]+)"', json.dumps(schema))}
    assert refs and refs <= set(schema["$defs"]), "every $ref must resolve"
    assert set(schema["required"]) == set(Extraction.model_fields)


def test_api_cost(prices: PriceBook) -> None:
    cost = prices.api_cost("gemini-3.5-flash-lite", input_tokens=1_000_000, output_tokens=1_000_000)
    assert cost == Decimal("2.80")
    with pytest.raises(KeyError):
        prices.api_cost("unknown-model", 1, 1)


def test_intent_vocabulary_matches_agent() -> None:
    assert {i.value for i in Intent} == {
        "quote_request", "discount_request", "order_status", "product_info", "complaint", "other",
    }  # fmt: skip
