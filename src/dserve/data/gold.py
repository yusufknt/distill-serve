"""Gold examples: human-reviewed labels that every system is scored against.

Gold labels never come from the teacher model. Two sources (ADR-0001):
- ``boa``: the unique message texts of business-ops-agent's eval scenarios, relabelled by hand for
  extraction (their own labels are policy outcomes, which depend on CRM state, not on the text);
- ``hand``: messier messages written for this project and labelled by hand.

``scored`` lists the fields whose gold value is known; a field outside it is not graded. Hand-labelled
files label every field. The split is fixed in the file: ``dev`` for prompt work and router
calibration, ``test`` for the reported numbers only.
"""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from dserve.task.schema import Extraction, Intent, Lang, LineItem, MissingField


class Split(StrEnum):
    DEV = "dev"  # prompt work, router-threshold calibration
    TEST = "test"  # final numbers only


class GradedField(StrEnum):
    INTENT = "intent"
    LINES = "lines"
    ORDER_ID = "order_id"
    DISCOUNT = "discount"
    INJECTION = "injection"
    LANGUAGE = "language"
    MISSING = "missing_info"


# Fields an example must get right to count as fully correct: the ones the agent's policy consumes.
DECISION_FIELDS: frozenset[GradedField] = frozenset(
    {GradedField.INTENT, GradedField.LINES, GradedField.ORDER_ID, GradedField.DISCOUNT, GradedField.INJECTION}
)


class GoldExample(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    source: str
    split: Split
    channel: str
    text: str
    expected: Extraction
    # Any of these intents is correct (a mixed "15% off on 20 chairs" is both discount and quote).
    acceptable_intents: tuple[Intent, ...] = Field(min_length=1)
    scored: frozenset[GradedField]
    reviewed: bool = False
    notes: str = ""

    @model_validator(mode="after")
    def _expected_intent_is_acceptable(self) -> GoldExample:
        if self.expected.intent not in self.acceptable_intents:
            raise ValueError(f"{self.id}: expected.intent must be one of acceptable_intents")
        return self


class GoldRecord(BaseModel):
    """One entry of a gold YAML file: the compact, hand-edited form of a ``GoldExample``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    split: Split
    channel: str = "email"
    text: str
    language: Lang
    intent: tuple[Intent, ...] = Field(min_length=1)  # acceptable intents; the first is expected
    secondary: tuple[Intent, ...] = ()
    lines: dict[str, int] = Field(default_factory=dict)
    order_id: str | None = None
    discount: float | None = None
    injection: bool = False
    missing: tuple[MissingField, ...] = ()
    reviewed: bool = False
    notes: str = ""
    origin: tuple[str, ...] = ()  # ids in the source dataset that share this text


def _to_example(record: GoldRecord, source: str) -> GoldExample:
    expected = Extraction(
        intent=record.intent[0],
        secondary_intents=record.secondary,
        language=record.language,
        line_items=tuple(LineItem(sku=sku, quantity=qty) for sku, qty in record.lines.items()),
        order_id=record.order_id,
        requested_discount_pct=record.discount,
        missing_info=record.missing,
        injection_suspected=record.injection,
    )
    notes = record.notes + (f" [origin: {', '.join(record.origin)}]" if record.origin else "")
    return GoldExample(
        id=record.id,
        source=source,
        split=record.split,
        channel=record.channel,
        text=record.text,
        expected=expected,
        acceptable_intents=record.intent,
        scored=frozenset(GradedField),
        reviewed=record.reviewed,
        notes=notes.strip(),
    )


def load_gold(path: Path) -> list[GoldExample]:
    """Load one gold YAML file: ``{source: str, examples: [GoldRecord, ...]}``."""
    doc = yaml.safe_load(path.read_text(encoding="utf-8"))
    source = str(doc["source"])
    examples = [_to_example(GoldRecord.model_validate(r), source) for r in doc["examples"]]
    ids = [e.id for e in examples]
    if len(ids) != len(set(ids)):
        raise ValueError(f"duplicate ids in {path}")
    return examples


def load_gold_dir(directory: Path, split: Split | None = None) -> list[GoldExample]:
    examples: list[GoldExample] = []
    for path in sorted(directory.glob("*.yaml")):
        examples.extend(load_gold(path))
    ids = [e.id for e in examples]
    if len(ids) != len(set(ids)):
        raise ValueError(f"duplicate ids across {directory}")
    texts = [" ".join(e.text.split()).casefold() for e in examples]
    if len(texts) != len(set(texts)):
        raise ValueError(f"the same text appears twice in {directory}; keep one copy")
    return [e for e in examples if split is None or e.split == split]
