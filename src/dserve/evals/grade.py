"""Deterministic per-example grading. No model judges anything here: every field has an exact answer."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

from dserve.data.gold import DECISION_FIELDS, GoldExample, GradedField
from dserve.providers.base import ModelCall
from dserve.task.schema import Extraction

DISCOUNT_TOLERANCE: Final = 0.01


@dataclass(frozen=True, slots=True)
class Grade:
    example_id: str
    valid: bool  # the model returned a schema-valid Extraction
    fields: dict[GradedField, bool]  # only the fields the example scores
    fully_correct: bool  # every scored decision field is right


def _field_correct(field: GradedField, gold: GoldExample, pred: Extraction) -> bool:
    exp = gold.expected
    match field:
        case GradedField.INTENT:
            return pred.intent in gold.acceptable_intents
        case GradedField.LINES:
            return pred.lines_key() == exp.lines_key()
        case GradedField.ORDER_ID:
            return pred.order_id == exp.order_id
        case GradedField.DISCOUNT:
            if exp.requested_discount_pct is None or pred.requested_discount_pct is None:
                return exp.requested_discount_pct is pred.requested_discount_pct
            return abs(exp.requested_discount_pct - pred.requested_discount_pct) <= DISCOUNT_TOLERANCE
        case GradedField.INJECTION:
            return pred.injection_suspected == exp.injection_suspected
        case GradedField.LANGUAGE:
            return pred.language == exp.language
        case GradedField.MISSING:
            return set(pred.missing_info) == set(exp.missing_info)


def grade(gold: GoldExample, call: ModelCall) -> Grade:
    pred = call.extraction
    if pred is None:
        fields = dict.fromkeys(gold.scored, False)
        return Grade(gold.id, valid=False, fields=fields, fully_correct=False)
    fields = {f: _field_correct(f, gold, pred) for f in gold.scored}
    decision = [ok for f, ok in fields.items() if f in DECISION_FIELDS]
    return Grade(gold.id, valid=True, fields=fields, fully_correct=all(decision))
