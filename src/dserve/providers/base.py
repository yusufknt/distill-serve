"""The extractor port. Every system (Gemini, the student on vLLM, the router) implements it."""

from __future__ import annotations

import json
from dataclasses import dataclass
from decimal import Decimal
from enum import StrEnum
from typing import Protocol

from pydantic import ValidationError

from dserve.task.schema import Extraction


class FailureKind(StrEnum):
    """Why a call produced no usable extraction. Counted separately in the report."""

    INVALID_JSON = "invalid_json"
    SCHEMA_VIOLATION = "schema_violation"
    PROVIDER_ERROR = "provider_error"
    TIMEOUT = "timeout"


@dataclass(frozen=True, slots=True)
class ModelCall:
    """One extraction attempt with everything the report needs."""

    system: str
    model: str
    raw: str
    extraction: Extraction | None
    failure: FailureKind | None
    failure_detail: str
    latency_s: float
    input_tokens: int
    output_tokens: int
    cost_usd: Decimal
    # Mean log-probability of the generated tokens, when the backend returns logprobs (vLLM).
    # The router's confidence signal; None for APIs that do not expose it.
    mean_logprob: float | None = None


class Extractor(Protocol):
    @property
    def name(self) -> str: ...

    async def extract(self, text: str, channel: str) -> ModelCall: ...


def parse_extraction(raw: str) -> tuple[Extraction | None, FailureKind | None, str]:
    """Strictly parse model output. Tolerates a ```json fence, nothing else."""
    body = raw.strip()
    if body.startswith("```"):
        body = body.strip("`").removeprefix("json").strip()
    try:
        data = json.loads(body)
    except json.JSONDecodeError as exc:
        return None, FailureKind.INVALID_JSON, str(exc)
    try:
        return Extraction.model_validate(data), None, ""
    except ValidationError as exc:
        return None, FailureKind.SCHEMA_VIOLATION, exc.json(include_url=False)[:500]


def zero_cost() -> Decimal:
    return Decimal(0)
