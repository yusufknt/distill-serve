"""Deterministic extractors for tests and offline plumbing checks. Never reported as results."""

from __future__ import annotations

from collections.abc import Mapping

from dserve.providers.base import FailureKind, ModelCall, parse_extraction, zero_cost


class ScriptedExtractor:
    """Returns a fixed raw output per message text; unknown texts get invalid JSON."""

    def __init__(self, outputs: Mapping[str, str], *, name: str = "fake", latency_s: float = 0.0) -> None:
        self._outputs = dict(outputs)
        self._name = name
        self._latency_s = latency_s

    @property
    def name(self) -> str:
        return self._name

    async def extract(self, text: str, channel: str) -> ModelCall:
        raw = self._outputs.get(text, "not json")
        extraction, failure, detail = parse_extraction(raw)
        return ModelCall(
            system=self._name,
            model="fake",
            raw=raw,
            extraction=extraction,
            failure=failure if text in self._outputs else FailureKind.INVALID_JSON,
            failure_detail=detail,
            latency_s=self._latency_s,
            input_tokens=0,
            output_tokens=0,
            cost_usd=zero_cost(),
        )
