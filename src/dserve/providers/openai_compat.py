"""Extractor for any OpenAI-compatible chat endpoint: vLLM (the student), Ollama or llama.cpp locally.

The response is constrained to the ``Extraction`` JSON schema (vLLM structured outputs) and token
log-probabilities are requested, because the router's confidence comes from them (ADR-0003).
Self-hosted calls carry no per-token price: their cost is GPU time, attributed in the report.
"""

from __future__ import annotations

import math
import time
from typing import Any, Final

import httpx

from dserve.providers.base import FailureKind, ModelCall, parse_extraction, zero_cost
from dserve.task.catalog import Catalog
from dserve.task.prompt import system_prompt, user_prompt
from dserve.task.schema import Extraction

MAX_OUTPUT_TOKENS: Final = 256


def mean_logprob(choice: dict[str, Any]) -> float | None:
    content = (choice.get("logprobs") or {}).get("content") or []
    values = [t["logprob"] for t in content if isinstance(t.get("logprob"), int | float)]
    finite = [v for v in values if math.isfinite(v)]
    return sum(finite) / len(finite) if finite else None


class OpenAICompatExtractor:
    def __init__(
        self,
        client: httpx.AsyncClient,
        base_url: str,
        model: str,
        catalog: Catalog,
        *,
        api_key: str = "",
        timeout_s: float = 30.0,
        label: str = "student",
    ) -> None:
        self._client = client
        self._url = base_url.rstrip("/") + "/chat/completions"
        self._model = model
        self._system = system_prompt(catalog)
        self._headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._timeout_s = timeout_s
        self._label = label
        self._schema = Extraction.model_json_schema()

    @property
    def name(self) -> str:
        return f"{self._label}:{self._model}"

    async def extract(self, text: str, channel: str) -> ModelCall:
        payload = {
            "model": self._model,
            "messages": [
                {"role": "system", "content": self._system},
                {"role": "user", "content": user_prompt(text, channel)},
            ],
            "temperature": 0.0,
            "max_tokens": MAX_OUTPUT_TOKENS,
            "logprobs": True,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "extraction", "schema": self._schema, "strict": True},
            },
        }
        started = time.perf_counter()
        try:
            resp = await self._client.post(
                self._url, json=payload, headers=self._headers, timeout=self._timeout_s
            )
            resp.raise_for_status()
        except httpx.TimeoutException:
            return self._failed(FailureKind.TIMEOUT, f"> {self._timeout_s}s", started)
        except httpx.HTTPError as exc:
            return self._failed(FailureKind.PROVIDER_ERROR, str(exc)[:300], started)
        latency = time.perf_counter() - started
        body = resp.json()
        choice = body["choices"][0]
        raw = choice["message"].get("content") or ""
        usage = body.get("usage") or {}
        extraction, failure, detail = parse_extraction(raw)
        return ModelCall(
            system=self.name,
            model=self._model,
            raw=raw,
            extraction=extraction,
            failure=failure,
            failure_detail=detail,
            latency_s=latency,
            input_tokens=int(usage.get("prompt_tokens", 0)),
            output_tokens=int(usage.get("completion_tokens", 0)),
            cost_usd=zero_cost(),
            mean_logprob=mean_logprob(choice),
        )

    def _failed(self, kind: FailureKind, detail: str, started: float) -> ModelCall:
        return ModelCall(
            system=self.name,
            model=self._model,
            raw="",
            extraction=None,
            failure=kind,
            failure_detail=detail,
            latency_s=time.perf_counter() - started,
            input_tokens=0,
            output_tokens=0,
            cost_usd=zero_cost(),
        )
