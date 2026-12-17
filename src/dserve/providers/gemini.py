"""Gemini extractor: the teacher and the API baseline.

Structured output is requested with a JSON schema derived from ``Extraction``; the response is still
validated by Pydantic, because the provider enforces only a subset of JSON Schema (no ``pattern``).
"""

from __future__ import annotations

import asyncio
import time
from typing import Any, Final

from google import genai
from google.genai import errors as genai_errors
from google.genai import types

from dserve.providers.base import FailureKind, ModelCall, parse_extraction, zero_cost
from dserve.providers.pricing import PriceBook
from dserve.task.catalog import Catalog
from dserve.task.prompt import system_prompt, user_prompt
from dserve.task.schema import Extraction

RETRYABLE_STATUS: Final = frozenset({429, 500, 502, 503, 504})
MAX_ATTEMPTS: Final = 4
BACKOFF_BASE_S: Final = 1.0

# Keys Gemini's response_json_schema accepts (python-genai GenerateContentConfig docstring).
_SUPPORTED_SCHEMA_KEYS: Final = frozenset(
    {
        "$id", "$defs", "$ref", "$anchor", "type", "format", "title", "description", "enum", "items",
        "prefixItems", "minItems", "maxItems", "minimum", "maximum", "anyOf", "oneOf", "properties",
        "additionalProperties", "required", "propertyOrdering",
    }
)  # fmt: skip


def _sanitize(node: Any) -> Any:
    if isinstance(node, dict):
        out: dict[str, Any] = {}
        for key, value in node.items():
            if key in {"properties", "$defs"}:  # maps of name -> schema, not schema keywords
                out[key] = {name: _sanitize(sub) for name, sub in value.items()}
            elif key in _SUPPORTED_SCHEMA_KEYS:
                out[key] = _sanitize(value)
        return out
    if isinstance(node, list):
        return [_sanitize(v) for v in node]
    return node


def response_schema() -> dict[str, Any]:
    schema: dict[str, Any] = _sanitize(Extraction.model_json_schema())
    # Ask for every field so the model never relies on defaults it cannot see.
    schema["required"] = list(schema["properties"])
    return schema


def make_client(api_key: str | None, project: str | None, location: str) -> genai.Client:
    """AI Studio key, or Vertex AI with Application Default Credentials."""
    if api_key:
        return genai.Client(api_key=api_key)
    if project:
        return genai.Client(vertexai=True, project=project, location=location)
    raise ValueError("set GEMINI_API_KEY, or GOOGLE_CLOUD_PROJECT for Vertex AI")


class GeminiExtractor:
    def __init__(
        self,
        client: genai.Client,
        model: str,
        catalog: Catalog,
        prices: PriceBook,
        *,
        thinking_level: str = "minimal",
        timeout_s: float = 30.0,
    ) -> None:
        self._client = client
        self._model = model
        self._prices = prices
        self._timeout_s = timeout_s
        self._config = types.GenerateContentConfig(
            system_instruction=system_prompt(catalog),
            temperature=0.0,
            response_mime_type="application/json",
            response_json_schema=response_schema(),
            thinking_config=types.ThinkingConfig(thinking_level=types.ThinkingLevel[thinking_level.upper()]),
        )

    @property
    def name(self) -> str:
        return f"gemini:{self._model}"

    async def extract(self, text: str, channel: str) -> ModelCall:
        started = time.perf_counter()
        last_error = ""
        for attempt in range(MAX_ATTEMPTS):
            try:
                response = await asyncio.wait_for(
                    self._client.aio.models.generate_content(
                        model=self._model, contents=user_prompt(text, channel), config=self._config
                    ),
                    timeout=self._timeout_s,
                )
            except TimeoutError:
                return self._failed(FailureKind.TIMEOUT, f"> {self._timeout_s}s", started)
            except genai_errors.APIError as exc:
                last_error = f"{exc.code}: {exc.message}"
                if exc.code not in RETRYABLE_STATUS or attempt == MAX_ATTEMPTS - 1:
                    return self._failed(FailureKind.PROVIDER_ERROR, last_error, started)
                await asyncio.sleep(BACKOFF_BASE_S * 2**attempt)
                continue
            return self._finish(response, started)
        return self._failed(FailureKind.PROVIDER_ERROR, last_error, started)

    def _finish(self, response: types.GenerateContentResponse, started: float) -> ModelCall:
        latency = time.perf_counter() - started
        raw = response.text or ""
        meta = response.usage_metadata
        input_tokens = (meta.prompt_token_count or 0) if meta else 0
        cached = (meta.cached_content_token_count or 0) if meta else 0
        output_tokens = ((meta.candidates_token_count or 0) + (meta.thoughts_token_count or 0)) if meta else 0
        extraction, failure, detail = parse_extraction(raw)
        return ModelCall(
            system=self.name,
            model=self._model,
            raw=raw,
            extraction=extraction,
            failure=failure,
            failure_detail=detail,
            latency_s=latency,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost_usd=self._prices.api_cost(self._model, input_tokens, output_tokens, cached),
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
