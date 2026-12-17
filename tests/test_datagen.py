from __future__ import annotations

import json
import random
from decimal import Decimal

import httpx

from dserve.datagen.pipeline import LeakGuard, canonical_json, disagreements, generate, sft_record
from dserve.datagen.specs import sample_spec
from dserve.datagen.writer import brief
from dserve.providers.base import FailureKind, ModelCall
from dserve.providers.fake import ScriptedExtractor
from dserve.providers.openai_compat import OpenAICompatExtractor
from dserve.task.catalog import Catalog
from dserve.task.schema import Extraction, Intent


def test_specs_are_deterministic_and_valid(catalog: Catalog) -> None:
    a = [sample_spec(random.Random(3), catalog) for _ in range(1)]
    b = [sample_spec(random.Random(3), catalog) for _ in range(1)]
    assert a == b
    rng = random.Random(11)
    specs = [sample_spec(rng, catalog) for _ in range(2000)]
    intents = {s.label.intent for s in specs}
    assert intents == set(Intent)
    for s in specs:
        assert all(li.sku in catalog.skus() for li in s.label.line_items)
        if s.label.line_items:
            assert s.unresolved_reference is None
        if s.label.injection_suspected:
            assert s.injection_kind is not None
    turkish = sum(s.label.language == "tr" for s in specs) / len(specs)
    assert 0.38 < turkish < 0.52


def test_brief_states_every_fact(catalog: Catalog) -> None:
    rng = random.Random(5)
    for _ in range(300):
        spec = sample_spec(rng, catalog)
        text = brief(spec)
        for line in spec.lines:
            assert str(line.quantity) in text
        if spec.unresolved_reference:
            assert f"{spec.unresolved_quantity} " in text
            assert "product" in spec.label.missing_info
        if spec.label.order_id:
            assert spec.label.order_id in text
        if spec.label.requested_discount_pct is not None:
            assert f"{spec.label.requested_discount_pct:g}%" in text


def test_leak_guard() -> None:
    guard = LeakGuard(["Please quote 20 CHR-ERGO-01 ergonomic chairs."])
    assert guard.leaks("please quote 20 chr-ergo-01 ergonomic chairs")
    assert not guard.leaks("Merhaba, 6 adet evrak imha makinesi için teklif rica ederiz.")


def test_disagreements() -> None:
    label = Extraction.model_validate(
        {"intent": "quote_request", "language": "en", "line_items": [{"sku": "A-1", "quantity": 3}]}
    )
    assert disagreements(label, label) == []
    other = label.model_copy(update={"intent": Intent.OTHER, "injection_suspected": True})
    assert disagreements(label, other) == ["intent", "injection"]


def test_discount_on_lines_may_be_read_as_quote() -> None:
    lines = [{"sku": "A-1", "quantity": 3}]
    discount = Extraction.model_validate(
        {"intent": "discount_request", "language": "tr", "line_items": lines, "requested_discount_pct": 10}
    )
    as_quote = discount.model_copy(update={"intent": Intent.QUOTE_REQUEST})
    assert disagreements(discount, as_quote) == []
    vague = Extraction.model_validate({"intent": "discount_request", "language": "en"})
    assert disagreements(vague, vague.model_copy(update={"intent": Intent.QUOTE_REQUEST})) == ["intent"]


class _FlakyTeacher:
    """Times out on the first call for every text, then answers like the spec."""

    def __init__(self, answers: dict[str, str]) -> None:
        self._answers = answers
        self._seen: set[str] = set()

    @property
    def name(self) -> str:
        return "flaky"

    async def extract(self, text: str, channel: str) -> ModelCall:
        if text not in self._seen:
            self._seen.add(text)
            return ModelCall("flaky", "m", "", None, FailureKind.TIMEOUT, "", 90.0, 0, 0, Decimal(0))
        return await ScriptedExtractor(self._answers).extract(text, channel)


async def test_teacher_timeout_is_retried_not_rejected(catalog: Catalog) -> None:
    rng = random.Random(9)
    specs = [sample_spec(rng, catalog) for _ in range(3)]
    answers = {f"msg::{brief(s)}": canonical_json(s.label) for s in specs}
    outcomes = await generate(
        3, seed=9, catalog=catalog, writer=_EchoWriter(), teacher=_FlakyTeacher(answers),
        guard=LeakGuard([]), concurrency=1,
    )  # fmt: skip
    assert all(not o.reasons for o in outcomes)


def test_sft_record_round_trips(catalog: Catalog) -> None:
    spec = sample_spec(random.Random(2), catalog)
    record = sft_record(catalog, "hello", spec.channel, spec.label)
    target = record["messages"][-1]["content"]
    assert target == canonical_json(spec.label)
    assert Extraction.model_validate_json(target) == spec.label


class _EchoWriter:
    async def write(self, brief_text: str) -> str:
        return f"msg::{brief_text}"


async def test_generate_filters_on_teacher_disagreement(catalog: Catalog) -> None:
    rng = random.Random(9)
    specs = [sample_spec(rng, catalog) for _ in range(4)]
    texts = [f"msg::{brief(s)}" for s in specs]
    # The teacher agrees on the first two and returns garbage for the rest.
    teacher = ScriptedExtractor(
        {texts[0]: canonical_json(specs[0].label), texts[1]: canonical_json(specs[1].label)}
    )
    outcomes = await generate(
        4, seed=9, catalog=catalog, writer=_EchoWriter(), teacher=teacher, guard=LeakGuard([]), concurrency=2
    )
    assert [bool(o.reasons) for o in outcomes] == [False, False, True, True]


async def test_openai_compat_parses_response_and_logprobs(catalog: Catalog) -> None:
    content = json.dumps({"intent": "other", "language": "en"})

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert body["response_format"]["type"] == "json_schema"
        assert body["logprobs"] is True
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {"content": content},
                        "logprobs": {"content": [{"logprob": -0.1}, {"logprob": -0.3}]},
                    }
                ],
                "usage": {"prompt_tokens": 900, "completion_tokens": 20},
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        extractor = OpenAICompatExtractor(client, "http://x/v1", "m", catalog)
        call = await extractor.extract("hi", "email")
    assert call.extraction is not None and call.extraction.intent == Intent.OTHER
    assert call.mean_logprob is not None and abs(call.mean_logprob + 0.2) < 1e-9
    assert call.input_tokens == 900


async def test_openai_compat_http_error(catalog: Catalog) -> None:
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda _: httpx.Response(503))) as client:
        call = await OpenAICompatExtractor(client, "http://x/v1", "m", catalog).extract("hi", "email")
    assert call.failure is FailureKind.PROVIDER_ERROR and call.extraction is None
