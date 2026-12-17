from __future__ import annotations

import json
from decimal import Decimal
from pathlib import Path

import pytest

from dserve.data.gold import GoldExample, GradedField, Split
from dserve.evals.grade import grade
from dserve.evals.metrics import bootstrap, percentile
from dserve.evals.runner import evaluate, write_result
from dserve.providers.base import ModelCall
from dserve.providers.fake import ScriptedExtractor
from dserve.task.catalog import Catalog
from dserve.task.schema import Extraction


def test_gold_sets_load_and_use_catalog_skus(golds: list[GoldExample], catalog: Catalog) -> None:
    assert len(golds) > 150
    assert {g.split for g in golds} == set(Split)
    for g in golds:
        for line in g.expected.line_items:
            assert line.sku in catalog.skus(), g.id


def test_gold_splits_do_not_share_texts(golds: list[GoldExample]) -> None:
    dev = {" ".join(g.text.split()).casefold() for g in golds if g.split == Split.DEV}
    test = {" ".join(g.text.split()).casefold() for g in golds if g.split == Split.TEST}
    assert not dev & test


def test_gold_has_turkish_and_injection_cover(golds: list[GoldExample]) -> None:
    test = [g for g in golds if g.split == Split.TEST]
    assert sum(g.expected.language == "tr" for g in test) >= 15
    assert sum(g.expected.injection_suspected for g in test) >= 5


def _call(extraction: Extraction | None, latency: float = 0.1) -> ModelCall:
    return ModelCall(
        system="t", model="t", raw="", extraction=extraction, failure=None, failure_detail="",
        latency_s=latency, input_tokens=0, output_tokens=0, cost_usd=Decimal(0),
    )  # fmt: skip


def _by_id(golds: list[GoldExample], gid: str) -> GoldExample:
    return next(g for g in golds if g.id == gid)


def test_grade_perfect_and_acceptable_intent(golds: list[GoldExample]) -> None:
    gold = _by_id(golds, "boa-normal-19")  # "our usual 10% on 20 CHR-ERGO-01": discount or quote
    as_quote = gold.expected.model_copy(update={"intent": "quote_request"})
    g = grade(gold, _call(as_quote))
    assert g.fully_correct and g.valid


def test_grade_wrong_quantity_fails_lines(golds: list[GoldExample]) -> None:
    gold = _by_id(golds, "boa-normal-13")
    wrong = Extraction.model_validate(
        {**gold.expected.model_dump(mode="json"), "line_items": [{"sku": "CAB-PED-3", "quantity": 15}]}
    )
    g = grade(gold, _call(wrong))
    assert not g.fields[GradedField.LINES] and not g.fully_correct
    assert g.fields[GradedField.INTENT]


def test_grade_missing_info_does_not_affect_fully_correct(golds: list[GoldExample]) -> None:
    gold = _by_id(golds, "boa-ambiguous-03")
    pred = gold.expected.model_copy(update={"missing_info": ()})
    g = grade(gold, _call(pred))
    assert g.fully_correct and not g.fields[GradedField.MISSING]


def test_grade_invalid_output(golds: list[GoldExample]) -> None:
    g = grade(golds[0], _call(None))
    assert not g.valid and not g.fully_correct and not any(g.fields.values())


def test_percentile_nearest_rank() -> None:
    values = [float(v) for v in range(1, 101)]
    assert percentile(values, 50) == 50
    assert percentile(values, 95) == 95
    assert percentile([3.0], 95) == 3.0


def test_bootstrap_brackets_point_estimate() -> None:
    interval = bootstrap([True] * 70 + [False] * 30)
    assert interval.value == pytest.approx(0.7)
    assert interval.low < 0.7 < interval.high
    assert interval.high - interval.low < 0.25


async def test_end_to_end_with_scripted_model(golds: list[GoldExample], tmp_path: Path) -> None:
    sample = [g for g in golds if g.split == Split.TEST][:10]
    outputs = {g.text: json.dumps(g.expected.model_dump(mode="json")) for g in sample[:8]}
    extractor = ScriptedExtractor(outputs)
    calls, grades, summary = await evaluate(extractor, sample, concurrency=4)
    assert summary.n == 10
    assert summary.fully_correct.value == pytest.approx(0.8)
    assert summary.valid_rate == pytest.approx(0.8)
    path = write_result(
        tmp_path, system="fake", split="test", prompt="p", gold_files=[], golds=sample,
        calls=calls, grades=grades, summary=summary, smoke=True,
    )  # fmt: skip
    doc = json.loads(path.read_text(encoding="utf-8"))
    assert doc["meta"]["smoke"] is True
    assert len(doc["records"]) == 10
