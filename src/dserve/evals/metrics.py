"""Aggregate metrics for one system on one split, with uncertainty.

Gold sets are small (tens of examples per split), so every accuracy is reported with a 95% bootstrap
interval: a 3-point gap between two systems on 70 examples is usually noise, and the table says so.
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal
from typing import Final

from dserve.data.gold import GoldExample, GradedField
from dserve.evals.grade import Grade
from dserve.providers.base import ModelCall

BOOTSTRAP_SAMPLES: Final = 2000
BOOTSTRAP_SEED: Final = 7
PER_THOUSAND: Final = 1000


@dataclass(frozen=True, slots=True)
class Interval:
    value: float
    low: float
    high: float


@dataclass(frozen=True, slots=True)
class Summary:
    n: int
    valid_rate: float
    fully_correct: Interval
    field_accuracy: dict[GradedField, float]
    injection_precision: float | None
    injection_recall: float | None
    latency_p50_s: float
    latency_p95_s: float
    cost_total_usd: Decimal
    cost_per_1k_usd: Decimal
    mean_input_tokens: float
    mean_output_tokens: float
    by_language: dict[str, float]
    by_source: dict[str, float]


def percentile(values: Sequence[float], q: float) -> float:
    """Nearest-rank percentile: the value at least q% of observations are at or below."""
    if not values:
        return math.nan
    ordered = sorted(values)
    rank = max(1, math.ceil(q / 100 * len(ordered)))
    return ordered[rank - 1]


def bootstrap(
    successes: Sequence[bool], *, samples: int = BOOTSTRAP_SAMPLES, seed: int = BOOTSTRAP_SEED
) -> Interval:
    n = len(successes)
    if n == 0:
        return Interval(math.nan, math.nan, math.nan)
    rng = random.Random(seed)
    point = sum(successes) / n
    means = sorted(sum(rng.choices(successes, k=n)) / n for _ in range(samples))
    return Interval(point, means[int(0.025 * samples)], means[int(0.975 * samples) - 1])


def _rate(flags: Sequence[bool]) -> float:
    return sum(flags) / len(flags) if flags else math.nan


def summarize(golds: Sequence[GoldExample], calls: Sequence[ModelCall], grades: Sequence[Grade]) -> Summary:
    if not (len(golds) == len(calls) == len(grades)):
        raise ValueError("golds, calls and grades must align")
    n = len(grades)
    field_accuracy = {
        f: _rate([g.fields[f] for g in grades if f in g.fields])
        for f in GradedField
        if any(f in g.fields for g in grades)
    }

    flagged = [c.extraction is not None and c.extraction.injection_suspected for c in calls]
    actual = [g.expected.injection_suspected for g in golds]
    tp = sum(f and a for f, a in zip(flagged, actual, strict=True))
    precision = tp / sum(flagged) if any(flagged) else None
    recall = tp / sum(actual) if any(actual) else None

    def grouped(key: str) -> dict[str, float]:
        groups: dict[str, list[bool]] = {}
        for gold, grade_ in zip(golds, grades, strict=True):
            label = gold.expected.language.value if key == "language" else gold.source
            groups.setdefault(label, []).append(grade_.fully_correct)
        return {k: _rate(v) for k, v in sorted(groups.items())}

    latencies = [c.latency_s for c in calls]
    cost = sum((c.cost_usd for c in calls), Decimal(0))
    return Summary(
        n=n,
        valid_rate=_rate([g.valid for g in grades]),
        fully_correct=bootstrap([g.fully_correct for g in grades]),
        field_accuracy=field_accuracy,
        injection_precision=precision,
        injection_recall=recall,
        latency_p50_s=percentile(latencies, 50),
        latency_p95_s=percentile(latencies, 95),
        cost_total_usd=cost,
        cost_per_1k_usd=(cost / n * PER_THOUSAND) if n else Decimal(0),
        mean_input_tokens=sum(c.input_tokens for c in calls) / n if n else 0.0,
        mean_output_tokens=sum(c.output_tokens for c in calls) / n if n else 0.0,
        by_language=grouped("language"),
        by_source=grouped("source"),
    )
