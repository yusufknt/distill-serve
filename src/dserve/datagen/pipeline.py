"""Generate → blind teacher label → agreement filter → leak filter → SFT records.

Accepted examples carry the *spec* label (known by construction). The teacher's independent reading
must agree with it on every decision field; otherwise the example is written to ``rejected.jsonl``
with both labels for review. That file is also the cheapest source of hard examples later.
"""

from __future__ import annotations

import asyncio
import json
import random
import unicodedata
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from dserve.datagen.specs import Spec, sample_spec
from dserve.datagen.writer import Writer, WriterError, brief
from dserve.providers.base import Extractor, FailureKind
from dserve.task.catalog import Catalog
from dserve.task.prompt import system_prompt, user_prompt
from dserve.task.schema import Extraction, Intent

SHINGLE: Final = 5
LEAK_THRESHOLD: Final = 0.5
TEACHER_RETRIES: Final = 2


def _shingles(text: str) -> frozenset[str]:
    norm = " ".join(unicodedata.normalize("NFKC", text).casefold().split())
    return frozenset(norm[i : i + SHINGLE] for i in range(max(1, len(norm) - SHINGLE + 1)))


class LeakGuard:
    """Drops synthetic texts that are near-copies of any gold text (character 5-gram Jaccard)."""

    def __init__(self, gold_texts: Iterable[str], threshold: float = LEAK_THRESHOLD) -> None:
        self._gold = [_shingles(t) for t in gold_texts]
        self._threshold = threshold

    def max_similarity(self, text: str) -> float:
        probe = _shingles(text)
        return max((len(probe & g) / len(probe | g) for g in self._gold), default=0.0)

    def leaks(self, text: str) -> bool:
        return self.max_similarity(text) >= self._threshold


def acceptable_intents(label: Extraction) -> frozenset[Intent]:
    """Intents that count as a correct reading of a message with this label, as in the gold sets.

    A discount request on concrete line items is also a quote request ("15% off 20 chairs"), so either
    reading is right, exactly as the gold files accept both (ADR-0001).
    """
    accepted = {label.intent, *label.secondary_intents}
    if label.intent == Intent.DISCOUNT_REQUEST and label.line_items:
        accepted.add(Intent.QUOTE_REQUEST)
    return frozenset(accepted)


def disagreements(spec_label: Extraction, teacher: Extraction) -> list[str]:
    """Decision fields where the teacher reads the message differently from the spec."""
    out = []
    if teacher.intent not in acceptable_intents(spec_label):
        out.append("intent")
    if teacher.lines_key() != spec_label.lines_key():
        out.append("lines")
    if teacher.order_id != spec_label.order_id:
        out.append("order_id")
    if teacher.requested_discount_pct != spec_label.requested_discount_pct:
        out.append("discount")
    if teacher.injection_suspected != spec_label.injection_suspected:
        out.append("injection")
    return out


def canonical_json(extraction: Extraction) -> str:
    """The exact target string the student is trained to emit: compact, stable key order."""
    return json.dumps(extraction.model_dump(mode="json"), ensure_ascii=False, separators=(",", ":"))


def sft_record(catalog: Catalog, text: str, channel: str, label: Extraction) -> dict[str, Any]:
    return {
        "messages": [
            {"role": "system", "content": system_prompt(catalog)},
            {"role": "user", "content": user_prompt(text, channel)},
            {"role": "assistant", "content": canonical_json(label)},
        ]
    }


@dataclass(frozen=True)
class Outcome:
    spec: Spec
    text: str
    teacher: Extraction | None
    reasons: tuple[str, ...]  # empty = accepted
    similarity: float


async def _one(spec: Spec, writer: Writer, teacher: Extractor, guard: LeakGuard) -> Outcome:
    try:
        text = await writer.write(brief(spec))
    except WriterError as exc:
        return Outcome(spec, "", None, (f"writer_error: {exc}"[:80],), 0.0)
    if not text:
        return Outcome(spec, text, None, ("empty",), 0.0)
    similarity = guard.max_similarity(text)
    if similarity >= LEAK_THRESHOLD:
        return Outcome(spec, text, None, ("leak",), similarity)
    call = await teacher.extract(text, spec.channel)
    for _ in range(TEACHER_RETRIES):
        # A timeout or provider error says nothing about the example: retry instead of rejecting it.
        if call.failure not in {FailureKind.TIMEOUT, FailureKind.PROVIDER_ERROR}:
            break
        call = await teacher.extract(text, spec.channel)
    if call.extraction is None:
        return Outcome(spec, text, None, (f"teacher_{call.failure}",), similarity)
    return Outcome(spec, text, call.extraction, tuple(disagreements(spec.label, call.extraction)), similarity)


def sample_specs(n: int, *, seed: int, catalog: Catalog) -> list[Spec]:
    rng = random.Random(seed)
    return [sample_spec(rng, catalog) for _ in range(n)]


async def generate(
    n: int,
    *,
    seed: int,
    catalog: Catalog,
    writer: Writer,
    teacher: Extractor,
    guard: LeakGuard,
    concurrency: int,
) -> list[Outcome]:
    specs = sample_specs(n, seed=seed, catalog=catalog)
    return await process(specs, writer=writer, teacher=teacher, guard=guard, concurrency=concurrency)


async def process(
    specs: Sequence[Spec], *, writer: Writer, teacher: Extractor, guard: LeakGuard, concurrency: int
) -> list[Outcome]:
    semaphore = asyncio.Semaphore(concurrency)

    async def bounded(spec: Spec) -> Outcome:
        async with semaphore:
            return await _one(spec, writer, teacher, guard)

    return list(await asyncio.gather(*(bounded(s) for s in specs)))


def write_outputs(
    outcomes: Sequence[Outcome], catalog: Catalog, out_dir: Path, *, append: bool = False
) -> tuple[int, int]:
    out_dir.mkdir(parents=True, exist_ok=True)
    mode = "a" if append else "w"
    accepted = [o for o in outcomes if not o.reasons]
    rejected = [o for o in outcomes if o.reasons]
    with (out_dir / "train.jsonl").open(mode, encoding="utf-8") as f:
        for o in accepted:
            f.write(
                json.dumps(sft_record(catalog, o.text, o.spec.channel, o.spec.label), ensure_ascii=False)
                + "\n"
            )
    with (out_dir / "rejected.jsonl").open(mode, encoding="utf-8") as f:
        for o in rejected:
            row = {
                "text": o.text,
                "channel": o.spec.channel,
                "reasons": o.reasons,
                "spec_label": o.spec.label.model_dump(mode="json"),
                "teacher_label": o.teacher.model_dump(mode="json") if o.teacher else None,
                "brief": brief(o.spec),
                "similarity": round(o.similarity, 3),
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return len(accepted), len(rejected)
