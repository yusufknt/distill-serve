"""Run one extractor over a gold split and write a self-describing result file.

A result file records what produced it (system, prompt fingerprint, gold-file hashes, git commit) so
a number in the README can always be traced back to the run, and a run on a changed gold set or
prompt cannot be mistaken for a comparable one.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import hashlib
import json
import subprocess
from collections.abc import Sequence
from dataclasses import asdict
from decimal import Decimal
from pathlib import Path
from typing import Any

from dserve.data.gold import GoldExample
from dserve.evals.grade import Grade, grade
from dserve.evals.metrics import Summary, summarize
from dserve.providers.base import Extractor, ModelCall


async def run_split(
    extractor: Extractor, golds: Sequence[GoldExample], *, concurrency: int
) -> list[ModelCall]:
    semaphore = asyncio.Semaphore(concurrency)

    async def one(gold: GoldExample) -> ModelCall:
        async with semaphore:
            return await extractor.extract(gold.text, gold.channel)

    return list(await asyncio.gather(*(one(g) for g in golds)))


def file_digest(paths: Sequence[Path]) -> dict[str, str]:
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest()[:16] for p in sorted(paths)}


def git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],  # noqa: S607 - developer tool on PATH
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    return out.stdout.strip()


def _jsonable(value: Any) -> Any:
    if isinstance(value, Decimal):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_jsonable(v) for v in value]
    return value


def write_result(
    out_dir: Path,
    *,
    system: str,
    split: str,
    prompt: str,
    gold_files: Sequence[Path],
    golds: Sequence[GoldExample],
    calls: Sequence[ModelCall],
    grades: Sequence[Grade],
    summary: Summary,
    smoke: bool,
) -> Path:
    stamp = dt.datetime.now(dt.UTC).strftime("%Y%m%dT%H%M%SZ")
    safe_system = system.replace(":", "_").replace("/", "_")
    path = out_dir / f"{stamp}_{safe_system}_{split}.json"
    records = [
        {
            "id": gold.id,
            "text": gold.text,
            "expected": gold.expected.model_dump(mode="json"),
            "predicted": call.extraction.model_dump(mode="json") if call.extraction else None,
            "raw": call.raw,
            "failure": call.failure,
            "failure_detail": call.failure_detail,
            "fields": {str(k): v for k, v in g.fields.items()},
            "fully_correct": g.fully_correct,
            "latency_s": round(call.latency_s, 4),
            "input_tokens": call.input_tokens,
            "output_tokens": call.output_tokens,
            "cost_usd": str(call.cost_usd),
            "mean_logprob": call.mean_logprob,
        }
        for gold, call, g in zip(golds, calls, grades, strict=True)
    ]
    doc = {
        "meta": {
            "system": system,
            "split": split,
            "prompt": prompt,
            "gold_files": file_digest(gold_files),
            "git_commit": git_commit(),
            "created_at": stamp,
            # A fake-model run proves the plumbing only; the report refuses to show it as a result.
            "smoke": smoke,
        },
        "summary": _jsonable(asdict(summary)),
        "records": records,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


async def evaluate(
    extractor: Extractor, golds: Sequence[GoldExample], *, concurrency: int
) -> tuple[list[ModelCall], list[Grade], Summary]:
    calls = await run_split(extractor, golds, concurrency=concurrency)
    grades = [grade(g, c) for g, c in zip(golds, calls, strict=True)]
    return calls, grades, summarize(golds, calls, grades)
