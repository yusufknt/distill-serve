"""Command line: ``dserve gold-stats | eval | gen``."""

from __future__ import annotations

import argparse
import asyncio
import sys
from collections import Counter
from collections.abc import Sequence

import httpx

from dserve.data.gold import Split, load_gold_dir
from dserve.datagen.pipeline import LeakGuard, process, sample_specs, write_outputs
from dserve.datagen.writer import GeminiWriter
from dserve.evals.runner import evaluate, write_result
from dserve.providers.base import Extractor
from dserve.providers.gemini import GeminiExtractor, make_client
from dserve.providers.openai_compat import OpenAICompatExtractor
from dserve.providers.pricing import load_prices
from dserve.settings import Settings
from dserve.task.catalog import load_catalog
from dserve.task.prompt import prompt_fingerprint


def _gold_stats(settings: Settings) -> int:
    catalog = load_catalog(settings.catalog_path)
    golds = load_gold_dir(settings.gold_dir)
    unknown = {
        f"{g.id}:{line.sku}"
        for g in golds
        for line in g.expected.line_items
        if line.sku not in catalog.skus()
    }
    if unknown:
        print(f"gold lines name SKUs missing from the catalog: {sorted(unknown)}", file=sys.stderr)
        return 1
    print(f"{len(golds)} gold examples, prompt {prompt_fingerprint(catalog)}")
    for split in Split:
        part = [g for g in golds if g.split == split]
        langs = Counter(g.expected.language.value for g in part)
        sources = Counter(g.source for g in part)
        intents = Counter(g.expected.intent.value for g in part)
        injections = sum(g.expected.injection_suspected for g in part)
        reviewed = sum(g.reviewed for g in part)
        print(f"\n{split.value}: {len(part)}  reviewed {reviewed}/{len(part)}  injection {injections}")
        print(f"  language {dict(langs)}")
        print(f"  source   {dict(sources)}")
        print(f"  intent   {dict(intents.most_common())}")
    return 0


def _build_extractor(args: argparse.Namespace, settings: Settings, http: httpx.AsyncClient) -> Extractor:
    catalog = load_catalog(settings.catalog_path)
    if args.system == "gemini":
        client = make_client(
            settings.gemini_api_key, settings.google_cloud_project, settings.google_cloud_location
        )
        return GeminiExtractor(
            client,
            args.model or settings.baseline_model,
            catalog,
            load_prices(settings.pricing_path),
            thinking_level=args.thinking,
        )
    return OpenAICompatExtractor(
        http,
        args.base_url or settings.student_base_url,
        args.model or settings.student_model,
        catalog,
        api_key=settings.student_api_key,
    )


async def _eval(args: argparse.Namespace, settings: Settings) -> int:
    catalog = load_catalog(settings.catalog_path)
    split = Split(args.split)
    golds = load_gold_dir(settings.gold_dir, split)
    if args.limit:
        golds = golds[: args.limit]
    async with httpx.AsyncClient() as http:
        extractor = _build_extractor(args, settings, http)
        calls, grades, summary = await evaluate(extractor, golds, concurrency=args.concurrency)
    path = write_result(
        settings.results_dir,
        system=extractor.name,
        split=split.value,
        prompt=prompt_fingerprint(catalog),
        gold_files=sorted(settings.gold_dir.glob("*.yaml")),
        golds=golds,
        calls=calls,
        grades=grades,
        summary=summary,
        smoke=False,
    )
    fc = summary.fully_correct
    print(f"{extractor.name} on {split.value} (n={summary.n})")
    print(f"  fully correct   {fc.value:.1%}  [95% CI {fc.low:.1%}–{fc.high:.1%}]")
    print(f"  valid output    {summary.valid_rate:.1%}")
    for field, acc in summary.field_accuracy.items():
        print(f"  {field.value:<15} {acc:.1%}")
    print(f"  by language     { {k: f'{v:.0%}' for k, v in summary.by_language.items()} }")
    print(f"  latency p50/p95 {summary.latency_p50_s * 1000:.0f} / {summary.latency_p95_s * 1000:.0f} ms")
    print(f"  cost / 1k req   ${summary.cost_per_1k_usd:.4f}")
    print(f"  wrote {path}")
    return 0


async def _gen(args: argparse.Namespace, settings: Settings) -> int:
    catalog = load_catalog(settings.catalog_path)
    client = make_client(
        settings.gemini_api_key, settings.google_cloud_project, settings.google_cloud_location
    )
    teacher = GeminiExtractor(
        client,
        settings.teacher_model,
        catalog,
        load_prices(settings.pricing_path),
        thinking_level=settings.teacher_thinking,
        timeout_s=settings.teacher_timeout_s,
    )
    guard = LeakGuard(g.text for g in load_gold_dir(settings.gold_dir))
    writer = GeminiWriter(client, settings.writer_model)
    specs = sample_specs(args.n, seed=args.seed, catalog=catalog)
    out_dir = settings.synth_dir / args.name
    reasons: Counter[str] = Counter()
    accepted = rejected = 0
    # Chunks are written as they finish, so an interrupted run keeps everything done so far.
    for start in range(0, len(specs), args.chunk):
        chunk = specs[start : start + args.chunk]
        outcomes = await process(
            chunk, writer=writer, teacher=teacher, guard=guard, concurrency=args.concurrency
        )
        a, r = write_outputs(outcomes, catalog, out_dir, append=start > 0)
        accepted, rejected = accepted + a, rejected + r
        reasons.update(reason for o in outcomes for reason in o.reasons)
        print(f"[{start + len(chunk)}/{len(specs)}] accepted {accepted}, rejected {rejected}", flush=True)
    print(f"accepted {accepted}, rejected {rejected} {dict(reasons)} -> {out_dir}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="dserve")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("gold-stats", help="validate the gold sets and print their composition")

    ev = sub.add_parser("eval", help="score one system on a gold split")
    ev.add_argument("--system", choices=["gemini", "openai"], required=True)
    ev.add_argument("--split", choices=[s.value for s in Split], default=Split.DEV.value)
    ev.add_argument("--model", default="")
    ev.add_argument("--base-url", default="")
    ev.add_argument("--thinking", default="minimal")
    ev.add_argument("--concurrency", type=int, default=8)
    ev.add_argument("--limit", type=int, default=0)

    gen = sub.add_parser("gen", help="generate synthetic training data (spec-first, teacher-filtered)")
    gen.add_argument("--n", type=int, required=True)
    gen.add_argument("--seed", type=int, default=1)
    gen.add_argument("--name", default="v1")
    gen.add_argument("--concurrency", type=int, default=8)
    gen.add_argument("--chunk", type=int, default=200)

    args = parser.parse_args(argv)
    settings = Settings()
    if args.command == "gold-stats":
        return _gold_stats(settings)
    if args.command == "eval":
        return asyncio.run(_eval(args, settings))
    return asyncio.run(_gen(args, settings))


if __name__ == "__main__":
    raise SystemExit(main())
