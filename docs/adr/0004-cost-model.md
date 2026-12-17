# ADR-0004: Cost is per request at a stated load, with a break-even rate

Status: accepted (2026-12-17)

## Context
API cost is per token. Self-hosted cost is per GPU-hour, independent of how many requests arrive. A single
"10× cheaper" number is true at one traffic level and false at another.

## Decision
- API cost per request = tokens × list price (`config/pricing.yaml`), computed from the provider's usage metadata.
  Caching discounts count only when the provider reports cached tokens.
- Self-hosted cost per request = GPU $/hour ÷ requests per hour sustained at the p95 latency budget, measured by
  the load test on the deployed endpoint. Idle time and cold starts are reported separately.
- The report states the break-even rate: requests per hour above which the self-hosted model is cheaper than the
  API. With a ~1.6k-token prompt at flash-lite prices (~$0.00063/request uncached), an assumed $0.80/h GPU breaks
  even at roughly 1,300 requests/hour; the measured figures replace these assumptions.

## Consequences
The README shows cost at the measured throughput and the break-even rate. Scale-to-zero trades idle cost for cold
starts; both are measured.
