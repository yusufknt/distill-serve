# CLAUDE.md

Distill business-ops-agent's Gemini extraction call (intent + SKU/quantity/order/discount, EN/TR) into a small
self-hosted model, route uncertain cases back to Gemini, and measure accuracy/latency/cost. Plan and status:
`docs/PLAN.md` (read first when resuming). Decisions: `docs/adr/`.

## Commands (uv; on Windows without make, run the uv commands directly)
- `uv sync` · `make check` = ruff + ruff format --check + `mypy --strict` + pytest. Must pass before every commit.
- `uv run dserve gold-stats` validates gold files. `dserve eval --system gemini|openai --split dev|test`.
- `dserve gen --n N --name NAME` writes `data/synth/NAME/{train,rejected}.jsonl`.

## Rules
- Gold labels (`data/gold/*.yaml`) are written by humans. Never fill or "fix" them from model output; propose
  changes and let the owner review. A text may appear in only one gold file/split.
- `test` split is for final reported numbers. Tune prompts and router thresholds on `dev` only.
- One prompt (`task/prompt.py`) for every system. Changing it: bump `PROMPT_VERSION`, re-run baselines.
- Prompt rules and gold labels change together (ADR-0001).
- Money is `Decimal`. Unknown model price raises; never report cost 0 silently.
- Tests use fakes and `httpx.MockTransport`; no network in `make check`.
- Secrets only from env / `.env` (see `.env.example`).
