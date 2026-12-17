# Distill & Serve

> **The same extraction for a fraction of the cost, measured on a held-out set.**

[business-ops-agent](https://github.com/yusufknt/business-ops-agent) calls Gemini to read every inbound customer
message: classify the intent and extract SKUs, quantities, order ID and requested discount (EN/TR). This project
moves that call to a small open model that I fine-tune and serve myself, sends the cases it is unsure about back to
Gemini, and measures accuracy, latency and cost for all three setups on the same gold set.

## Results

<!-- RESULTS:BEGIN -->
| | Gemini (`gemini-3.5-flash-lite`) | Fine-tuned small model | Router |
|---|---|---|---|
| Fully correct, held-out test (95% CI) | pending | pending | pending |
| p95 latency | pending | pending | pending |
| Cost per 1,000 requests | pending | pending | pending |

*Numbers appear only from real runs (`results/*.json`, each stamped with the prompt hash, gold-file hashes and
commit). Fake-model runs are refused.*
<!-- RESULTS:END -->

**Fully correct** means every field the agent's policy uses is right: intent, line items (SKU and quantity, order
ignored), order ID, requested discount and the injection flag. The intent counts as right if it is one of the
intents the label accepts (*"15% off 20 chairs"* is both a discount and a quote request).

**The cost claim depends on traffic, and the report says where.** Gemini is billed per token: about $0.63 per
1,000 requests for this ~1.6k-token prompt before caching. A GPU is billed per hour whether it is busy or not. So
the self-hosted model is cheaper only above a break-even request rate. The report gives that rate from the
throughput measured in the load test (ADR-0004); it is not assumed.

## How it works

```mermaid
flowchart LR
  MSG[Inbound message] --> GW[Gateway<br/>OpenAI-compatible · cache · rate limit · cost]
  GW --> S[Student<br/>small model on vLLM]
  S -- confident --> OUT[Extraction]
  S -- low confidence / invalid --> G[Gemini]
  G --> OUT
  OUT --> AGENT[business-ops-agent<br/>policy gates unchanged]
  GW -.spans.-> OBS[(OpenTelemetry)]
```

1. **Gold set** (`data/gold/`, 173 examples, 68 in the test split, ~30% Turkish). Two parts: every unique message
   from business-ops-agent's 130 eval scenarios (108 texts after removing duplicates), and 65 messier hand-written
   messages: product names without SKUs, number words, Turkish thousand separators, signatures and quoted threads
   full of irrelevant numbers, corrections, quieter injections. No gold label comes from a model (ADR-0001).
2. **Training data** (`dserve gen`). The label is sampled first and Gemini writes a message that fits it, so the
   label is known by construction. The teacher then labels the message without seeing the spec; if it disagrees on
   any decision field, the example is set aside for review. Near-copies of gold texts are dropped (ADR-0002).
3. **Student**: LoRA on a 1–4B open model, trained on exactly the prompt and output format used in evaluation.
4. **Serving**: vLLM with schema-constrained decoding, plus a quantization comparison.
5. **Router**: confidence from the student's token log-probabilities, threshold calibrated on the dev split only
   (ADR-0003).
6. **Gateway, observability, MCP**: an OpenAI-compatible endpoint with tracing, exposed to the agent as an MCP tool.

Status and plan: [docs/PLAN.md](docs/PLAN.md). Decisions: [docs/adr/](docs/adr/).

## Run it

```bash
uv sync
uv run dserve gold-stats                      # validate the gold sets, print their composition
uv run dserve eval --system gemini --split dev # needs GEMINI_API_KEY or GOOGLE_CLOUD_PROJECT (.env)
uv run dserve gen --n 50 --name pilot          # synthetic data: data/synth/pilot/{train,rejected}.jsonl
uv run dserve eval --system openai --base-url http://localhost:8000/v1 --model <served-name>
make check                                     # ruff + mypy --strict + pytest (no network)
```

The test split is for final numbers only. Prompt changes and the router threshold are tuned on `dev`.

## Repository map

```
src/dserve/
  task/        Extraction schema, catalog, the one shared prompt
  data/        gold-set loader (compact YAML → typed examples)
  datagen/     spec sampler, writer brief, teacher filter, leak guard, SFT export
  providers/   Gemini, OpenAI-compatible (vLLM/Ollama), fakes, pricing
  evals/       deterministic grader, metrics with bootstrap CIs, result files
config/        catalog.yaml, pricing.yaml
data/gold/     boa.yaml (108), hand.yaml (65)
docs/          PLAN.md, adr/
```
