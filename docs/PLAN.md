# Plan

Goal: replace business-ops-agent's extraction call with a self-hosted small model where that is cheaper at equal
accuracy, and prove it with one table of measured numbers. Five weeks; each week ends with something that runs.

## Week 1: gold set, data, baseline (in progress)

- [x] Task schema matching the agent's `AnalysisResult` (message-only fields).
- [x] One prompt shared by every system; fingerprint stamped on every result.
- [x] Gold set: 108 boa texts + 65 hand-written, dev/test split fixed in the files.
- [x] Deterministic grader, bootstrap CIs, p50/p95, cost per 1k, self-describing result files.
- [x] Spec-first generator with teacher agreement filter and leak guard.
- [ ] **Review every gold label by hand** and set `reviewed: true` (owner: me, not a model).
- [x] Baseline on dev (2026-12-17, prompt extract-v2): `gemini-3.5-flash-lite` 94.3% fully correct
  [CI 89.5–98.1], p95 3.2 s, $0.95 / 1k requests (~2.2k input tokens).
- [ ] `gemini-3.8-flash` on dev for the teacher's ceiling.
- [x] Pilot (n=50): first run 41/50; the 9 rejections were filter bugs (teacher timeouts, discount-vs-quote
  intent rule stricter than gold). Fixed; rerun 50/50 accepted.
- [x] Full generation `v1` (n=3,000, seed 2, teacher gemini-3.8-flash): 2,961 accepted (98.7%). Rejected 39:
  intent 26, writer error 4, teacher timeout 3, lines 3, order_id 2, invalid JSON 1. Mix: 54% EN / 46% TR,
  248 injection, 374 discount. 2 duplicate texts: drop them when splitting train/val. High acceptance may mean
  the data is too easy: compare the student's dev errors with the hand-written set before adding harder briefs.

Exit: baseline numbers on dev; ≥2,000 accepted training examples; rejection rate and reasons recorded.

## Week 2: fine-tune

- Base models: Qwen 2.5/3 1.5B and 3B instruct (Turkish support decides between families).
- LoRA (QLoRA if memory needs it) on a rented GPU; the local 4 GB laptop GPU is for smoke tests only.
- Train on the same system prompt and the compact JSON target (`canonical_json`).
- Compare on dev: base model zero-shot vs fine-tuned, 1.5B vs 3B. Error analysis by field and language.
- DPO only if schema-valid output is still a problem after SFT (constrained decoding may make it unnecessary).

Exit: a student within the baseline's CI on dev, or a written reason why not.

## Week 3: serving

- vLLM, OpenAI-compatible, structured outputs on, logprobs on.
- Quantization: bf16 vs AWQ (and GGUF via llama.cpp for CPU): accuracy, p50/p95, throughput, memory.
- Deploy to one GPU target (Modal or Cloud Run GPU) with scale-to-zero; record cold-start time.
- Load test (k6 or Locust): throughput at p95 budget → feeds the cost model (ADR-0004).

Exit: public endpoint; accuracy of the deployed artifact equals the offline number.

## Week 4: router, gateway, observability

- Router: student first; Gemini when confidence < τ or output invalid. Calibrate τ on dev; report the
  accuracy/cost curve and the chosen point (ADR-0003).
- Gateway: OpenAI-compatible API, exact-match cache (semantic cache only if dev data shows repeats), per-key
  rate limit, cost per request.
- OpenTelemetry spans for every call; dashboard for p50/p95, cost, error rate, route share, confidence drift.

Exit: router row in the results table, measured on test once.

## Week 5: integration and proof

- MCP server exposing `extract_message`; business-ops-agent uses it behind its LLM port.
- Re-run business-ops-agent's eval with the router to show end-to-end decisions are unchanged.
- README table, demo GIF, live URL.

## Risks

| Risk | What I do about it |
|---|---|
| Gemini flash-lite is already cheap; self-hosting loses at low traffic | Report break-even rate, not a single multiplier |
| Gold set is small (68 test) | Bootstrap CIs; never claim a gap inside the CI |
| Student copies teacher mistakes | Gold labels are human; spec-first labels; teacher only filters |
| Overfitting the router threshold | Calibrate on dev only; test is run once per system |
| Synthetic text leaks gold phrasing | Leak guard (5-gram Jaccard) against all gold texts |
