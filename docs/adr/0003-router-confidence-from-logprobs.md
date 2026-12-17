# ADR-0003: Router confidence comes from token log-probabilities

Status: proposed (2026-12-17); decided with dev data in week 4

## Context
The router sends a message to Gemini when the student may be wrong. Self-reported confidence ("confidence": 0.93)
is poorly calibrated in small models and is trained to imitate the teacher's number, so it is not in the schema.

## Decision
- The student is served with logprobs on (`OpenAICompatExtractor` records `mean_logprob`).
- Candidate signals, compared on dev by how well they rank wrong outputs below right ones (AUROC): mean token
  logprob; minimum logprob over value tokens (SKU, quantity, intent); invalid output or a SKU outside the catalog
  (always escalate).
- τ is chosen on dev from the accuracy-vs-escalation curve, at the cheapest point whose accuracy CI overlaps
  Gemini's. Test is run once with τ fixed.

## Consequences
The router row costs one Gemini call for each escalated message plus the student's cost for all of them; the
escalation rate is reported next to it.
