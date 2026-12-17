# ADR-0002: Spec-first synthetic data with a teacher agreement filter

Status: accepted (2026-12-17)

## Context
The usual distillation recipe has the teacher label unlabelled text. There is no unlabelled customer text here,
and teacher labels inherit teacher errors.

## Decision
1. Sample the label first (`datagen/specs.py`): intent mix, 45% Turkish, 1–3 lines, how each product is referred to
   (SKU, lower-case SKU, name only, both), quantity style (digits, words, thousands separator), discount, order ID,
   vague references, injections, signatures, quoted threads, self-corrections.
2. A writer model turns the spec into a message under a brief that forbids extra products, quantities and
   percentages.
3. The teacher (`gemini-3.8-flash`, medium thinking, the production prompt) labels the message blind. If it
   disagrees with the spec on any decision field, the example goes to `rejected.jsonl` with both labels.
4. Any text with character 5-gram Jaccard ≥ 0.5 to a gold text is dropped.
5. Training target = the spec label, serialized by `canonical_json`.

## Consequences
Labels are exact by construction, and the teacher's errors can only remove examples, not corrupt them. The filter
also removes genuinely hard examples on which the teacher fails; the rejection file is read to tell writer drift
from hard cases, and hard cases can be relabelled by hand and added back. The generated distribution is narrower
than reality; the hand-written gold set is there to show how much that matters.
