# ADR-0001: Gold labels are written by hand, never by the teacher

Status: accepted (2026-12-17)

## Context
The student learns from Gemini. If the test labels also came from Gemini, the eval would measure agreement with
the teacher, and the teacher's own mistakes would score as correct for both. business-ops-agent's scenarios have
labels, but they are policy outcomes (AUTO / approval / escalate, expected lines only for 63 of 130), shaped by CRM
state and history rather than by the message text. They are also heavily duplicated: 130 scenarios hold 108 unique
texts, and one sentence appears 16 times.

## Decision
- Gold = every unique boa text, relabelled by hand for message-only extraction, plus a hand-written set of messier
  messages. All fields are labelled; `missing_info` and `language` are reported but not part of *fully correct*.
- The split is written into the files: boa `heldout/` texts are `test`; the hand set is split by id range. A text
  may appear only once across all gold files (enforced by the loader).
- Rules that were ambiguous while labelling became prompt rules (plain product name = base item; a recipient
  change is not injection; quoted threads are history; a percentage demanded inside an injection is still
  recorded, so the agent's policy sees the demand as well as the injection flag). Gold and prompt change together.
- `reviewed: true` is set only after a human has read the label.

## Consequences
The test split is small (68), so every accuracy carries a bootstrap CI. The hand set is written by a model family
different from both teacher and student, which reduces, but does not remove, stylistic bias; real customer messages
would be better and replace it if they become available.
