# C82 pre-registration · LongMemEval-S history length

This protocol is frozen before C82 retrieval, reader generation, judging, or
inspection of C82 outcomes. Precision-packing found that cut6 beat fill on
LongMemEval-S, with 68.3% vs 62.0% accuracy and Holm p = 0.021. The
pre-registered LoCoMo replication reversed the ordering, with 60.2% vs 64.4%.
Test whether shortening the retrieval haystack attenuates the cut6 advantage
within LongMemEval-S. [Precision-packing](../precision-packing/README.md) ·
[LoCoMo replication](../second-benchmark/README.md)

## Cohort and intervention

Use the same 479 evidence-bearing LongMemEval-S questions as precision-packing,
verified against the original keyword export. The long arm uses the unmodified
history. The short history retains every complete session with a `has_answer`
turn or a matching `answer_session_ids` annotation. Each question gets its own
distractor order from `random.Random(question_id).shuffle`, starting from its
original session order. Walk that shuffled list and include each whole session
that fits, skipping any that would exceed 10,000 estimated tokens. Stop at the
cap or when the list is exhausted. Estimate a history by taking `ceil(chars/4)`
over its turn contents, excluding dates, role labels and other formatting. If
the evidence alone exceeds 10,000, keep all evidence and add no distractors.
Count and report these cases and the achieved history lengths. Restore original
session order and retain original dates, session IDs and turn indices. Treat
repeated occurrences of the same session ID as one sampling unit and count
each occurrence toward haystack length. Export one copy of each identical
message ID to keyword search so the app imports a linear session. Pass the
original selected message sequence to the packer.

Run the same ai-chat-memory keyword harness independently on each haystack with
embeddings and app reranking disabled and a limit of 200 hits. Score the first
30 candidates using `cross-encoder/ms-marco-MiniLM-L-6-v2` with 2,000-character
message clips and a 512-token model limit. Add the existing +3 user-turn prior
with the assistant-question exception. Break adjusted score ties by keyword
rank and append the remaining keyword hits in keyword order. Both packing arms
at a given length share this ranking. Fill considers the full ranking. Cut6
considers the prefix within six adjusted score units of the best, inclusive,
with a maximum of 20 candidates and an empty prefix for an empty ranking.

| Haystack | Arm | Packed history budget |
| --- | --- | ---: |
| Short, up to about 10k | Fill | 8,000 |
| Short, up to about 10k | Cut6 | 8,000 |
| Original, roughly 115k | Fill | 8,000 |
| Original, roughly 115k | Cut6 | 8,000 |

Use precision-packing's `RankedFromFile` packer with reply pairing and zero
recent-window share. Use the shared chronological renderer, Qwen/Qwen3-4B-Instruct-2507
reader and judge in FP16, existing prompts and greedy decoding, with generation
caps of 120 and four tokens respectively. Generate and judge fresh answers in
all four arms, deduplicating identical delivered contexts within a question as
in precision-packing. Retain all four arm records. Compare the long anchor
accuracies descriptively with 62.0% for fill and 68.3% for cut6 and report the
deviations in percentage points.

## Confirmatory analysis

Require exactly one joined judged row per question and arm for all 479
questions. Use the shared worker's binary `correct` flag, including OOM rows as
incorrect under the original rule, and report reader OOM and non-yes/no
verdict counts by arm.

- **H1, primary.** The mean of the per-question difference-of-differences
  `D = (short_cut6 - short_fill) - (long_cut6 - long_fill)` is negative. Use the
  exact lower-tail paired sign-flip test of the sum of `D` under independent
  sign flips of nonzero `D`, retaining magnitudes of both 1 and 2. Include null
  outcomes equal to the observed sum. Support H1 at one-sided alpha 0.05 if
  the observed interaction is negative and p ≤ 0.05. Report the effect in
  percentage points and a 95% percentile interval from 10,000 whole-question
  bootstrap resamples with replacement (seed 0), keeping the four outcomes
  together within each resampled question.
- **H2, secondary.** Short fill is at least as accurate as short cut6. Report
  short fill minus short cut6 in percentage points, both discordant counts and
  the exact two-sided paired sign-test p-value (ties omitted). Interpret that
  p-value together with the observed direction.

Report per-arm accuracy, realized packed message tokens using the packer's
estimate, and evidence-session coverage (any session and all sessions). Count
an annotated session as present if a delivered turn comes from it. Also report
the precision-packing recall metrics based on delivery of marked evidence turns.
Summarize realized lengths with mean, median and range. The intervention removes
whole distractor sessions, changing which candidates can be recalled by keyword
search and reranking. The interaction measures the effect of shortening by this
procedure within LongMemEval-S.

## Compute plan

The design has 4 × 479 = 1,916 arm rows before prompt deduplication. The earlier
T4×2 timings were 0.8–1.2 hours per fill arm and 0.6–1.0 hours per cut6 arm for
479 questions. That gives 2.8–4.4 T4×2 wall hours before setup and deduplication.
Allow roughly 3.5–5.5 hours including setup and reranking. Use a single private
Kaggle kernel with two T4 workers, with all four arms kept together by
question. The two-kernel threshold is a planned duration above nine hours.
[Earlier compute estimates](../second-benchmark/README.md#power-and-compute)

## Results (scored 15 Dec 2026; protocol above unchanged)

Kernel `lme-history-length` completed; 479 questions × 4 cells, 0 empty contexts,
0 reader OOMs, 0 invalid verdicts. Aggregate: [`c82_summary.json`](c82_summary.json).

| Haystack | fill | cut6 | cut6 − fill |
|---|---|---|---|
| short (~10.4k tokens mean) | 69.7% | 71.0% | +1.3 pp |
| long (~122k tokens mean) | 62.0% | 68.3% | +6.3 pp |

- **H1 supported.** Interaction −5.0 pp, exact one-sided sign-flip p = 0.0074,
  bootstrap 95% CI [−8.8, −1.0] pp. Shortening the haystack shrinks the cut6
  advantage, consistent with the LoCoMo reversal being driven by history length.
- **H2 (short fill vs cut6):** no detectable difference, −1.3 pp, 32 vs 38
  discordant, exact two-sided p = 0.55.
- **Anchors:** long cells reproduce the earlier precision-packing numbers
  (fill 62.0 → 62.0, cut6 68.3 → 68.3).
- Caveat: shortening mostly helps fill (+7.7 pp) rather than hurting cut6
  (+2.7 pp); recall_all on short fill is 94.8% vs 79.5% for cut6, so cut6 still
  drops evidence that fill keeps. 65 questions' evidence alone exceeds the short
  target, so their short haystack is evidence-only.
