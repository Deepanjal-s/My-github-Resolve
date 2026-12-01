# Paper statistical tables

Pairs use identical question IDs. Differences are arm minus baseline in percentage points (pp). Fixed and broken count wrong-to-right and right-to-wrong changes. The 95% percentile intervals use 10,000 paired bootstrap samples with seed 0 per comparison. Sign tests are exact and two-sided. Holm correction runs once within each lettered family, pooling both readers in Family C.

The best caps in the reader-size sweep were selected post hoc by observed accuracy on these same questions. The 4B winner was cut6, the 0.6B winner was cut6, and the 1.7B winner was top3.

## Family A — 4B arms versus full 8k

| Arm | Baseline | n | Arm accuracy (%) | Baseline accuracy (%) | Δ (pp) | 95% CI (pp) | Fixed | Broken | Sign-test p | Holm p |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4B top3 | 4B full 8k | 479 | 62.4 | 62.0 | +0.42 | [-3.97, +4.80] | 57 | 55 | 0.925 | 1 |
| 4B top5 | 4B full 8k | 479 | 66.2 | 62.0 | +4.18 | [+0.42, +7.93] | 53 | 33 | 0.0399 | 0.319 |
| 4B cut4 | 4B full 8k | 479 | 61.4 | 62.0 | -0.63 | [-5.01, +3.76] | 54 | 57 | 0.850 | 1 |
| 4B cut6 | 4B full 8k | 479 | 68.3 | 62.0 | +6.26 | [+2.30, +10.23] | 61 | 31 | 0.00231 | 0.0208 |
| 4B top10 | 4B full 8k | 479 | 65.1 | 62.0 | +3.13 | [-0.42, +6.68] | 45 | 30 | 0.105 | 0.737 |
| 4B top20 | 4B full 8k | 479 | 63.0 | 62.0 | +1.04 | [-1.25, +3.55] | 20 | 15 | 0.500 | 1 |
| 4B control 4k | 4B full 8k | 479 | 64.1 | 62.0 | +2.09 | [-1.88, +6.05] | 51 | 41 | 0.348 | 1 |
| 4B top5 + near | 4B full 8k | 479 | 59.9 | 62.0 | -2.09 | [-5.22, +1.25] | 26 | 36 | 0.253 | 1 |
| 4B top5 + random | 4B full 8k | 479 | 61.8 | 62.0 | -0.21 | [-3.97, +3.55] | 40 | 41 | 1.00 | 1 |

## Family B — Distractor arms versus top5

| Arm | Baseline | n | Arm accuracy (%) | Baseline accuracy (%) | Δ (pp) | 95% CI (pp) | Fixed | Broken | Sign-test p | Holm p |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4B top5 + near | 4B distractor-run top5 | 479 | 59.9 | 66.2 | -6.26 | [-9.81, -2.71] | 22 | 52 | 0.000643 | 0.00129 |
| 4B top5 + random | 4B distractor-run top5 | 479 | 61.8 | 66.2 | -4.38 | [-7.93, -0.84] | 27 | 48 | 0.0203 | 0.0203 |

## Family C — Caps versus each reader's full 8k

| Arm | Baseline | n | Arm accuracy (%) | Baseline accuracy (%) | Δ (pp) | 95% CI (pp) | Fixed | Broken | Sign-test p | Holm p |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.6B top3 | 0.6B full 8k | 479 | 40.5 | 35.9 | +4.59 | [+0.63, +8.77] | 63 | 41 | 0.0390 | 0.195 |
| 0.6B top5 | 0.6B full 8k | 479 | 41.3 | 35.9 | +5.43 | [+1.25, +9.60] | 66 | 40 | 0.0148 | 0.118 |
| 0.6B top10 | 0.6B full 8k | 479 | 40.5 | 35.9 | +4.59 | [+0.84, +8.35] | 56 | 34 | 0.0263 | 0.158 |
| 0.6B top20 | 0.6B full 8k | 479 | 34.9 | 35.9 | -1.04 | [-3.34, +1.25] | 13 | 18 | 0.473 | 0.946 |
| 0.6B cut6 | 0.6B full 8k | 479 | 42.0 | 35.9 | +6.05 | [+1.88, +10.23] | 69 | 40 | 0.00704 | 0.0634 |
| 1.7B top3 | 1.7B full 8k | 479 | 54.3 | 48.2 | +6.05 | [+2.09, +10.02] | 64 | 35 | 0.00464 | 0.0464 |
| 1.7B top5 | 1.7B full 8k | 479 | 53.2 | 48.2 | +5.01 | [+1.04, +8.98] | 58 | 34 | 0.0160 | 0.118 |
| 1.7B top10 | 1.7B full 8k | 479 | 50.9 | 48.2 | +2.71 | [-0.42, +6.05] | 38 | 25 | 0.130 | 0.421 |
| 1.7B top20 | 1.7B full 8k | 479 | 48.9 | 48.2 | +0.63 | [-1.67, +2.92] | 17 | 14 | 0.720 | 0.946 |
| 1.7B cut6 | 1.7B full 8k | 479 | 51.6 | 48.2 | +3.34 | [-0.42, +7.10] | 51 | 35 | 0.105 | 0.421 |

## Arm diagnostics

Accuracy uses the saved correctness flags. Verdicts are parsed as yes or no, ignoring case, surrounding whitespace, and one optional terminal period. Identical prompts use matching question IDs and sorted message IDs, the saved kernel's prompt deduplication key. Each arm uses its own reader's full 8k reference. An em dash indicates unavailable saved token estimates. The three saved 4B top5 copies agree on prompt keys, correctness and verdict validity. Family A uses the adaptive copy and Family B uses the distractor copy.

| Arm | n | Accuracy (%) | Mean messages | Mean estimated tokens | Invalid verdicts | Identical prompts vs full (%) |
|---|---:|---:|---:|---:|---:|---:|
| 4B full 8k | 479 | 62.0 | 29.7 | — | 0 | 100.0 |
| 4B top3 | 479 | 62.4 | 5.3 | — | 0 | 0.2 |
| 4B top5 | 479 | 66.2 | 8.3 | — | 0 | 0.4 |
| 4B cut4 | 479 | 61.4 | 6.2 | — | 0 | 1.3 |
| 4B cut6 | 479 | 68.3 | 8.5 | — | 0 | 3.3 |
| 4B control 4k | 479 | 64.1 | 17.9 | — | 0 | 0.0 |
| 4B original-run top5 | 479 | 66.2 | 8.3 | — | 0 | 0.4 |
| 4B top10 | 479 | 65.1 | 15.7 | — | 0 | 0.8 |
| 4B top20 | 479 | 63.0 | 26.6 | — | 0 | 26.1 |
| 4B distractor-run top5 | 479 | 66.2 | 8.3 | — | 0 | 0.4 |
| 4B top5 + near | 479 | 59.9 | 29.1 | — | 0 | 9.6 |
| 4B top5 + random | 479 | 61.8 | 32.1 | — | 0 | 0.4 |
| 0.6B top3 | 479 | 40.5 | 5.3 | — | 0 | 0.2 |
| 0.6B top5 | 479 | 41.3 | 8.3 | — | 0 | 0.4 |
| 0.6B top10 | 479 | 40.5 | 15.7 | — | 0 | 0.8 |
| 0.6B top20 | 479 | 34.9 | 26.6 | — | 0 | 26.1 |
| 0.6B cut6 | 479 | 42.0 | 8.5 | — | 0 | 3.3 |
| 0.6B full 8k | 479 | 35.9 | 29.7 | — | 0 | 100.0 |
| 1.7B top3 | 479 | 54.3 | 5.3 | — | 0 | 0.2 |
| 1.7B top5 | 479 | 53.2 | 8.3 | — | 0 | 0.4 |
| 1.7B top10 | 479 | 50.9 | 15.7 | — | 0 | 0.8 |
| 1.7B top20 | 479 | 48.9 | 26.6 | — | 0 | 26.1 |
| 1.7B cut6 | 479 | 51.6 | 8.5 | — | 0 | 3.3 |
| 1.7B full 8k | 479 | 48.2 | 29.7 | — | 0 | 100.0 |
