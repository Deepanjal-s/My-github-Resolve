## Position vs length

C62 preregistration, written before reader generation or judging. The error analysis
found that shorter contexts and earlier evidence co-vary, motivating a comparison
that moves the evidence block while holding padded content fixed. [Error analysis](error_analysis.md)

| Arm | Context | Answers |
| --- | --- | --- |
| (a) top5 | Saved top5 context in chronological order | Reuse |
| (b) pad-after | Top5 block, then random padding block | Generate |
| (c) pad-before | Random padding block, then top5 block | Generate |
| (d) +random | Saved top5 and padding interleaved in chronological order | Reuse |

Use all 479 saved questions. The top5 block is the saved top5 context, including
reply pairs. Padding is the saved `top5+rand20 recent=0` context minus those top5
messages. The original builder seeded the random draw with the question ID,
excluded evidence sessions and top-30 hits from the sampling pool, and targeted
up to 20 seed messages before reply pairing and 8k packing. Use the exact
retained IDs from that run, so both padded arms inherit its 8,000-token packing
cap. Keep both arm records for the three questions with empty retained padding.

Render each nonempty block using the original renderer. Group by session, sort
sessions by date string with original haystack order as the tiebreaker, and sort
turns within each session by numeric turn index. Each session keeps its date
header and role-prefixed turns. Join the two rendered blocks with a blank line,
without adding a block label. If a session occurs in both blocks, each block
gets its own header for that session. Arm (d) groups and sorts the entire context
as a single block.

Use Qwen/Qwen3-4B-Instruct-2507 for both reader and judge with the existing
prompts, greedy decoding, a 120-token answer cap and a four-token judge cap.
Keep answer and verdict token counts and stop reasons. Only (b) and (c)
generate and judge new answers, for 958 reader prompts.

- **H_len** predicts that (b) and (c) both score below (a). These comparisons
  measure the effect of adding this random padding to top5.
- **H_pos** predicts that (c) scores below (b).

Use the worker's binary `correct` flag and pair on question ID. Require all 479
pairs per comparison. Use exact two-sided paired sign tests on discordant
correctness flags, with ties omitted and p = 1 if all pairs tie. The primary
comparison is (c) vs (b). The secondary comparisons are (b) vs (a) and (c) vs (a).
Apply Holm adjustment across all three tests at familywise alpha 0.05. Report
each arm's accuracy, the paired percentage-point difference, both discordant
counts, and raw and adjusted p-values. Require a difference in the predicted
direction and adjusted p ≤ 0.05 to support H_pos, and require both secondary
comparisons to meet those criteria to support H_len. Report (d) descriptively.
The saved worker treats OOM as incorrect. Retain those rows and report OOM
counts by arm where available.

Build locally from this directory using the saved distractor outputs.

```powershell
& 'C:/Users/deepa/AppData/Local/Programs/Python/Python312/python.exe' build_kernel.py --position 'C:/Projects/My git Resolve/kaggle/precision-packing/out-distractor'
```

The generated private GPU kernel is `kernel-position`, with ID
`deepanjalshukla95/lme-precision-position`.

### Result (1 Dec 2026)

Scored with `score_position.py` → `position_summary.json`. All 479 pairs were present for each comparison. There were no OOMs and no invalid verdicts in (b) or (c). The 120-token answer cap was hit 26 times in (b) and 27 in (c). The reused arms (a) and (d) come from an older worker that did not record stop reasons, so their caps and OOMs cannot be audited.

| Arm | Accuracy % |
| --- | ---: |
| (a) top5 | 66.2 |
| (b) pad-after | 62.2 |
| (c) pad-before | 62.6 |
| (d) +random, interleaved (descriptive) | 61.8 |

| Comparison | Discordant (first only / second only) | Diff pp | p | Holm p |
| --- | --- | ---: | ---: | ---: |
| **(c) vs (b), primary** | 35 / 33 | +0.4 | 0.90 | 0.90 |
| (b) vs (a) | 22 / 41 | −4.0 | 0.023 | 0.068 |
| (c) vs (a) | 21 / 38 | −3.5 | 0.036 | 0.073 |

- **H_pos is not supported.** The primary comparison found no statistically significant difference between padding before and after the evidence block (35 vs 33 discordant questions). This is not evidence of equivalence.
- **H_len is not supported under the pre-registered rule.** Both padded arms scored below top5 in the predicted direction (−4.0 and −3.5 pp, raw p < 0.05), but neither survives Holm adjustment (0.068 and 0.073).

Interleaving the padding chronologically, arm (d), gives 61.8% (−4.4 pp vs top5, descriptive). In these three layouts, all padded arms scored 3.5–4.4 pp below top5, and the block order showed no significant effect. This gives no support to a position-only explanation of the error-analysis pattern. Adding padding changes length and content together, so these comparisons cannot separate the two.

## Exact evidence-turn overlap (post hoc, 2 Dec 2026)

`evidence_overlap.py` → `evidence_overlap.json`. For each question it compares the annotated evidence turns (`has_answer`) kept by a cap arm with those kept by the full 8k fill (same ranking, Qwen3-4B reader and judge). Every question has at least one marked turn. No cap arm ever kept a marked turn that fill lacked. Sign tests are unadjusted and descriptive.

| Comparison | Evidence class | n | Cap % | Fill % | Cap only / fill only | p |
| --- | --- | ---: | ---: | ---: | --- | ---: |
| cut6 vs full | same marked turns | 409 | 74.1 | 64.1 | 56 / 15 | 1.0e-6 |
| cut6 vs full | cap keeps fewer | 70 | 34.3 | 50.0 | 5 / 16 | 0.027 |
| top5 vs full | same marked turns | 409 | 71.6 | 66.3 | 43 / 21 | 0.008 |
| top5 vs full | cap keeps fewer | 70 | 34.3 | 37.1 | 10 / 12 | 0.83 |

When cut6 and fill hold exactly the same evidence turns, the shorter cut6 context scores 10 pp higher. The losses come from the 70 questions where the cut dropped evidence. The two 409-question subsets are not identical: 379 questions are shared.
