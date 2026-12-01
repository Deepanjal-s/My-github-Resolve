# Caps across Qwen3 readers

The lab's fixed-ranking top-5 scored 66.2% versus 62.0% for the 8k fill on 479 evidence questions with Qwen3-4B-Instruct-2507. Among the previously tested arms, cut6 led for 0.6B and 4B and top-3 led for 1.7B. Knight et al. report 47–48/75 for top-two and 49/75 for top-three versus 50/75 for all-that-fits after regrading. Their 75 development questions were selected from cleaned LongMemEval-S in hashed order after excluding abstentions, sessions shared with prior pilots and cross-question answer-session overlaps. Whole sessions were grouped chronologically into up-to-8,192-token folds, with oversized sessions kept alone. A Qwen3-8B writer produced up to 256 summary tokens per fold. Every reader prompt retained those summaries. The packer tried whole folds in descending BM25 order, skipped folds that did not fit and rendered admitted text chronologically. Qwen3-14B (revision 40c0698) used greedy decoding with thinking disabled and a 512-token answer reserve inside a 32,768-token total window. The regraded results use gpt-6.1-terra with selected cases adjudicated. [Knight et al., §§2, 6 and Appendix I](https://arxiv.org/html/2611.30500v1)

## Design

Use the same 479 evidence-bearing LongMemEval-S questions for each reader. Reuse the saved keyword ranking, top-30 MiniLM scores and +3 user-turn prior with the existing assistant-question exception. Use the existing paired-message packer with zero recent share, chronological rendering and an 8,000 estimated retrieval-token budget. The cap counts ranked hits before pair expansion and packing. The two reader runs receive identical context IDs.

| Arm | Eligible ranked hits |
| --- | --- |
| top2 | First two |
| top3 | First three |
| top5 | First five |
| cut6 | Within six adjusted score points of the best among the reranked hits, clamped to 1–20 |
| full | Entire ranking, packed within the same 8k budget |

The builder loads the archived top3, top5 and cut6 contexts from precision-packing/out-adaptive and full from out-matched. It replays top2 from those ranking inputs and checks the replayed top3 against the archive. Identical prompts within each reader are answered and judged once.

Use Qwen3-4B-Instruct-2507 FP16 as the anchor and dense Qwen3-14B in HF Transformers with bitsandbytes NF4, double quantization and FP16 compute. Qwen3-8B NF4 is the prespecified fallback if 14B exceeds memory or the remaining session/quota in a hardware-only pilot. Choose the larger reader before inspecting correctness and run only one large-reader sweep. Greedy non-thinking decoding, the shared concise answer prompt and the default 120 answer tokens match the lab protocol. The same Qwen3-4B-Instruct-2507 FP16 judge, prompt and four-token verdict cap apply to every arm. Audit answer cap rates and invalid verdicts by arm. A blinded review of discordant answers can assess sensitivity to the automated judge, particularly when it grades its own reader checkpoint. Report inference and judgment failures before interpreting scores.

The optional 4B whole-session kernel compares sessions-top3 with sessions-full. It ranks sessions by the first occurrence of one of their messages in the fixed ranking and greedily admits complete sessions that fit the same 8k estimated budget. Both units use the same reader, prompt, underlying ranking, rendering and budget. This changes granularity and the number of admissible candidates together. Report the fraction of identical cap/fill prompts, estimated input length and all-evidence recall by arm. Knight's multi-session folds, summaries and 32k total window remain separate factors.

## Prespecified analysis

For each question and reader define D = correct(full) − correct(top5), with correctness coded 0 or 1. The primary H1 comparison is the paired difference D(larger) − D(4B). Count positive and negative differences, drop zeros, and use a two-sided exact binomial sign test with null probability 0.5 at alpha 0.05. Report the positive/negative/tied counts and the mean paired difference in percentage points. A positive shift supports H1. A shift from a top5 advantage at 4B to a fill advantage at the larger reader is the strongest directional pattern. The contrast includes checkpoint and quantization differences, so attribute it to the reader configuration. A null result leaves H1 unresolved.

Report eight secondary cap-vs-fill paired sign tests, four per reader, plus the optional H2 interaction as a ninth secondary test if the session kernel is run. Apply Holm correction across the eight or nine secondary p-values at family alpha 0.05. For the H2 interaction, apply the same sign test to [correct(sessions-full) − correct(sessions-top3)] − [correct(full) − correct(top3)] on the same 479 4B questions. A positive shift supports H2 under this unit and budget change, particularly if fill gains evidence recall and the cap/fill prompts differ often enough to measure a shift. The session-only score table provides descriptive results.

For H3, draw 10,000 samples of 75 distinct question IDs from the sorted 479 IDs using Python random.Random(52). Use the same draw across readers and arms. Report the 2.5th/50th/97.5th percentiles of the paired fill-minus-cap accuracy difference, and the fraction of draws with a strictly opposite sign from the full-cohort difference, for top2/top3/top5 at each reader. Also report the full-cohort difference and ties. Frequent sign reversals support sampling variability as a plausible explanation. Stable signs suggest cohort selection or other design differences matter. This is a descriptive subsampling diagnostic, with no additional significance tests. Knight's cohort selection and shared background sessions can affect how well these resamples approximate their cohort. All sign tests treat questions as independent, and shared history can weaken that assumption.

For interactions and resampling, join each run's contexts.jsonl to its answers_*.jsonl by (qid, sorted ids), as the scorer does, then join correctness flags across arms and runs by qid. Require a complete 479-question join. The stock scorer provides the within-run counts and unadjusted p-values.

## GPU plan

Use a T4×2 session with one independent worker per card. On a single T4 or P100 the notebook uses one worker. Each worker loads the judge after releasing the reader. Qwen3-14B is the largest dense checkpoint targeted here with headroom on one 16 GB card. Approximate raw weight floors in decimal GB are 8.0 for 4B FP16, 16.4 for 8.2B FP16, 4.1 for 8.2B 4-bit and 7.4 for 14.8B 4-bit. AWQ and GPTQ 4-bit have the same raw floors as NF4. Quantization metadata, FP16 embeddings/output weights, activations and CUDA allocations raise actual usage. A single 14B FP16 KV cache at 8,500 prompt-plus-answer tokens costs about 1.39 GB (2 × 40 layers × 8 KV heads × 128 × 2 bytes × 8,500). The shared reader uses chunked prefill and one active answer per worker. 32B 4-bit weights alone are about 16 GB, before any overhead. Dual T4 memory is per card, and this builder uses replica workers. [Qwen3-14B configuration](https://huggingface.co/Qwen/Qwen3-14B/raw/main/config.json) · [Transformers bitsandbytes support](https://huggingface.co/docs/transformers/quantization/bitsandbytes)

Estimated T4×2 session hours per arm, including judging and excluding fixed startup, assume 479 prompts per arm before deduplication. The earlier 4B matched full notebook took about 1.1 hours including startup. The 8B and 14B columns are planning ranges with no measured throughput.

| Arm | 4B hours | 14B NF4 hours | 8B NF4 fallback hours |
| --- | ---: | ---: | ---: |
| top2 | 0.4–0.7 | 0.8–1.5 | 0.6–1.0 |
| top3 | 0.5–0.8 | 0.9–1.7 | 0.7–1.2 |
| top5 | 0.6–0.9 | 1.1–2.0 | 0.8–1.4 |
| cut6 | 0.6–1.0 | 1.2–2.2 | 0.9–1.6 |
| full | 0.8–1.2 | 1.6–3.0 | 1.1–2.0 |
| sessions-top3 (optional) | 0.7–1.1 | — | — |
| sessions-full (optional) | 0.8–1.2 | — | — |

The primary 4B + 14B plan totals 9.0–16.0 T4×2 session hours including roughly 0.5–1 hour combined setup. Optional sessions add about 1.7–2.8 hours including setup. Deduplication yields 1,979 prompts out of 2,395 arm rows per reader and 826 out of 958 for the optional run, so the estimates omit that saving. If charged per device, multiply dual-card hours by two and defer H2 if needed to stay within 30 hours. A single-GPU run may take roughly twice the wall time.

Build the hardware pilots from the lab worktree root. After coordinator review, submit the 14B pilot on the same accelerator configuration planned for the sweep. Repeat with `8b` in place of `14b` to measure the fallback.

```powershell
python kaggle/cap-vs-reader/build_kernel.py --pilot
kaggle kernels push -p kaggle/cap-vs-reader/kernel-14b-pilot --accelerator NvidiaTeslaT4
```

Open only `pilot.json` from the notebook output. Both pilots answer and judge the same three shortest and three longest `full` prompts, selected by estimated input length. The report gives the reader's actual input and generated token counts, stop reason and wall time for each prompt, plus judge time, GPU name and peak allocated/reserved CUDA memory in bytes for each card across both stages. Keep `pilot_verdicts_sealed.json` closed until the larger reader choice is recorded.

Use 14B if all sampled prompts complete without OOM, every card peaks below **14.5 GB reserved** (14,500,000,000 bytes), and the projected full sweep fits the remaining weekly GPU quota. For a conservative projection, take the slowest reader wall time among the three longest prompts and add the largest per-card judge time per prompt (`judge_seconds` divided by that card's prompt count). Multiply their sum by 1,979 deduplicated prompts divided across the workers, rounding the prompt count per worker up. Add setup time and convert to charged GPU hours using the quota's billing basis. Each worker's `worker_seconds` minus its reader and judge times gives a partial setup estimate. Budget for notebook startup and dependency installation separately. If 14B fails these checks, use 8B and use its pilot to check fit and quota. Actual Kaggle runtime and quota usage remain unverified.

## Build, submit and score

From the lab worktree root in PowerShell:

```powershell
python -m py_compile kaggle/cap-vs-reader/build_kernel.py
python kaggle/cap-vs-reader/build_kernel.py --sessions
```

Use the default answer cap for the registered sweep. To change it for a sensitivity run pass --max-answer-tokens N and keep all compared settings matched. The notebooks use the public cleaned dataset at runtime. Custom local --data inputs must match that release's contents and IDs.

After coordinator review, these push commands submit the jobs (the last two are fallback and optional, respectively):

```powershell
kaggle kernels push -p kaggle/cap-vs-reader/kernel-4b --accelerator NvidiaTeslaT4
kaggle kernels push -p kaggle/cap-vs-reader/kernel-14b --accelerator NvidiaTeslaT4
kaggle kernels push -p kaggle/cap-vs-reader/kernel-8b --accelerator NvidiaTeslaT4
kaggle kernels push -p kaggle/cap-vs-reader/kernel-4b-sessions --accelerator NvidiaTeslaT4
```

For each completed size, use the corresponding value of the size variable:

```powershell
$size = '4b'  # 14b or 8b for the selected larger reader, 4b-sessions for optional H2
$outDir = "kaggle/cap-vs-reader/kaggle_out/$size"
$base = if ($size -eq '4b-sessions') { 'sessions-full recent=0' } else { 'full recent=0' }
kaggle kernels output "deepanjalshukla95/lme-cap-vs-reader-$size" -p $outDir
python kaggle/precision-packing/score_answers.py $outDir --base $base --base-budget 8000 --summary "C:/Projects/codex-lab-c52/$outDir/summary.json"
```

## Results (1 Dec 2026): 4B anchor vs Qwen3-14B NF4

The 14B kernel finished in one T4×2 session (~4.4 h wall). Both readers saw identical contexts: all 2,395 arm rows match on (adapter, qid, sorted message IDs) at the 8,000-token budget. The audit shows no OOMs, no missing stop reasons, and one invalid verdict per reader (4B full, 14B top2). The 120-token answer cap was hit in 6.5–10.0% of 14B answers (full: 10.0%) versus 4.6–7.1% for 4B. `analysis_14b.json` holds the full output of `analyze.py --anchor kaggle_out/4b --larger kaggle_out/14b`.

| Arm | 4B % | 14B NF4 % |
| --- | ---: | ---: |
| top2 | 56.2 | 57.0 |
| top3 | 62.4 | 63.5 |
| top5 | 66.2 | 67.0 |
| cut6 | 68.3 | 66.8 |
| full (8k fill) | 62.0 | 65.3 |

**H1 (primary), not supported.** D = full − top5 moves 2.5 pp toward fill at 14B, but the paired sign test is 63 positive / 52 negative / 364 tied, p = 0.35.

**Secondary tests (Holm over the 8 prespecified tests).**
- 4B: cut6 beats fill (61/31, Holm p = 0.016). Fill beats top2 (75/47, raw p = 0.014), but this no longer survives Holm at p = 0.085. The Holm p of 0.042 in commit 068556a (0.0425, family of the four 4B tests only) is superseded. top5 > fill has raw p = 0.040 and Holm p = 0.20.
- 14B: fill beats top2 (79/39, Holm p = 0.002). The 14B fill-vs-top3, top5 and cut6 comparisons are all non-significant (raw p 0.42–0.48).

**What this means (Qwen judge only).** Under the Qwen3-4B judge, the cut6 lead over fill is 6.3 pp at 4B and 1.5 pp at 14B, and the top5 lead is 4.2 pp and 1.7 pp. Neither 14B lead is significant. These are descriptive changes: the prespecified shift test (H1) is not significant, so shrinkage is not established. The external judges below weaken this reading further.

**External judges (Kaggle Benchmarks proxy, ~$1.2; `kaggle/judge-crosscheck/regrade.py --set capvr`, `capvr_h1.py` → `capvr_judges.json`).** Gemini 3.1 Flash-Lite, GPT-5.4-nano and Claude Sonnet 5 regraded every answer with the same LongMemEval templates. Gemini returned invalid verdicts for 12 distinct answers (15 arm rows); those rows are dropped from its paired tests, leaving 473 complete H1 questions for Gemini and 479 for the other judges. Agreement with the Qwen judge was 93.6–93.9%. All three external judges score the 14B fill lower than the Qwen judge does (59.3–62.6 vs 65.3); 14B fill hits the 120-token answer cap most often (10%). Unadjusted sign tests:

| Judge | H1 (pos/neg, p) | 14B top5 vs fill (cap-only/fill-only, p) | 14B cut6 vs fill (p) | 4B cut6 vs fill (p) |
| --- | --- | --- | --- | --- |
| Qwen3-4B | 63/52, 0.35 | 44/36, 0.43 | 39/32, 0.48 | 61/31, 0.002 |
| Gemini Flash-Lite | 55/50, 0.70 | 48/28, 0.029 | 44/35, 0.37 | 57/30, 0.005 |
| GPT-5.4-nano | 61/58, 0.85 | 54/33, 0.031 | 53/37, 0.11 | 52/36, 0.11 |
| Sonnet 5 | 65/46, 0.087 | 43/30, 0.16 | 39/32, 0.48 | 58/30, 0.004 |
| Majority of 3 external | 56/48, 0.49 | 45/27, 0.044 | 44/33, 0.25 | 55/30, 0.009 |

The majority vote uses all valid external verdicts. When Gemini's verdict is invalid, a 1-1 split between the other two is broken by the Qwen verdict; this happened on 1 of the 15 rows.

**Conclusion.** H1 is not supported under any judge. At 14B every judge's point estimate still favours top5 over fill, significantly (unadjusted) under Gemini, nano and the three-judge majority, and not under Qwen or Sonnet. We observe no reversal of the cap benefit at 14B; whether it shrinks is unresolved. In our runs, fill beat the caps only with the Gemini Flash-Lite frontier reader (`kaggle/judge-crosscheck`), which differs in more than size.

**Comparison with Knight et al.** Knight et al. tested 14B with top2/top3 caps and found fill ≥ caps. Our 14B agrees in sign: fill − top3 = +1.9 pp (n.s.) and fill − top2 = +8.4 pp (significant).

**H3 (75-question resamples, seed 52).** At 14B, 30% of draws reverse the sign of fill − top3 and 30% reverse fill − top5. At 4B the reversal rates are 42% and 14%. 75-question subsamples of this cohort often reverse the full-cohort direction for these comparisons.

**Caveats.** The 14B result is confounded with NF4 quantization and checkpoint (Qwen3-14B hybrid, thinking off, versus 4B-Instruct-2507). The Qwen judge is the same checkpoint as the 4B reader. The external judges are automated too; no human audit has been done yet.
