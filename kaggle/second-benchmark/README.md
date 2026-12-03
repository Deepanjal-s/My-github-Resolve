# LoCoMo fixed-ranking replication

Protocol for paper fix #7. Freeze this protocol and record the cohort manifest before generation. All five arms use the same question, history, keyword results, adjusted reranker scores, packing budget, reader and judge.

## Dataset selection

| Benchmark | Public release and licence | Evidence and fit |
| --- | --- | --- |
| **LoCoMo-10 (selected)** | 10 histories, 1,986 QA annotations, roughly 16.6k tokens per history on average. The authors release the canonical JSON on GitHub under CC BY-NC 4.0. Hugging Face has a third-party Parquet mirror. | QA records directly list dialogue-turn IDs when available. They let us exclude evidence-bearing sessions when selecting padding and measure coverage of the exact turns. The text histories are practical to index locally. [Paper](https://aclanthology.org/2024.acl-long.747/) · [Pinned JSON](https://raw.githubusercontent.com/snap-research/locomo/3eb6f2c585f5e1699204e3c3bdf7adc5c28cb376/data/locomo10.json) · [Pinned licence](https://github.com/snap-research/locomo/blob/3eb6f2c585f5e1699204e3c3bdf7adc5c28cb376/LICENSE.txt) · [HF mirror](https://huggingface.co/datasets/CodyTonn/LoCoMo) |
| BEAM | Paper release describes 100 histories and 2,000 validated questions across roughly 128K to 10M tokens. The inspected HF snapshot contains 90 rows and 106 MB, CC BY-SA 4.0. The authors also host chat data and MIT-licensed code on GitHub. | The paper reports evidence alignment by conversation decile. The inspected HF schema provides histories and probing questions, with no documented per-question gold turn IDs suitable for this padding rule. Its user/assistant format and cluster count make it attractive for a future variant. [Paper](https://openreview.net/pdf?id=y59hf5lrMn) · [HF revision](https://huggingface.co/datasets/Mohammadta/BEAM/commit/3205395e897e7318c7b094ef4e6047b9b82dbb03) · [GitHub](https://github.com/mohammadtavakoli78/BEAM) |
| DialSim / LongDialQA v1.1 | Official GitHub links a versioned Drive ZIP. The project describes about 350k tokens and about 1,000 questions per script history for three TV shows. A derived HF release reports CC BY 4.0 for LongDialQA. The original ZIP's licence was not independently verified. | The paper describes scene-level evidence on an annotated subset. Turn IDs for the complete v1.1 question set could not be verified. The source scripts also require multi-party attribution and a cutoff at the question's position. [Project](https://dialsim.github.io/) · [v1.1 instructions](https://github.com/jiho283/DialSim#dataset) · [Official Drive](https://drive.google.com/drive/folders/1MhPlUFWuchVZ5E1NQDWfbT7_RW7ozbuk) · [Annotation paper](https://openreview.net/attachment?id=ZV0EC8PgWV&name=pdf) · [Derived HF licence statement](https://huggingface.co/datasets/paper-anon-2026/CoMem-Benchmark-2026/commit/013da06e316063f1425378a80f8e41ae17986ebc) |

Only the pinned GitHub LoCoMo JSON feeds the experiment. Use the corpus for noncommercial research with attribution to Maharana et al. Keep the working notebooks and per-question outputs private. Report aggregate statistics in the paper.

## Cohort and interventions

Take the census of eligible category 1–4 questions across all ten histories, up to 1,540 before evidence and answer filtering. Require a nonempty reference and at least one labelled turn, with every label resolving after whitespace trimming. Exclude category 5, including questions with adversarial references, and exclude missing or unresolved annotations. The exact eligible N and category/history counts come from the pre-inference export. Include empty keyword results as shared empty contexts. Use end-of-history as the question date, retain numeric references as strings, and ignore image metadata. Preserve speaker names in text and map the dataset's speaker A/B to user/assistant for role prior and pairing. This mapping is fixed across all questions. The session-boundary markers apply only during packing and keep reply pairs within the source session.

Use the existing ai-chat-memory keyword harness (up to 200 hits) followed by the original MiniLM-L-6 cross-encoder on the first 30 hits, text clipped to 2,000 characters, model max length 512, and the existing +3 user-turn prior with its assistant-question exception. Stable ties keep keyword order. Append the original keyword tail. The cutoff uses adjusted logits and stays at six throughout the experiment.

- **Fill** walks the entire ranking under the 8,000 estimated history-token cap.
- **Cut6** walks the prefix within six adjusted score units of the best, with a maximum of 20 hits and at least one for nonempty rankings.
- **Top5** walks the first five hits.
- **Near padding** appends up to 20 candidates from rank six onward, filtered to sessions containing no labelled turn for that question.
- **Random padding** appends a seeded sample from outside the original reranked pool and evidence sessions, capped by the number of near candidates and available supply.

The shared packer admits reply groups in rank order, deduplicates IDs, and skips groups that exceed the remaining budget. Every arm uses zero recent-window share. The two padded contexts must preserve the delivered top5 messages and add no evidence-session messages. Export all arm rows even when delivered contexts coincide. Report realized lengths, overlap, coverage of every labelled session and coverage of every labelled turn as descriptive diagnostics. Near and random padding can have different achieved lengths and both can shift evidence position.

The shared LongMemEval worker renders sessions and turns chronologically and deduplicates by question and delivered message membership. Qwen/Qwen3-4B-Instruct-2507 serves as both reader and judge in FP16, one process per T4, with greedy decoding and caps of 120 reader tokens and four judge tokens. The same reader and yes/no judge templates are used. LoCoMo category 2 uses the temporal rule and the other eligible categories use the factual rule. The judge sees the question, reference and candidate answer, with no arm metadata.

## Hypotheses and analysis

**Family A** has two paired comparisons against fill. The primary hypothesis is cut6 improves judged accuracy. The secondary hypothesis is top5 improves judged accuracy.

**Family B** has two paired comparisons against unpadded top5. Near padding and random padding each reduce judged accuracy.

For each contrast report accuracy, paired percentage-point difference, discordant wins/losses, per-history differences and a 95% percentile interval from 10,000 whole-history bootstrap draws (seed 0 per contrast). Test the question-weighted difference with a two-sided conversation-level sign flip over all 1,024 sign assignments, assuming independent histories and sign symmetry under the null. Adjust the two p-values within each family with Holm at 0.05. A directional hypothesis requires a significant adjusted p-value and the prespecified sign. Report the exact question-level sign test as nominal for comparison with LongMemEval. Question-level resampling or testing can overstate precision when questions share histories. Treat category, coverage and length splits descriptively. Require a complete five-arm cohort with valid yes/no verdicts and no reader OOM before confirmatory analysis.

## Power and compute

For planning, LongMemEval's 479 paired questions had the following discordances. With independent questions, use a normal approximation to the paired sign test with discordance fraction q = (wins + losses)/479, absolute difference d = abs(wins - losses)/479 and conservative per-test two-sided alpha 0.025 for each two-test Holm family. Approximate 80% sample size is q * ((z_0.9875 + z_0.80)/d)^2, rounded up.

| Contrast | Wins / losses | Difference | Approx. N for 80% | Power at N=1,540 | Power at effective N=600 |
| --- | ---: | ---: | ---: | ---: | ---: |
| cut6 vs fill | 61 / 31 | +6.26 pp | 466 | >99% | 90% |
| top5 vs fill | 53 / 33 | +4.18 pp | 979 | 95% | 57% |
| near vs top5 | 22 / 52 | -6.26 pp | 375 | >99% | 95% |
| random vs top5 | 27 / 48 | -4.38 pp | 775 | 98% | 68% |

These are sensitivity calculations, not the power of the ten-history sign-flip test. With 154 questions per history, an illustrative intrahistory correlation of 0.01 in paired differences gives effective N near 609 under an equal-size design-effect approximation. The dependence and transferred effect sizes are unknown, and cut6 was selected on LongMemEval. Use all eligible questions regardless of the pilot.

At the 1,540 ceiling there are 7,700 arm rows before deduplication. Scaling the earlier 4B per-arm timings (top5 0.6–0.9 h, cut6 0.6–1.0 h, fill and each padded arm 0.8–1.2 h per 479 questions) gives about 12–18 T4×2 wall hours before setup and deduplication. Budget roughly 13–20 session hours across three shards including installation, model loads and reranking. This is 26–40 card-hours if accounting per device. Expected direct cost is $0 on Kaggle's free allocation with no paid inference APIs. The available account quota and throughput remain to be measured. Use the private pilot first, then the three predetermined round-robin shards to fit the documented 12-hour session limit. [Kaggle notebook specifications](https://www.kaggle.com/docs/notebooks)

## Results (run 2-3 Dec 2026; private Kaggle T4x2, 3 shards + pilot; aggregate only, raw outputs kept private)

Complete five-arm cohort: 1,527 questions, 10 conversations, 7,517 unique prompts, no OOM, no empty fill contexts. Full output: `locomo_results.json`.

| Contrast | Arm | Baseline | Diff (pp) | Wins/losses | 95% CI (history bootstrap) | Holm p (conversation sign flip) |
|---|---:|---:|---:|---:|---|---:|
| cut6 vs fill (primary) | 60.2 | 64.4 | -4.2 | 134/198 | [-7.2, -1.6] | 0.023 |
| top5 vs fill | 57.6 | 64.4 | -6.8 | 122/226 | [-9.0, -4.8] | 0.008 |
| top5+near20 vs top5 | 58.3 | 57.6 | +0.7 | 107/96 | [-0.7, +2.3] | 0.94 |
| top5+rand20 vs top5 | 58.4 | 57.6 | +0.8 | 93/81 | [-0.5, +2.3] | 0.94 |

Verdict: the pre-registered directional hypotheses (cut6 > fill, top5 > fill, padding < top5) are NOT supported. Both caps score significantly BELOW fill, the reverse of the LongMemEval-S result, and padding has no detectable effect.
Descriptive: fill keeps all evidence sessions for 83.7% of questions vs 66.4% (cut6) and 62.8% (top5); mean history 7,927 vs 527 vs 342 estimated tokens. LoCoMo histories are short enough that fill delivers most of each conversation, so capping mostly removes evidence rather than distractors.
