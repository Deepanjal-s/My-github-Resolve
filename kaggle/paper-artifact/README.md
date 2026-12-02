# Anonymous paper artifact

Use CPython 3.12. Offline scoring and verification use the Python standard library and saved outputs. Rebuilding the paper tables requires no reader, judge, model download, or Kaggle account.

On Windows, set `$env:PYTHONUTF8 = "1"` in PowerShell before running individual commands. The verifier sets UTF-8 mode for its subprocesses.

The third-party LongMemEval-S file is not redistributed. First run `python fetch_data.py`: it downloads `longmemeval_s_cleaned.json` from `xiaowu0162/longmemeval-cleaned` at revision `98d7416c24c778c2fee6e6f3006e7a073259d48f` and checks its SHA-256.

Then, from the bundle root, run `python verify_artifact.py`. The verifier copies the bundle into a temporary directory and compares numeric fields exactly with the original saved summaries in `reference/`. Pass `--src WORKSPACE` to compare against the original workspace directly. The standalone budget and diagnostic checks use the manuscript's reported values and precision.

| Paper result | Command from bundle root | Output |
| --- | --- | --- |
| Tables A–C and appendix arm diagnostics | `python kaggle/precision-packing/paper_tables.py` | `kaggle/precision-packing/paper_tables.json` and `.md` |
| Cohort sensitivity | `python kaggle/precision-packing/sensitivity_470.py` | `kaggle/precision-packing/sensitivity_470.json` |
| Paired error analysis | `python kaggle/precision-packing/error_analysis.py` | `kaggle/precision-packing/error_analysis.json` and `.md` |
| Evidence-position intervention | `python kaggle/precision-packing/score_position.py` | `kaggle/precision-packing/position_summary.json` |
| Exact marked evidence-turn identity | `python kaggle/precision-packing/evidence_overlap.py` | `kaggle/precision-packing/evidence_overlap.json` |
| Original fixed caps and matched fill | `python original_packing.py` | `kaggle/precision-packing/precision_packing_summary.json` |
| Sampling variability and 14B rerun | Run `kaggle/cap-vs-reader/analyze.py` with `--legacy-4b` for the original cohort, or `--anchor kaggle/cap-vs-reader/kaggle_out/4b --larger kaggle/cap-vs-reader/kaggle_out/14b` for the reader interaction, and supply `--out FILE` | `FILE` |
| External judges | Run `kaggle/judge-crosscheck/regrade.py --score --model MODEL` for each model in the verifier. Add `--set capvr` for 14B. Run `majority.py` and `capvr_h1.py` in the same subdirectory for majority and interaction results | `regrade_*.json`, `judge_crosscheck.json`, `capvr_judges.json` in that subdirectory |
| API readers | `python kaggle/judge-crosscheck/frontier_readers.py --score --reader google/gemini-3.1-flash-lite-preview` and `--reader openai/gpt-5.4-nano-2026-03-17` | `kaggle/judge-crosscheck/frontier_*.summary.json` |
| Earlier budgets, 4k–16k CI and shared coverage | `python kaggle/answer-accuracy/score_answers.py kaggle/answer-accuracy/out` and `python budget_4k_16k.py` | `kaggle/answer-accuracy/answer_accuracy_summary.json` and `budget_4k_16k.json` |
| Separate BGE reranker | Run `kaggle/reranker/score_recall.py` and `kaggle/reranker/score_answers.py` with `kaggle/reranker/out` | `kaggle/reranker/recall_summary.json` and `answer_accuracy_summary.json` |
| Padding token estimates, truncation, repeated sessions and OOM audit | `python manuscript_diagnostics.py` | `manuscript_diagnostics.json` |
| Negative results | See recall-only and 8B commands in `verify_artifact.py`, and the saved summaries and retrieval rows under `kaggle/mem0-full`, `kaggle/session-summaries` and `kaggle/query-expansion` | JSON summaries and per-question CSV/JSON inputs |

The harness under `projects/memory-recall-bench` contains the offline retrieval CLI, adapters, and regression tests. Installation uses Hatchling. The core harness has no runtime pip dependencies. Optional integrations use the `embeddings` (NumPy, fastembed), `llamaindex` (llama-index-core), and `mem0` (mem0ai, fastembed, spaCy) extras listed in its `pyproject.toml`. The test extra uses pytest. The GPU notebooks document the original run configuration. Embedded encoded inputs are stripped when the corresponding saved inputs are available in the bundle. Original hosting references are redacted, and the notebooks are provided as source examples.

Run the exploratory retrieval analyses from the directories indicated below. Their saved summaries are included for reference. These runs can take longer than the paper verifier.

| Paper result | Command and working directory | Output |
| --- | --- | --- |
| BM25, hybrid and Mem0 recall | In `kaggle/mem0-full`, run `python score_full.py out/shard1 out/shard2 out/shard3` | `mem0_full_summary.json` and merged rankings |
| Session-diverse packing | After the Mem0 command, run `python session_diverse.py` in the same directory. Set `DIVERSE_K` to 2, 3 or 5 for each bounded variant | `session_diverse_summary_k*.json` |
| SessionBoost and answer-session ranks | In `kaggle/session-summaries`, run `python score_sessions.py summaries_qwen_0.jsonl summaries_qwen_1.jsonl --weights=0.5,1,2`, `python variant_hits.py`, and `python diag_session_rank.py` | `session_boost_summary.json` and standard output |
| Hybrid prefix expansion | In the bundle root, run `python kaggle/query-expansion/score_csv.py kaggle/query-expansion/hybrid_prefix_out/hybrid_prefix_results.csv recent+hybrid` | Standard output |

The published clean benchmark is included because the evidence-turn diagnostics use the original turn indices and annotations, and the retrieval follow-ups require the history text. The builder replaces configured strings anywhere they occur, including in benchmark text. The scrubbed reviewer copy has a different checksum from the source snapshot identified in the paper.

The original AI spot-check judgments and API billing records were unavailable. A standalone reference for the 4k–16k interval were unavailable. The 4k–16k script uses the same paired bootstrap routine as the fixed-cap tables.

The optional SessionBoost replay reproduces the reported direction. Its 16k any-evidence recall at weight 1 is 83.1% in the scrubbed replay and 81.4% in the saved summary. The 16k all-evidence result is 64.4% in both.
