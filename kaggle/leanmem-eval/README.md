# leanmem on LongMemEval_s

The private CPU kernel in `kernel/` embeds the Python source of leanmem and
memory-recall-bench as gzip-compressed base64. It uses internet access for the
cleaned dataset and the MiniLM-L6 cross-encoder.

The evaluation checks for all 479 unique evidence questions. It compares
leanmem's fixed top 5 and top 10 exchanges, a 6-logit margin capped at 20
exchanges, and BM25-only top 5. Each arm packs whole exchanges in rank order
within an 8,000-token budget using the benchmark's message-content estimate
(roughly four characters per token).

The notebook prints any-evidence recall, all-evidence recall (at least one
marked turn per answer session), mean context messages and tokens, and paired
fixed/broken counts against reranked top 5 for both recall measures. It writes
per-question results to `/kaggle/working/contexts.jsonl`.

From the lab worktree, build and verify with Python and `nbformat` installed.

```powershell
python kaggle/leanmem-eval/build_kernel.py --smoke-data "C:/Projects/My git Resolve/kaggle/longmemeval-full/data/longmemeval_s_cleaned.json"
```

Omit `--smoke-data` to build only. With it, the builder compiles the extracted
code cells and restored modules, then evaluates three local questions with
`NoopReranker`.
