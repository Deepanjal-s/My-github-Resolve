# Reader-size sweep

Compare how context breadth affects LongMemEval_s answer accuracy for the Qwen3 1.7B and 0.6B readers. Both runs use identical retrieved contexts and the same Qwen/Qwen3-4B-Instruct-2507 judge.

The builder uses the precision-packing keyword ranking and MiniLM rerank scores. It reranks the first 30 keyword hits, adding 3 points for user turns unless the question triggers the assistant-answer heuristic. Ties keep keyword order, and the rest of the keyword ranking follows unchanged.

The five default arms use reply pairing, zero recent share, and an 8,000-token packing budget. The fixed arms take the first 3, 5, 10, or 20 ranked hits before packing. The optional `--cut6` arm keeps hits within 6 adjusted score points of the best hit, with a cutoff of 1 to 20 hits. The full arm gives the packer the entire ranking and serves as the paired comparator.

Each GPU worker answers its shard of distinct question/context pairs with the reader and writes the raw answers. It then releases the model and CUDA cache, loads the judge, and writes the judged answers. The worker reuses the answer-accuracy prompts and greedy decoding. The reader chat template disables thinking. Reader answers marked [OOM] count as wrong.

## Build locally

Run from the repo root with Python 3.12 and nbformat installed. By default the builder reads the dataset, keyword ranking, and rerank scores from the main checkout at C:/Projects/My git Resolve.

```powershell
python kaggle/reader-size/build_kernel.py --reader Qwen/Qwen3-1.7B
python kaggle/reader-size/build_kernel.py --reader Qwen/Qwen3-0.6B
```

The private GPU notebook bundles are generated under kaggle/reader-size/kernel-1p7b and kaggle/reader-size/kernel-0p6b.

## Score outputs

Score each reader's output directory separately. It must contain contexts.jsonl, worker_count.txt, and the judged answers_*.jsonl files.

```powershell
python kaggle/precision-packing/score_answers.py path/to/1p7b-output --base 'full recent=0' --base-budget 8000 --summary reader_size_1p7b_summary.json
python kaggle/precision-packing/score_answers.py path/to/0p6b-output --base 'full recent=0' --base-budget 8000 --summary reader_size_0p6b_summary.json
```

The scorer writes both summaries to kaggle/precision-packing.
