# Larger-reader choice (made 1 Dec 2026 from pilot.json only; pilot_verdicts_sealed.json NOT opened)

- 6/6 prompts completed, no OOM. Peak reserved 12.87 / 12.39 GB per T4 (< 14.5 GB rule).
- Reader wall time: 5-12 s for 1.4-3.1k-token prompts, 24 s for ~7k, 47.8 s worst (7.7k). Judge ~0.3 s/prompt.
- Conservative projection per README rule: 48.1 s x ceil(1979/2) = ~13.2 h per card (assumes every prompt is as slow as
  the slowest full prompt). Cap arms are much shorter than full, so expected ~4-7 h. Remaining weekly quota is not visible
  from the CLI; the 4B anchor (~3-5 h) is the only other run this week.
- Decision: **Qwen3-14B NF4** (rule passes on memory; projection fits a 30 h weekly quota). Risk: Kaggle's 12 h
  per-session limit if real throughput is near the worst case. If the 14B run times out, rerun as arm shards, not 8B.
