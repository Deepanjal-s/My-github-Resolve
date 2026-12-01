# Judge cross-check (fixed/broken, exact sign test)

| Comparison | qwen | gemini-3.1-flash-lite-preview | gpt-5.4-nano-2026-03-17 | claude-sonnet-5 | majority |
|---|---|---|---|---|---|
| cut6 | 61/31, p=0.0023 | 57/30, p=0.005 | 52/36, p=0.11 | 58/30, p=0.0037 | 55/30, p=0.0088 |
| top5 | 53/33, p=0.04 | 55/30, p=0.0088 | 54/30, p=0.012 | 59/26, p=0.00045 | 54/29, p=0.008 |
| top3 | 57/55, p=0.92 | 61/53, p=0.51 | 57/56, p=1 | 59/50, p=0.44 | 57/51, p=0.63 |
| +near vs top5 | 22/52, p=0.00064 | 21/52, p=0.00037 | 20/54, p=9.6e-05 | 19/55, p=3.4e-05 | 19/51, p=0.00017 |
| +random vs top5 | 27/48, p=0.02 | 23/52, p=0.0011 | 20/57, p=2.9e-05 | 18/54, p=2.6e-05 | 20/51, p=0.0003 |

## Accuracy (%) by judge

| Arm | qwen | gemini-3.1-flash-lite-preview | gpt-5.4-nano-2026-03-17 | claude-sonnet-5 | majority |
|---|---|---|---|---|---|
| control recent=0.5|4000 @out | 64.1 | 62.0 | 60.5 | 62.8 | 61.8 |
| cut4 recent=0|8000 @out-adaptive | 61.4 | 58.9 | 58.5 | 58.9 | 58.7 |
| cut6 recent=0|8000 @out-adaptive | 68.3 | 64.9 | 64.1 | 64.5 | 64.3 |
| full recent=0|8000 @out-matched | 62.0 | 59.3 | 60.8 | 58.7 | 59.1 |
| top10 recent=0|8000 @out | 65.1 | 62.6 | 62.2 | 62.2 | 62.0 |
| top20 recent=0|8000 @out | 63.0 | 61.0 | 61.2 | 60.5 | 60.5 |
| top3 recent=0|8000 @out-adaptive | 62.4 | 61.0 | 61.0 | 60.5 | 60.3 |
| top5 recent=0|8000 @out | 66.2 | 64.5 | 65.8 | 65.6 | 64.3 |
| top5 recent=0|8000 @out-adaptive | 66.2 | 64.5 | 65.8 | 65.6 | 64.3 |
| top5 recent=0|8000 @out-distractor | 66.2 | 64.5 | 65.8 | 65.6 | 64.3 |
| top5+near20 recent=0|8000 @out-distractor | 59.9 | 58.0 | 58.7 | 58.0 | 57.6 |
| top5+rand20 recent=0|8000 @out-distractor | 61.8 | 58.5 | 58.0 | 58.0 | 57.8 |
