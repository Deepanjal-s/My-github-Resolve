# Paired error analysis

Post hoc, descriptive analysis of saved 4B outputs. Fixed means the arm alone was correct and broken means the baseline alone was correct, using saved judge correctness flags. Each axis crosses two binary indicators, giving four states per axis. All evidence means at least one has_answer turn from every session with a marked turn. Position is the zero-based index of the first retained evidence message divided by the number of history messages, excluding headers and prompt text. Rendering orders sessions by date with haystack order as the tie-breaker and orders turns by numeric index. Deltas are arm minus baseline.

## cut6 vs full 8k

479 paired questions.

| Paired outcome | All in both | All in arm only | All in baseline only | All in neither | Total |
| --- | --- | --- | --- | --- | --- |
| Fixed | 51 | 0 | 5 | 5 | 61 |
| Broken | 14 | 0 | 15 | 2 | 31 |
| Both correct | 244 | 0 | 16 | 6 | 266 |
| Neither correct | 52 | 0 | 22 | 47 | 121 |

### Position and length with all evidence in both contexts

| Outcome | n | Metric | Arm mean / median | Baseline mean / median | Paired delta mean / median |
| --- | --- | --- | --- | --- | --- |
| Fixed | 51 | First evidence index / messages | 0.098 / 0.000 | 0.273 / 0.214 | -0.174 / -0.143 |
| Fixed | 51 | Messages | 7.216 / 6.000 | 28.608 / 28.000 | -21.392 / -24.000 |
| Broken | 14 | First evidence index / messages | 0.136 / 0.000 | 0.372 / 0.394 | -0.236 / -0.198 |
| Broken | 14 | Messages | 7.286 / 7.000 | 30.786 / 28.000 | -23.500 / -20.000 |

### Breakdown by question type

| Question type | n | Fixed | Broken | Both correct | Neither correct |
| --- | --- | --- | --- | --- | --- |
| knowledge-update | 72 | 8 | 3 | 56 | 5 |
| multi-session | 125 | 21 | 11 | 38 | 55 |
| single-session-assistant | 56 | 3 | 1 | 52 | 0 |
| single-session-preference | 30 | 4 | 3 | 16 | 7 |
| single-session-user | 64 | 8 | 2 | 53 | 1 |
| temporal-reasoning | 132 | 17 | 11 | 51 | 53 |

## top5 + random vs top5

479 paired questions.

| Paired outcome | All in both | All in arm only | All in baseline only | All in neither | Total |
| --- | --- | --- | --- | --- | --- |
| Fixed | 22 | 0 | 0 | 5 | 27 |
| Broken | 43 | 0 | 0 | 5 | 48 |
| Both correct | 246 | 0 | 0 | 23 | 269 |
| Neither correct | 59 | 0 | 0 | 76 | 135 |

### Position and length with all evidence in both contexts

| Outcome | n | Metric | Arm mean / median | Baseline mean / median | Paired delta mean / median |
| --- | --- | --- | --- | --- | --- |
| Fixed | 22 | First evidence index / messages | 0.383 / 0.361 | 0.122 / 0.000 | 0.261 / 0.248 |
| Fixed | 22 | Messages | 31.318 / 30.000 | 8.545 / 8.000 | 22.773 / 22.000 |
| Broken | 43 | First evidence index / messages | 0.388 / 0.300 | 0.226 / 0.125 | 0.163 / 0.118 |
| Broken | 43 | Messages | 33.465 / 32.000 | 8.093 / 8.000 | 25.372 / 24.000 |

### Breakdown by question type

| Question type | n | Fixed | Broken | Both correct | Neither correct |
| --- | --- | --- | --- | --- | --- |
| knowledge-update | 72 | 3 | 7 | 55 | 7 |
| multi-session | 125 | 8 | 13 | 42 | 62 |
| single-session-assistant | 56 | 1 | 4 | 49 | 2 |
| single-session-preference | 30 | 3 | 5 | 17 | 5 |
| single-session-user | 64 | 2 | 5 | 55 | 2 |
| temporal-reasoning | 132 | 10 | 14 | 51 | 57 |

## top5 + near vs top5

479 paired questions.

| Paired outcome | All in both | All in arm only | All in baseline only | All in neither | Total |
| --- | --- | --- | --- | --- | --- |
| Fixed | 15 | 0 | 0 | 7 | 22 |
| Broken | 43 | 0 | 0 | 9 | 52 |
| Both correct | 246 | 0 | 0 | 19 | 265 |
| Neither correct | 66 | 0 | 0 | 74 | 140 |

### Position and length with all evidence in both contexts

| Outcome | n | Metric | Arm mean / median | Baseline mean / median | Paired delta mean / median |
| --- | --- | --- | --- | --- | --- |
| Fixed | 15 | First evidence index / messages | 0.349 / 0.417 | 0.149 / 0.000 | 0.200 / 0.217 |
| Fixed | 15 | Messages | 27.867 / 28.000 | 8.267 / 8.000 | 19.600 / 20.000 |
| Broken | 43 | First evidence index / messages | 0.336 / 0.286 | 0.184 / 0.000 | 0.151 / 0.100 |
| Broken | 43 | Messages | 28.605 / 28.000 | 8.186 / 8.000 | 20.419 / 20.000 |

### Breakdown by question type

| Question type | n | Fixed | Broken | Both correct | Neither correct |
| --- | --- | --- | --- | --- | --- |
| knowledge-update | 72 | 3 | 8 | 54 | 7 |
| multi-session | 125 | 7 | 13 | 42 | 63 |
| single-session-assistant | 56 | 1 | 4 | 49 | 2 |
| single-session-preference | 30 | 1 | 5 | 17 | 7 |
| single-session-user | 64 | 0 | 8 | 52 | 4 |
| temporal-reasoning | 132 | 10 | 14 | 51 | 57 |

## Illustrative pairs

Examples are illustrative post hoc selections. For each requested outcome, the first two question IDs with full evidence in both contexts are shown. Whitespace is collapsed and each text field is limited to 240 characters.

### Fixed by cut6 (00ca467f)

- **Question.** How many doctor's appointments did I go to in March?
- **Gold.** 2
- **cut6.** You went to 3 doctor's appointments in March: 1. Orthopedic surgeon, Dr. Thompson – March 20th (knee follow-up) 2. Primary care physician, Dr. Smith – March 3rd (bronchitis diagnosis) 3. Neurologist, Dr. Johnson – April 1st (EMG test … (judge: 'Yes', 14 messages, first evidence: 0/14 = 0.000)
- **full 8k.** You went to three doctor's appointments in March: 1. With your orthopedic surgeon, Dr. Thompson, on March 20th (knee follow-up). 2. With your primary care physician, Dr. Smith, on March 3rd (bronchitis diagnosis). 3. With your … (judge: 'No', 30 messages, first evidence: 0/30 = 0.000)

### Fixed by cut6 (0100672e)

- **Question.** How much did I spend on each coffee mug for my coworkers?
- **Gold.** $12
- **cut6.** You spent $60 in total on coffee mugs for your coworkers, which means $12 per mug (since there are 5 mugs). (judge: 'yes', 8 messages, first evidence: 0/8 = 0.000)
- **full 8k.** You spent $60 on coffee mugs for your coworkers. (judge: 'no', 34 messages, first evidence: 16/34 = 0.471)

### Broken by cut6 (06878be2)

- **Question.** Can you suggest some accessories that would complement my current photography setup?
- **Gold.** The user would prefer suggestions of Sony-compatible accessories or high-quality photography gear that can enhance their photography experience. They may not prefer suggestions of other brands' equipment or low-quality gear.
- **cut6.** Based on the provided chat history, there are no suggestions for accessories that complement a photography setup. The previous conversations covered topics like candle styling, healthy snacks, camera bags for Sony cameras, npm … (judge: 'No', 14 messages, first evidence: 8/14 = 0.571)
- **full 8k.** I cannot provide specific recommendations for accessories that complement your photography setup without knowing the details of your current equipment. Please share more information about your camera, lenses, and workflow so I can offer … (judge: 'yes', 28 messages, first evidence: 18/28 = 0.643)

### Broken by cut6 (09ba9854)

- **Question.** How much will I save by taking the train from the airport to my hotel instead of a taxi?
- **Gold.** $50
- **cut6.** You would save approximately $30–40 by taking the train instead of a taxi. Train cost: ~$9–11 (airport to Shinjuku) + ~$10–15 (taxi from Shinjuku to hotel) = ~$20–26 Taxi cost: ~$60 Savings: ~$34–$40. Note: Actual savings depend on your … (judge: 'no', 8 messages, first evidence: 0/8 = 0.000)
- **full 8k.** By taking the train from Narita Airport to Shinjuku Station (approximately ¥3,020–¥2,520), you can save significantly compared to a taxi, which costs around ¥15,000–¥20,000 (about $140–$180 USD). For example: - Train (N'EX or Keisei … (judge: 'yes', 36 messages, first evidence: 12/36 = 0.333)

### Broken by top5 + random (0100672e)

- **Question.** How much did I spend on each coffee mug for my coworkers?
- **Gold.** $12
- **top5 + random.** You spent $60 on coffee mugs for your coworkers. (judge: 'no', 31 messages, first evidence: 18/31 = 0.581)
- **top5.** You spent $60 in total on coffee mugs for your coworkers, which means $12 per mug (since there are 5 mugs). (judge: 'yes', 8 messages, first evidence: 0/8 = 0.000)

### Broken by top5 + random (06878be2)

- **Question.** Can you suggest some accessories that would complement my current photography setup?
- **Gold.** The user would prefer suggestions of Sony-compatible accessories or high-quality photography gear that can enhance their photography experience. They may not prefer suggestions of other brands' equipment or low-quality gear.
- **top5 + random.** I don't have information about your current photography setup, so I can't recommend specific accessories. Please provide details about your gear (e.g., camera model, lenses, tripod) so I can offer tailored suggestions. (judge: 'no', 30 messages, first evidence: 18/30 = 0.600)
- **top5.** I don't have specific information about your current photography setup to recommend complementary accessories. Please provide more details about your gear (e.g., camera model, lenses, tripod, etc.) so I can give you tailored suggestions. (judge: 'yes', 8 messages, first evidence: 4/8 = 0.500)
