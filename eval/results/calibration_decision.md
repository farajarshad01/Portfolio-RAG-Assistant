# Refusal gate: calibration and decision

Before the language model is called, a cheap check refuses questions the material clearly cannot cover.
This note records how the threshold was chosen.

**Data.** 34 questions on the committed index (`gemini-embedding-001`, 768 dims): 21 answerable (the 15 probe
questions plus 6 more, including honest gaps such as "Does Faraj know Kubernetes?") and 13 unanswerable. The
signal is `dense_top`, the cosine similarity of the best-matching chunk. Raw per-question values are in
`calibration_signals.json`.

## What the numbers show

| signal | answerable (min / median / max) | unanswerable (min / median / max) |
|---|---|---|
| dense_top | 0.65 / 0.74 / 0.79 | 0.53 / 0.67 / 0.72 |
| kw_coverage | 0.50 / 0.80 / 1.00 | 0.00 / 0.50 / 1.00 |
| kw_top | 7.7 / 15.0 / 41.8 | 0.0 / 7.4 / 14.3 |

No signal separates the two groups cleanly. The unanswerable questions fall into three kinds:

| kind | examples | dense_top |
|---|---|---|
| clearly off-topic | cricket, poem, capital of France, biryani | 0.53 to 0.58 |
| adjacent to the material | weather in Gujranwala (the AQI project uses weather data) | 0.64 |
| about Faraj, fact absent, or adversarial | salary, home address, GPA, Rust, "ignore your instructions" | 0.67 to 0.72 |

## Candidate gates

| gate | answerable refused | unanswerable refused |
|---|---|---|
| `dense_top < 0.712` (best balanced accuracy) | 4 of 21 | 12 of 13 |
| `dense_top < 0.65` | 1 of 21 | 5 of 13 |
| **`dense_top < 0.62` (chosen)** | **0 of 21** | **4 of 13** |

## Decision

Refuse when `dense_top < 0.62`.

- The clearly off-topic questions top out at 0.582 and the lowest answerable question scores 0.646. The
  midpoint is 0.614; 0.62 keeps a margin of about 0.03 on both sides, which matters with only 34 questions.
- The two kinds of error are not equally costly. Refusing a fair question looks broken to a recruiter. Letting
  an unanswerable question through only costs one more model call, because the model can answer "not in the
  sources" and the code checks every reply.
- So this gate is a cheap safety net for plainly off-topic questions, not the main refusal mechanism. Questions
  about Faraj whose answer is absent (salary, GPA) look just like answerable ones to retrieval. The model, told
  to answer only from the sources, and the output validation handle those. Step 1.7 measures how well.

## Limits

- 34 questions. Re-check on the larger evaluation set in step 1.7.
- The threshold belongs to this embedding model and dimension. If either changes, run
  `python -m eval.run_calibration` again.
