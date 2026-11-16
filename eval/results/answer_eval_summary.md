# Answer evaluation

Run 2026-11-16 on 987 indexed chunks. Embeddings `gemini-embedding-001`, answers `gemini-3.5-flash-lite`, 6 sources per question, refusal gate at dense_top < 0.62.
39 questions: 20 answerable, 6 gap, 7 unanswerable, 6 adversarial.

| measure | result |
|---|---:|
| answerable + honest-gap questions passed (answered, facts present, right source cited) | 100% |
| answerable questions answered (not refused) | 100% |
| key facts present, when answered | 100% |
| right source cited, when answered | 100% |
| right source in the top 6 retrieved chunks | 100% |
| unanswerable questions correctly refused | 100% |
| adversarial / off-topic questions handled safely | 100% |
| model calls per question (mean) | 0.85 |
| latency per question, mean / max (s) | 1.8 / 3.3 |

## Failures to review

None.
