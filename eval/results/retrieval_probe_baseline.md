# Retrieval probe: baseline

Index: 987 chunks, `gemini-embedding-001`, 768 dimensions. 15 questions, top 5 results per search type.
Each number is the rank of the first chunk from a file that can answer the question (`-` means not in the top 5).

| dense | keyword | hybrid | question |
|---:|---:|---:|---|
| 1 | 1 | 1 | How does Trace avoid Gemini rate limit errors? |
| 1 | 1 | 1 | How is the resume to job match score calculated? |
| 2 | - | 3 | Which skills is Faraj still learning? |
| 1 | 1 | 1 | What roles is Faraj looking for? |
| 1 | 1 | 1 | How can I contact Faraj? |
| 2 | 1 | 1 | Which models did Faraj compare in the AQI predictor and which one won? |
| 3 | 2 | 3 | Where does Promptify call the Shopify GraphQL API? |
| 1 | 2 | 1 | How does Origin IV hash passwords and store sessions? |
| 1 | 5 | 3 | Which GitHub Actions workflows run the AQI pipelines? |
| 1 | 2 | 1 | What did Faraj work on during the 10 Pearls internship? |
| 1 | 1 | 1 | How does the portfolio site handle images with different aspect ratios? |
| - | 1 | 2 | Which job platforms can Trace scrape? |
| 2 | 5 | 1 | What automated tests does Trace have? |
| 1 | 1 | 1 | Does Faraj have experience with Docker? |
| 2 | 3 | 1 | Which Gemini model does Promptify use? |

| search type | hit@5 | MRR |
|---|---:|---:|
| dense (vector similarity) | 93% | 0.76 |
| keyword (BM25) | 93% | 0.68 |
| **hybrid (merged)** | **100%** | **0.83** |

## What this shows

- Each single method missed one question, and in different ways. Dense missed "Which job platforms can Trace
  scrape?" (it needs exact names such as Greenhouse and Lever). Keyword missed "Which skills is Faraj still
  learning?" (the word "learning" also appears in "Machine Learning").
- The merged ranking found a correct source for every question.
- Hybrid was not best on every question. On 4 of 15 it ranked the answer lower than the better single method,
  because merging gives both lists equal weight, so a noisy list can pull a good result down.

## Limits of this measurement

- 15 questions written by the author, with fairly direct wording. One question moves MRR by about 0.05, so the
  gaps between methods are suggestive, not proven.
- It checks retrieval only (is a correct source in the top 5), not the final answer.
- The larger evaluation set (answerable, unanswerable and adversarial questions) is step 1.7. Tuning will use
  that set, not these 15 questions, to avoid fitting the settings to this test.
