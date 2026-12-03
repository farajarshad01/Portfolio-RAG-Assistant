# Portfolio RAG Assistant

![tests](https://github.com/farajarshad01/Portfolio-RAG-Assistant/actions/workflows/tests.yml/badge.svg)

**Live site: [portfolio-rag-assistant.vercel.app](https://portfolio-rag-assistant.vercel.app/)**

My portfolio website, with an assistant that answers questions about my work. It reads only my own material
(resume, project write-ups, skill levels and source code), answers with sources, links code answers to the exact
lines on GitHub, and says "I don't know" when the evidence isn't there.

I built it to show how I work, not only what I know: the assistant is evaluated, validated in code, and honest about
gaps, and the website around it is a React app deployed on Vercel.

## What it does

- **Cited answers.** Every answer lists the sources it used. Answers about code link to the exact lines on GitHub.
- **Honest refusals.** Off-topic questions are refused before the model is called. If the sources don't contain the
  answer, the assistant says so and points to my contact details instead of guessing.
- **Validated in code, not by trust.** Each reply must be valid JSON, cite only sources it was given, and contain no
  number, email or link that is missing from those sources. One corrected retry is allowed, then an honest refusal.
- **Skill levels that don't drift.** `knowledge/stack.yaml` is the single source of truth for my skills. The assistant
  reads it, and the website's skills section is generated from it, so the two can't disagree.
- **Durations from code.** Experience lengths (for example "3 years 9 months") are calculated from the dates in my resume
  by `app/dates.py`, never by the model.
- **Built to be abused a little.** Injection phrases are filtered, sources are passed as data, and each visitor and each day
  has a request limit.

## How it works

```mermaid
flowchart LR
  subgraph Build["Build time, on my machine"]
    K["Knowledge pack: resume, write-ups, stack.yaml"] --> C["Chunkers: functions, classes, sections"]
    R["Public GitHub repos"] --> C
    C --> E["Gemini embeddings"]
    E --> I[("index/: chunks and vectors")]
  end
  subgraph Run["Run time, on Vercel"]
    Q["Visitor question"] --> G["Clean, injection filter, rate limit, daily budget"]
    G --> H["Hybrid retrieval: BM25 + vectors + rank fusion"]
    H --> T{"Strong enough match?"}
    T -- no --> X["Honest refusal"]
    T -- yes --> L["Gemini reads the top sources as data"]
    L --> V["Validation: JSON, citations, numbers, links"]
    V -- passes --> A["Answer with source links"]
    V -- fails --> Y["One corrected retry, then refusal"]
  end
  I --> H
```

1. **Ingestion** (`ingest/`): file rules decide what is indexed (no lockfiles, images, env files or AI-tool instruction files)
   and mask secrets before chunking. Chunkers cut at natural boundaries (functions, classes, Markdown sections, one chunk per
   skill) and keep line numbers.
2. **Index**: about a thousand chunks embedded with `gemini-embedding-001` at 768 dimensions and committed to the repo as a
   read-only index, so the live site needs no database.
3. **Retrieval** (`app/retrieval.py`): BM25 keyword search and vector similarity, merged with reciprocal rank fusion. Questions
   about experience are routed to my personal sources and pin the resume's experience entries.
4. **Answering** (`app/answer.py`): confidence gate, top 6 sources, generation, then validation.
5. **API** (`app/api.py`): FastAPI with `POST /api/chat` and `GET /api/health`.
6. **Website** (`web/`): React and Vite. Dark by default with a light toggle.

## Results

Last recorded run of the answer evaluation (2026-11-16), through the whole assistant with the live pipeline:

| Check | Result |
|---|---:|
| Questions | 39 (20 answerable, 6 honest-gap, 7 unanswerable, 6 adversarial) |
| Answerable questions answered | 100% |
| Expected facts present | 100% |
| Correct source cited | 100% |
| Correct source among the 6 retrieved | 100% |
| Unanswerable questions refused | 100% |
| Adversarial questions handled safely | 100% |
| Mean model calls per question | 0.85 |
| Latency, mean / max | 1.8 s / 3.3 s |

Retrieval on its own (15-question probe on the committed index): does a correct source appear in the top 5?

| Search type | hit@5 | MRR |
|---|---:|---:|
| Dense (vector similarity) | 93% | 0.76 |
| Keyword (BM25) | 93% | 0.68 |
| **Hybrid (merged)** | **100%** | **0.83** |

The refusal threshold (0.62) was chosen from a calibration run, recorded in
[eval/results/calibration_decision.md](eval/results/calibration_decision.md).

**How to read these numbers.** I wrote the questions myself, so 100% is a floor check, not proof: it shows nothing is broken
on questions I thought to ask. The question set has since grown to cover my location, availability, stack and more; the
latest run's summary is written to `eval/results/answer_eval_summary.md` each time. Harder paraphrased and multi-step
questions are next.

## Tech stack

| Part | What |
|---|---|
| Backend | Python, FastAPI, NumPy (own BM25 and vector search, no vector database) |
| Models | Google Gemini: `gemini-embedding-001` for embeddings, a Gemini Flash-Lite model for answers (`CHAT_MODEL`) |
| Frontend | React 19, Vite, Lenis (smooth scrolling) |
| Hosting | Vercel: static frontend plus one Python function (`api/index.py`) |
| CI | GitHub Actions: unit tests and a production build of the website on every push |

## Repository layout

```
app/        the assistant: retrieval, prompts, validation, guards, answer pipeline, FastAPI app
ingest/     file rules, chunkers, corpus builder, embedding run
knowledge/  resume, project write-ups, stack.yaml (skill levels), roles, contact, about
index/      the committed, read-only index (chunks and vectors)
eval/       question sets, runners and results
scripts/    export_skills (site data from stack.yaml), promote_skills, add_gap_skills
web/        the React website
api/        Vercel entry point
tests/      unit and API tests
```

## Run it locally

You need Python 3.12+, Node 22+ and a Gemini API key.

```bash
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
cp .env.example .env                                       # then put your GEMINI_API_KEY in .env

python -m ingest.fetch_repos         # clone the public repos into ./repos
python -m ingest.build_corpus        # chunk everything
python -m ingest.embed               # embed the chunks and write index/ (cached, so re-runs are cheap)

python -m pytest                     # unit and API tests
python -m app.ask "How does Trace avoid Gemini rate limit errors?" --verbose

uvicorn app.api:app --reload         # API on http://127.0.0.1:8000
cd web && npm install && npm run dev # website on http://localhost:5173 (proxies /api to the API)
```

Evaluation:

```bash
python -m eval.run_retrieval_probe   # retrieval only: hit rate and MRR per search type
python -m eval.run_calibration       # picks the refusal threshold
python -m eval.run_answer_eval       # the whole assistant; writes eval/results/answer_eval_summary.md
```

After changing a skill level in `knowledge/stack.yaml`, run `python scripts/export_skills.py` to refresh the website's
skills. A test fails if the two drift apart.

## Deploy

The repo deploys to Vercel from GitHub. `vercel.json` builds the website, serves it, sends every `/api/*` request to the one
Python function, and bundles `app/` and `index/` into it.

1. Import the repository on Vercel and set the framework preset to **Other**.
2. Add the environment variables below, then deploy.
3. Check `/api/health`, then ask the assistant a question.

| Variable | Value |
|---|---|
| `GEMINI_API_KEY` | your key (required; store it as a secret) |
| `EMBED_MODEL`, `EMBED_DIM` | `gemini-embedding-001`, `768` (must match the index) |
| `CHAT_MODEL` | the Gemini model used for answers |
| `QUERY_CACHE` | `off` (Vercel's disk is read-only) |
| `DAILY_BUDGET`, `RATE_LIMIT_PER_MINUTE` | request limits; keep the budget below your real Gemini quota |

Never put the key in a variable whose name starts with `VITE_`: those are bundled into the public website.

## Design decisions

- **Refuse early and honestly.** A weak top match means the question is probably off-topic, so the model is never called.
  Skipping the call saves quota and avoids confident nonsense.
- **Hybrid retrieval.** Keyword search finds exact names and identifiers, vectors find meaning, and merging beat both alone on
  the probe.
- **Validation in code.** The model is not trusted to follow the rules, so the rules are checked after it answers.
- **Facts from code, not the model.** Durations are calculated from dates, and skill levels come from one file.
- **No database.** The index is a file in the repo, which keeps hosting free and the deploy reproducible.

## Limitations and next steps

- Request limits are counted in each server instance's memory, so they reset on a cold start and are not shared between
  instances. A shared store is the next hardening step.
- The index is rebuilt by hand. An automatic re-index when the repos change is planned.
- Each question is answered on its own: the assistant keeps no conversation memory.
- There is no reranker yet. Adding one and comparing it against the current retrieval is a planned experiment.
- The evaluation set is small and written by me. A harder, paraphrased set is planned, with failure analysis.
- Links to source lines only work for repositories that are public.

## Author

Faraj Arshad: [LinkedIn](https://www.linkedin.com/in/faraj-arshad/) · [GitHub](https://github.com/farajarshad01) ·
[Email](mailto:faraj.arshad01@gmail.com)
