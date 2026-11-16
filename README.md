# Portfolio RAG Assistant

![tests](https://github.com/farajarshad01/portfolio-rag-assistant/actions/workflows/tests.yml/badge.svg)

A public assistant that answers questions about Faraj Arshad's work, grounded only in his own material
(resume, project write-ups, skill levels, and source code), with cited answers and refusal when the
evidence is missing.

## Status

| Step | What | State |
|---|---|---|
| 1.1 | Repo skeleton and configuration | done |
| 1.2 | Knowledge pack (`knowledge/`) | done |
| 1.3 | Ingestion: file rules, redaction, chunking | done |
| 1.4 | Embedding build and index file | done (987 chunks, index committed) |
| 1.5 | Retrieval (dense + keyword search, merged) | done (hybrid: 100% hit@5 on a 15-question probe) |
| 1.6a | Answer pipeline: cited answers, validation, refusal, guards | done (needs your first real run) |
| 1.6b | FastAPI `/api/chat` and `/api/health` | code done (its 7 tests run once the dev requirements are installed) |
| 1.7 | Answer evaluation: 39 questions and a runner | code done; needs your first run |

## Results so far

Retrieval probe on the committed index (987 chunks): does a correct source appear in the top 5 results?

| search type | hit@5 | MRR |
|---|---:|---:|
| dense (vector similarity) | 93% | 0.76 |
| keyword (BM25) | 93% | 0.68 |
| **hybrid (merged)** | **100%** | **0.83** |

Only 15 questions, so treat these as a baseline, not a verdict. Details and the per-question table:
[eval/results/retrieval_probe_baseline.md](eval/results/retrieval_probe_baseline.md). A larger evaluation set
(including unanswerable and adversarial questions) comes with step 1.7.

## How an answer is produced

question, then cleaned, then (cache, rate limit, daily budget), then a confidence gate for plainly off-topic
questions, then hybrid retrieval of the top 6 chunks, then the language model (sources passed as data), then
validation in code before anything is shown. The reply must be valid JSON, cite only sources it was given, and
contain no number, email or link that is missing from the cited sources. One corrected retry is allowed; after
that the visitor gets an honest refusal. The threshold choice is recorded in
[eval/results/calibration_decision.md](eval/results/calibration_decision.md).

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
python -m ingest.fetch_repos          # clones the public repos into ./repos
python -m ingest.build_corpus         # writes data/chunks.jsonl and prints a report
python -m pytest                      # 111 tests (the 7 API tests need the dev requirements) (use `python -m`: works even when `pytest` is not on PATH)

cp .env.example .env                  # then put your GEMINI_API_KEY in .env
python -m ingest.embed --dry-run      # plan only: counts, tokens, minutes. No API calls
python -m ingest.embed --limit 5      # cheap key test (exit code 3 is expected: index not complete)
python -m ingest.embed                # full run; writes index/ (commit it)

python -m app.search "How does Trace avoid Gemini rate limit errors?" --mode all   # dense vs keyword vs hybrid
python -m eval.run_retrieval_probe    # 15-question retrieval check (hit rate and MRR per search type)
python -m eval.run_calibration        # signal spread for answerable vs unanswerable questions (sets the refusal threshold)
python -m app.ask "How does Trace avoid Gemini rate limit errors?" --verbose   # full pipeline, uses your Gemini key

pip install -r requirements-dev.txt   # once more: adds fastapi, uvicorn and httpx
uvicorn app.api:app --reload          # web API on http://127.0.0.1:8000 (interactive docs at /docs)

python -m eval.run_answer_eval        # 39 questions through the whole assistant; writes eval/results/answer_eval_summary.md
```

Try the API from PowerShell (in a second terminal, while uvicorn is running):

```
Invoke-RestMethod http://127.0.0.1:8000/api/health
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/api/chat -ContentType "application/json" -Body '{"question":"Does Faraj know Docker?"}'
```

## How ingestion works

1. **Rules** (`ingest/rules.py`): decide which files are indexed (no lockfiles, CSS, images, env files, or
   AI-tool instruction files such as `AGENTS.md`) and mask secrets before anything is cut into chunks.
2. **Chunkers** (`ingest/chunkers.py`): cut each file at its natural boundaries (functions, classes,
   Markdown sections, one entry per skill) and keep line numbers.
3. **Corpus builder** (`ingest/build_corpus.py`): attaches metadata (project, path, GitHub permalink) and a
   short context line used only for embeddings, then runs a final check that no secret-shaped text remains.

Contact details in the knowledge pack are intentionally not masked: the owner chose to share them.
