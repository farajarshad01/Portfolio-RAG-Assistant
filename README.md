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
| 1.5 | Retrieval (dense + keyword search, merged) | code done; needs your first search run |
| 1.6 | FastAPI `/chat` with citations and refusal | |
| 1.7 | First 30 evaluation questions and runner | |

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
python -m ingest.fetch_repos          # clones the public repos into ./repos
python -m ingest.build_corpus         # writes data/chunks.jsonl and prints a report
python -m pytest                      # 47 tests (use `python -m`: works even when `pytest` is not on PATH)

cp .env.example .env                  # then put your GEMINI_API_KEY in .env
python -m ingest.embed --dry-run      # plan only: counts, tokens, minutes. No API calls
python -m ingest.embed --limit 5      # cheap key test (exit code 3 is expected: index not complete)
python -m ingest.embed                # full run; writes index/ (commit it)

python -m app.search "How does Trace avoid Gemini rate limit errors?" --mode all   # dense vs keyword vs hybrid
python -m eval.run_retrieval_probe    # 15-question retrieval check (hit rate and MRR per search type)
```

## How ingestion works

1. **Rules** (`ingest/rules.py`): decide which files are indexed (no lockfiles, CSS, images, env files, or
   AI-tool instruction files such as `AGENTS.md`) and mask secrets before anything is cut into chunks.
2. **Chunkers** (`ingest/chunkers.py`): cut each file at its natural boundaries (functions, classes,
   Markdown sections, one entry per skill) and keep line numbers.
3. **Corpus builder** (`ingest/build_corpus.py`): attaches metadata (project, path, GitHub permalink) and a
   short context line used only for embeddings, then runs a final check that no secret-shaped text remains.

Contact details in the knowledge pack are intentionally not masked: the owner chose to share them.
