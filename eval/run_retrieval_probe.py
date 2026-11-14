"""A first, cheap measurement of retrieval quality (needs GEMINI_API_KEY; about 15 embedding calls).

    python -m eval.run_retrieval_probe

For each question we ask: does any of the top-k chunks come from a file that can answer it?
  hit@k   share of questions where the answer's source appears in the top k
  MRR     mean of 1/rank of the first correct source (1.0 = always first, 0 = never found)
This only judges retrieval, not the final answer. Step 1.7 adds answer-level checks.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from app.config import load_settings
from app.embeddings import CachedEmbedder, GeminiEmbedder, is_quota_exhausted, quota_help
from app.index import load_index
from app.retrieval import Retriever

MODES = ("dense", "bm25", "hybrid")


def first_hit_rank(hits, expect: list[str]) -> int | None:
    for rank, h in enumerate(hits, 1):
        key = f"{h.chunk.get('project') or ''}/{h.chunk['path']}".lower()
        if any(e.lower() in key for e in expect):
            return rank
    return None


def evaluate(retriever: Retriever, questions: list[dict], k: int = 5, pause: float = 0.0) -> dict:
    rows = []
    for q in questions:
        row = {"q": q["q"]}
        for mode in MODES:
            row[mode] = first_hit_rank(retriever.search(q["q"], k=k, mode=mode), q["expect"])
        rows.append(row)
        if pause:
            time.sleep(pause)
    summary = {}
    for mode in MODES:
        ranks = [r[mode] for r in rows]
        summary[mode] = {
            "hit@k": sum(x is not None for x in ranks) / len(rows),
            "mrr": sum(1 / x for x in ranks if x) / len(rows),
        }
    return {"k": k, "rows": rows, "summary": summary}


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--questions", default="eval/retrieval_probe.json")
    ap.add_argument("--index", default="index")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--cache", default="data/query_cache.json", help="where query embeddings are remembered")
    ap.add_argument("--no-cache", action="store_true")
    a = ap.parse_args()
    try:
        settings = load_settings()
        index = load_index(a.index, settings.embed_model, settings.embed_dim)
    except Exception as exc:  # noqa: BLE001
        print(exc)
        return 1
    questions = json.loads(Path(a.questions).read_text(encoding="utf-8"))
    embedder = GeminiEmbedder(settings.gemini_api_key, settings.embed_model, settings.embed_dim)
    retriever = Retriever(index, embedder if a.no_cache else CachedEmbedder(embedder, a.cache))
    try:
        result = evaluate(retriever, questions, a.k, pause=0.5)
    except Exception as exc:  # noqa: BLE001
        if is_quota_exhausted(exc):
            print(quota_help(exc))
            print("Questions embedded before the limit are saved, so the next run continues where this one stopped.")
            return 2
        raise

    show = lambda r: "-" if r is None else str(r)  # noqa: E731
    print(f"\nFirst correct source within top {a.k} (rank, or - if missing)\n")
    print(f"{'dense':>6} {'keyword':>8} {'hybrid':>7}   question")
    for row in result["rows"]:
        print(f"{show(row['dense']):>6} {show(row['bm25']):>8} {show(row['hybrid']):>7}   {row['q']}")
    print("\nSummary")
    for mode in MODES:
        s = result["summary"][mode]
        print(f"  {mode:7s} hit@{a.k} = {s['hit@k']:.0%}   MRR = {s['mrr']:.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
