"""Ask the index a question from the command line (needs GEMINI_API_KEY to embed the question).

    python -m app.search "How does Trace avoid Gemini rate limit errors?"
    python -m app.search "password hashing" --type code --project "Origin IV"
    python -m app.search "Which skills is he learning?" --mode all     # dense vs keyword vs hybrid
"""
from __future__ import annotations

import argparse
import sys

from app.config import load_settings
from app.embeddings import CachedEmbedder, GeminiEmbedder, is_quota_exhausted, quota_help
from app.index import load_index
from app.retrieval import Hit, Retriever


def format_hit(rank: int, h: Hit, show_text: bool = False) -> str:
    c = h.chunk
    where = c["path"] + (f"#L{c['start_line']}-L{c['end_line']}" if c.get("start_line") else "")
    label = c.get("name") or c.get("section") or ""
    if h.dense_score is not None and h.bm25_score is not None:       # hybrid
        parts = [f"fused {h.score:.4f}", f"dense #{h.dense_rank or '-'} ({h.dense_score:.2f})",
                 f"keyword #{h.bm25_rank or '-'} ({h.bm25_score:.1f})"]
    elif h.dense_score is not None:                                  # dense only
        parts = [f"dense {h.dense_score:.2f}"]
    else:                                                            # keyword only
        parts = [f"keyword {h.bm25_score:.1f}"]
    body = c["text"] if show_text else " ".join(c["text"].split())[:150]
    return (f"{rank}. [{c['source_type']}] {c.get('project') or '-'} | {where} | {label}\n"
            f"   {' | '.join(parts)}\n   {body}")


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):           # Windows consoles often cannot print every character
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("query")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--mode", choices=["hybrid", "dense", "bm25", "all"], default="hybrid")
    ap.add_argument("--type", action="append", dest="types", help="source type filter, repeatable (code, readme, writeup, stack, ...)")
    ap.add_argument("--project", action="append", dest="projects", help="project filter, repeatable")
    ap.add_argument("--show-text", action="store_true")
    ap.add_argument("--index", default="index")
    ap.add_argument("--cache", default="data/query_cache.json", help="where query embeddings are remembered")
    ap.add_argument("--no-cache", action="store_true")
    a = ap.parse_args(argv)

    try:
        settings = load_settings()
        index = load_index(a.index, settings.embed_model, settings.embed_dim)
    except Exception as exc:  # noqa: BLE001
        print(exc)
        return 1
    embedder = GeminiEmbedder(settings.gemini_api_key, settings.embed_model, settings.embed_dim)
    retriever = Retriever(index, embedder if a.no_cache else CachedEmbedder(embedder, a.cache))
    modes = ["dense", "bm25", "hybrid"] if a.mode == "all" else [a.mode]
    for mode in modes:
        print(f"\n=== {mode} ===")
        try:
            hits = retriever.search(a.query, a.k, mode, set(a.types or []) or None, set(a.projects or []) or None)
        except Exception as exc:  # noqa: BLE001
            if is_quota_exhausted(exc):
                print(quota_help(exc))
                return 2
            raise
        if not hits:
            print("(no results)")
        for rank, h in enumerate(hits, 1):
            print(format_hit(rank, h, a.show_text))
    return 0


if __name__ == "__main__":
    sys.exit(main())
