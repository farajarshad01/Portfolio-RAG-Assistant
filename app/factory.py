"""Wire the pieces together from settings (used by the command line now, and by the API next)."""
from __future__ import annotations

from app.answer import AnswerPipeline
from app.config import Settings
from app.embeddings import CachedEmbedder, GeminiEmbedder
from app.guards import AnswerCache, DailyBudget, InMemoryCounter, RateLimiter
from app.index import load_index
from app.llm import GeminiLLM
from app.retrieval import Retriever


def build_pipeline(settings: Settings, index_dir: str = "index", query_cache_path: str | None = "data/query_cache.json",
                   with_guards: bool = True) -> AnswerPipeline:
    index = load_index(index_dir, settings.embed_model, settings.embed_dim)
    embedder = GeminiEmbedder(settings.gemini_api_key, settings.embed_model, settings.embed_dim)
    if query_cache_path:                                   # disk cache: fine on a laptop, not on a serverless host
        embedder = CachedEmbedder(embedder, query_cache_path)
    counter = InMemoryCounter()
    return AnswerPipeline(
        Retriever(index, embedder),
        GeminiLLM(settings.gemini_api_key, settings.chat_model),
        refuse_below_dense=settings.refuse_below_dense,
        top_k=settings.top_k,
        max_question_chars=settings.max_question_chars,
        budget=DailyBudget(counter, settings.daily_budget) if with_guards else None,
        limiter=RateLimiter(counter, settings.rate_limit_per_minute) if with_guards else None,
        cache=AnswerCache() if with_guards else None,
    )
