"""Finding the chunks that answer a question.

Two searches run side by side, then their rankings are merged:
  dense   meaning-based: compares the question's vector with every chunk vector
  bm25    keyword-based: scores chunks by how many (and how rare) question words they contain
Dense search finds paraphrases ("avoid rate limits" ~ "circuit breaker"); keyword search finds exact
names ("hashSync", "shopify_service") that embeddings often blur. Merging them is the standard fix.
Everything here is plain Python and numpy, so it runs on a serverless host with no extra libraries.
"""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np

from app.embeddings import Embedder
from app.index import Index

STOPWORDS = {
    "the", "an", "is", "are", "was", "were", "of", "to", "in", "on", "for", "and", "or", "how", "does", "do",
    "did", "what", "which", "where", "who", "with", "from", "by", "it", "its", "this", "that", "be", "as",
    "at", "can", "you", "he", "his", "her", "has", "have", "any", "about",
}
_OWNER_WORDS = {"faraj", "arshad"}
_RUN = re.compile(r"[A-Za-z0-9_]+")
_CAMEL = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")


def tokenize(text: str) -> list[str]:
    """Words for keyword search. Identifiers keep their whole form AND their parts, so a search for
    'submit' finds `handleSubmit` and a search for `handle_submit` finds the exact name."""
    tokens: list[str] = []
    for run in _RUN.findall(text):
        whole = run.lower().strip("_")
        parts = [p.lower() for p in re.split(r"_+|\s+", _CAMEL.sub(" ", run)) if p]
        tokens.append(whole)
        if len(parts) > 1:
            tokens.extend(parts)
    return [t for t in tokens if len(t) > 1 and t not in STOPWORDS]


class BM25:
    """The classic keyword-ranking formula (Okapi BM25).
    Score = sum over query words of  rarity(word) x how often the chunk uses it (with diminishing returns),
    adjusted for chunk length so long chunks do not win just by being long."""

    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b, self.n = k1, b, len(docs)
        self.doc_len = np.array([len(d) for d in docs], dtype=np.float64)
        self.avgdl = float(self.doc_len.mean()) if self.n else 0.0
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for i, doc in enumerate(docs):
            for term, freq in Counter(doc).items():
                self.postings[term].append((i, freq))
        self.idf = {t: math.log(1 + (self.n - len(p) + 0.5) / (len(p) + 0.5)) for t, p in self.postings.items()}

    def scores(self, query_tokens: list[str]) -> np.ndarray:
        s = np.zeros(self.n)
        for term in set(query_tokens):
            for i, f in self.postings.get(term, ()):
                norm = f + self.k1 * (1 - self.b + self.b * self.doc_len[i] / self.avgdl)
                s[i] += self.idf[term] * f * (self.k1 + 1) / norm
        return s


def rrf(rankings: list[list[int]], k: int = 60) -> dict[int, float]:
    """Reciprocal Rank Fusion. The two searches score on different scales, so their raw scores cannot
    be added. Ranks can: a chunk earns 1/(k + rank) from each list it appears in."""
    fused: dict[int, float] = defaultdict(float)
    for ranking in rankings:
        for rank, idx in enumerate(ranking, 1):
            fused[idx] += 1.0 / (k + rank)
    return dict(fused)


def bm25_text(c: dict) -> str:
    """What keyword search reads: the text plus project, path, name and section (name and section twice,
    a cheap boost) so that 'Origin IV password' can match by project and file as well as by content."""
    f = lambda key: c.get(key) or ""  # noqa: E731
    return f"{f('project')} {f('path')} {f('name')} {f('name')} {f('section')} {f('section')} {f('text')}"


@dataclass
class Hit:
    index: int
    chunk: dict
    score: float                       # fused score (hybrid) or the raw score (dense / bm25)
    dense_rank: int | None = None
    dense_score: float | None = None
    bm25_rank: int | None = None
    bm25_score: float | None = None


class Retriever:
    def __init__(self, index: Index, embedder: Embedder, pool: int = 30, rrf_k: int = 60):
        self.index, self.embedder, self.pool, self.rrf_k = index, embedder, pool, rrf_k
        doc_tokens = [tokenize(bm25_text(c)) for c in index.chunks]
        self.bm25 = BM25(doc_tokens)
        self._doc_tokens = [set(d) for d in doc_tokens]
        self._types = np.array([c["source_type"] for c in index.chunks])
        self._projects = np.array([c.get("project") or "" for c in index.chunks])
        self._qcache: dict[str, np.ndarray] = {}

    def _query_vector(self, query: str) -> np.ndarray:
        if query not in self._qcache:
            self._qcache[query] = self.embedder.embed_queries([query])[0]
        return self._qcache[query]

    def signals(self, query: str) -> dict:
        """How well does the corpus cover this question? Three numbers, used to decide when to refuse:
        dense_top    cosine similarity of the single best-matching chunk (meaning match)
        kw_top       best keyword (BM25) score
        kw_coverage  share of the question's content words found in the best keyword-matching chunk
                     (the owner's name is ignored: every chunk is about him)"""
        dense_top = float(np.max(self.index.vectors @ self._query_vector(query)))
        words = {w for w in tokenize(query) if w not in _OWNER_WORDS}
        scores = self.bm25.scores(sorted(words))
        best = int(np.argmax(scores)) if len(scores) else 0
        kw_top = float(scores[best]) if len(scores) else 0.0
        coverage = len(words & self._doc_tokens[best]) / len(words) if words and kw_top > 0 else 0.0
        return {"dense_top": dense_top, "kw_top": kw_top, "kw_coverage": coverage}

    def project_words(self) -> set[str]:
        """Words from project names (trace, promptify, origin, aqi, ...): a question containing one is about that project."""
        return {w for p in set(self._projects) if p for w in re.findall(r"[a-z0-9]+", p.lower())
                if len(w) >= 3 and w != "site"}

    def pinned(self, source_type: str, section_prefix: str) -> list[dict]:
        """Chunks that should always accompany certain questions, found by source type and section name."""
        return [c for c in self.index.chunks
                if c["source_type"] == source_type and (c.get("section") or "").lower().startswith(section_prefix.lower())]

    def _mask(self, source_types, projects) -> np.ndarray:
        mask = np.ones(len(self.index.chunks), dtype=bool)
        if source_types:
            mask &= np.isin(self._types, list(source_types))
        if projects:
            mask &= np.isin(self._projects, list(projects))
        return mask

    def _top(self, scores: np.ndarray, mask: np.ndarray, positive_only: bool) -> list[int]:
        ok = mask & (scores > 0) if positive_only else mask
        masked = np.where(ok, scores, -np.inf)
        return [int(i) for i in np.argsort(-masked, kind="stable")[: self.pool] if np.isfinite(masked[i])]

    def search(self, query: str, k: int = 5, mode: str = "hybrid", source_types=None, projects=None) -> list[Hit]:
        """mode: 'hybrid' (default), 'dense' or 'bm25'. Filters narrow the search to some source types
        (e.g. {'code'}) or projects (e.g. {'Trace'}) before ranking."""
        if mode not in ("hybrid", "dense", "bm25"):
            raise ValueError(f"unknown mode {mode!r}")
        mask = self._mask(source_types, projects)
        dense_scores = bm_scores = None
        dense_order: list[int] = []
        bm_order: list[int] = []
        if mode in ("hybrid", "dense"):
            dense_scores = self.index.vectors @ self._query_vector(query)
            dense_order = self._top(dense_scores, mask, positive_only=False)
        if mode in ("hybrid", "bm25"):
            bm_scores = self.bm25.scores(tokenize(query))
            bm_order = self._top(bm_scores, mask, positive_only=True)

        if mode == "hybrid":
            fused = rrf([dense_order, bm_order], self.rrf_k)
            order = sorted(fused, key=lambda i: (-fused[i], i))[:k]
            score_of = fused.__getitem__
        elif mode == "dense":
            order, score_of = dense_order[:k], (lambda i: float(dense_scores[i]))
        else:
            order, score_of = bm_order[:k], (lambda i: float(bm_scores[i]))

        d_rank = {i: r for r, i in enumerate(dense_order, 1)}
        b_rank = {i: r for r, i in enumerate(bm_order, 1)}
        return [
            Hit(i, self.index.chunks[i], float(score_of(i)),
                d_rank.get(i), float(dense_scores[i]) if dense_scores is not None else None,
                b_rank.get(i), float(bm_scores[i]) if bm_scores is not None else None)
            for i in order
        ]
