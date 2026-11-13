"""Turning text into vectors.

Two implementations share one small interface:
  GeminiEmbedder  the real thing (hosted API, no heavy libraries, fits serverless hosting)
  HashEmbedder    a deterministic offline stand-in used by tests and dry runs.
                  Its vectors only capture shared words, so it proves the plumbing works,
                  not retrieval quality.
Documents and queries use different task types: the model is trained to place a
question close to the passages that answer it.
"""
from __future__ import annotations

import hashlib
import re

import numpy as np

DOC_TASK = "RETRIEVAL_DOCUMENT"
QUERY_TASK = "RETRIEVAL_QUERY"
RETRYABLE_CODES = {429, 500, 502, 503, 504}
_RETRYABLE_WORDS = ("RESOURCE_EXHAUSTED", "UNAVAILABLE", "OVERLOADED", "DEADLINE_EXCEEDED", "429", "503")


def normalize(vectors: np.ndarray) -> np.ndarray:
    """Scale every vector to length 1, so cosine similarity equals a plain dot product.
    Reduced-size embeddings are not guaranteed to be unit length, so we always do this."""
    v = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(v, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return v / norms


def is_retryable(exc: Exception) -> bool:
    """Rate limits and temporary server trouble are worth retrying; bad keys and bad requests are not."""
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    if isinstance(code, int):
        return code in RETRYABLE_CODES
    text = str(exc).upper()
    return any(w in text for w in _RETRYABLE_WORDS)


class Embedder:
    model: str
    dim: int

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        raise NotImplementedError

    def embed_queries(self, texts: list[str]) -> np.ndarray:
        raise NotImplementedError


class GeminiEmbedder(Embedder):
    def __init__(self, api_key: str, model: str, dim: int):
        from google import genai            # imported here so tests need no SDK installed
        from google.genai import types

        self.model, self.dim = model, dim
        self._client = genai.Client(api_key=api_key)
        self._types = types

    def _embed(self, texts: list[str], task_type: str) -> np.ndarray:
        resp = self._client.models.embed_content(
            model=self.model,
            contents=texts,
            config=self._types.EmbedContentConfig(task_type=task_type, output_dimensionality=self.dim),
        )
        vecs = np.array([e.values for e in resp.embeddings], dtype=np.float32)
        if vecs.shape != (len(texts), self.dim):
            raise ValueError(f"expected {(len(texts), self.dim)} embeddings, got {vecs.shape}")
        return normalize(vecs)

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return self._embed(texts, DOC_TASK)

    def embed_queries(self, texts: list[str]) -> np.ndarray:
        return self._embed(texts, QUERY_TASK)


class HashEmbedder(Embedder):
    """Offline stand-in: hash each word into one of `dim` buckets."""

    def __init__(self, dim: int = 768):
        self.model, self.dim = "fake-hash", dim

    def _one(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        for tok in re.findall(r"[a-z0-9_]+", text.lower()):
            h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
            v[h % self.dim] += 1.0 if (h >> 64) & 1 else -1.0
        return v

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return normalize(np.stack([self._one(t) for t in texts]))

    embed_queries = embed_documents
