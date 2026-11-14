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
import json
import os
import re
from pathlib import Path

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


_RETRY_DELAY = re.compile(r"retryDelay['\"]?\s*:\s*['\"]?(\d+(?:\.\d+)?)s", re.IGNORECASE)


def _retry_delay_seconds(exc: Exception) -> float | None:
    m = _RETRY_DELAY.search(str(exc))
    return float(m.group(1)) if m else None


def is_quota_exhausted(exc: Exception) -> bool:
    """A 429 that will not clear in seconds: the daily allowance is used up. Retrying is pointless."""
    text = str(exc)
    up = text.upper()
    if "429" not in text and "RESOURCE_EXHAUSTED" not in up and getattr(exc, "code", None) != 429:
        return False
    if "PER DAY" in up or "PERDAY" in up:
        return True
    delay = _retry_delay_seconds(exc)
    return delay is not None and delay >= 600


def quota_help(exc: Exception) -> str:
    delay = _retry_delay_seconds(exc)
    wait = f" Google reports about {delay / 3600:.0f} hours until it resets." if delay else ""
    return (
        "The Gemini API daily allowance for embeddings is used up." + wait + " Nothing is wrong with the code.\n"
        "Options: wait for the reset, or enable billing on the Google AI Studio project (embeddings cost about "
        "$0.15 per million tokens, so a whole day of testing is a fraction of a cent).\n"
        "Questions that were already embedded are cached in data/query_cache.json, so re-running them is free."
    )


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


class CachedEmbedder(Embedder):
    """Wraps another embedder and remembers query embeddings on disk, so re-running a search or a probe
    never spends API quota twice on the same question. Document embeddings pass straight through."""

    def __init__(self, inner: Embedder, path: str = "data/query_cache.json"):
        self.inner, self.path = inner, Path(path)
        self.model, self.dim = inner.model, inner.dim
        self._cache: dict[str, list[float]] = {}
        if self.path.exists():
            try:
                self._cache = json.loads(self.path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                self._cache = {}

    def _key(self, text: str) -> str:
        return hashlib.sha1(f"{self.model}|{self.dim}|{QUERY_TASK}|{text}".encode()).hexdigest()

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return self.inner.embed_documents(texts)

    def embed_queries(self, texts: list[str]) -> np.ndarray:
        keys = [self._key(t) for t in texts]
        missing = {k: t for k, t in zip(keys, texts) if k not in self._cache}
        if missing:
            vecs = self.inner.embed_queries(list(missing.values()))
            for k, v in zip(missing, vecs):
                self._cache[k] = [float(x) for x in v]
            self._save()
        return np.array([self._cache[k] for k in keys], dtype=np.float32)

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._cache), encoding="utf-8")
        os.replace(tmp, self.path)
