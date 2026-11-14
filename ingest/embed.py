"""Step 1.4: embed every chunk and write the index the live API will load.

    python -m ingest.embed --dry-run    # plan only: counts, tokens, time. No API calls.
    python -m ingest.embed              # real run (needs GEMINI_API_KEY in .env)
    python -m ingest.embed --fake       # offline stand-in embedder, to test the plumbing

Safe to stop and re-run: every finished batch is saved to a local cache, so a re-run only
embeds what is missing or changed. The index is written only when every chunk has a vector.
Request pacing, retries and the circuit breaker follow the same ideas as Trace's Gemini worker.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from app.config import load_settings
from app.embeddings import (DOC_TASK, Embedder, GeminiEmbedder, HashEmbedder, is_quota_exhausted, is_retryable,
                            quota_help)
from app.index import save_index

KEEP_FIELDS = ("id", "text", "source_type", "project", "path", "start_line", "end_line",
               "section", "name", "kind", "url", "language")


# --------------------------------------------------------------------------
# cache: one vector per (model, dimensions, task, text) so unchanged chunks are never re-embedded
# --------------------------------------------------------------------------
def cache_key(model: str, dim: int, text: str) -> str:
    return hashlib.sha1(f"{model}|{dim}|{DOC_TASK}|{text}".encode()).hexdigest()


def load_cache(path: str, dim: int) -> dict[str, np.ndarray]:
    p = Path(path)
    if not p.exists():
        return {}
    with np.load(p, allow_pickle=False) as z:
        keys, vecs = z["keys"], z["vecs"]
    if vecs.ndim != 2 or vecs.shape[1] != dim:
        return {}
    return {str(k): v for k, v in zip(keys, vecs)}


def save_cache(path: str, cache: dict[str, np.ndarray]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    keys = np.array(list(cache.keys()), dtype="U40")
    vecs = np.stack(list(cache.values())).astype(np.float32) if cache else np.zeros((0, 0), np.float32)
    tmp = str(path) + ".tmp.npz"
    np.savez_compressed(tmp, keys=keys, vecs=vecs)
    os.replace(tmp, path)


# --------------------------------------------------------------------------
# pacing and retries
# --------------------------------------------------------------------------
class Pacer:
    """Spaces requests so we stay under a tokens-per-minute budget."""

    def __init__(self, tpm: int, min_interval: float, clock=time.monotonic, sleep=time.sleep):
        self.tpm, self.min_interval, self.clock, self.sleep = tpm, min_interval, clock, sleep
        self._last: float | None = None

    def wait(self, est_tokens: int) -> None:
        if self._last is not None:
            due = self._last + max(self.min_interval, est_tokens / self.tpm * 60)
            now = self.clock()
            if now < due:
                self.sleep(due - now)
        self._last = self.clock()


def embed_with_retry(embedder: Embedder, texts: list[str], max_retries: int, sleep, log) -> np.ndarray:
    delay = 2.0
    for attempt in range(max_retries + 1):
        try:
            return embedder.embed_documents(texts)
        except Exception as exc:  # noqa: BLE001 - the SDK raises its own error types
            if is_quota_exhausted(exc) or not is_retryable(exc) or attempt == max_retries:
                raise
            log(f"  temporary error ({type(exc).__name__}); waiting {delay:.0f}s, retry {attempt + 1}/{max_retries}")
            sleep(delay)
            delay = min(delay * 2, 60)
    raise AssertionError("unreachable")


# --------------------------------------------------------------------------
# the build
# --------------------------------------------------------------------------
def run(chunks_path: str, index_dir: str, cache_path: str, embedder: Embedder, *, batch_size: int = 40,
        tpm: int = 25_000, min_interval: float = 1.0, max_retries: int = 5, breaker_threshold: int = 3,
        limit: int | None = None, dry_run: bool = False, sleep=time.sleep, clock=time.monotonic,
        log=print) -> int:
    with open(chunks_path, encoding="utf-8") as fh:
        chunks = [json.loads(line) for line in fh if line.strip()]
    if not chunks:
        log("No chunks found. Run: python -m ingest.build_corpus")
        return 1
    long_ones = [c["path"] for c in chunks if len(c["embed_text"]) > 6000]
    if long_ones:
        log(f"warning: {len(long_ones)} chunk(s) may exceed the model's input limit and be truncated: {long_ones[:3]}")

    keys = [cache_key(embedder.model, embedder.dim, c["embed_text"]) for c in chunks]
    cache = load_cache(cache_path, embedder.dim)
    seen: set[str] = set()
    todo: list[tuple[str, str]] = []                 # (key, text), unique, in corpus order
    for k, c in zip(keys, chunks):
        if k not in cache and k not in seen:
            seen.add(k)
            todo.append((k, c["embed_text"]))
    if limit is not None:
        todo = todo[:limit]

    est_tokens = sum(len(t) // 4 for _, t in todo)
    batches = -(-len(todo) // batch_size) if todo else 0
    minutes = max(est_tokens / tpm, batches * min_interval / 60) if todo else 0
    log(f"Chunks: {len(chunks)} | already embedded: {len(chunks) - len(set(keys) - set(cache))} | "
        f"to embed now: {len(todo)}")
    log(f"Model: {embedder.model} @ {embedder.dim} dims | ~{est_tokens:,} tokens | {batches} request(s) of "
        f"up to {batch_size} | about {minutes:.1f} min at {tpm:,} tokens/min")
    if dry_run:
        return 0

    pacer = Pacer(tpm, min_interval, clock, sleep)
    queue = deque(todo)
    consecutive_failures, probed, done = 0, False, 0
    while queue:
        batch = [queue.popleft() for _ in range(min(batch_size, len(queue)))]
        texts = [t for _, t in batch]
        pacer.wait(sum(len(t) // 4 for t in texts))
        try:
            vecs = embed_with_retry(embedder, texts, max_retries, sleep, log)
        except Exception as exc:  # noqa: BLE001
            if is_quota_exhausted(exc):
                log("Stopping: " + quota_help(exc) + "\nProgress is saved; re-run to resume.")
                queue.extendleft(reversed(batch))
                save_cache(cache_path, cache)
                return 2
            if not is_retryable(exc):
                if len(batch) > 1 and not probed:
                    probed = True                       # was it the batch size, or something else?
                    try:
                        embedder.embed_documents(texts[:1])
                    except Exception as probe_exc:  # noqa: BLE001
                        log(f"Stopping: request rejected and not retryable: {probe_exc}")
                        save_cache(cache_path, cache)
                        return 2
                    log("Batches were rejected but a single text works: switching to 1 text per request.")
                    batch_size = 1
                    queue.extendleft(reversed(batch))
                    continue
                log(f"Stopping: request rejected and not retryable: {exc}")
                save_cache(cache_path, cache)
                return 2
            consecutive_failures += 1
            log(f"Batch failed after {max_retries} retries ({consecutive_failures}/{breaker_threshold}): {exc}")
            if consecutive_failures >= breaker_threshold:
                log("Circuit breaker: stopping to protect your quota. Progress is saved; re-run to resume.")
                save_cache(cache_path, cache)
                return 2
            queue.extend(batch)                          # try again after the others
            continue
        consecutive_failures = 0
        for (k, _), v in zip(batch, vecs):
            cache[k] = v
        save_cache(cache_path, cache)                    # checkpoint after every batch
        done += len(batch)
        log(f"  embedded {done}/{len(todo)}")

    missing = [i for i, k in enumerate(keys) if k not in cache]
    if missing:
        log(f"{len(missing)} chunk(s) still have no vector. Re-run to continue; the index was not written.")
        return 3

    vectors = np.stack([cache[k] for k in keys]).astype(np.float32)
    if not np.isfinite(vectors).all() or not np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-3):
        log("Validation failed: vectors contain NaN/inf or are not unit length. Index not written.")
        return 1
    manifest = {
        "schema": 1, "model": embedder.model, "dim": embedder.dim, "normalized": True,
        "document_task_type": DOC_TASK, "n_chunks": len(chunks),
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "corpus_sha": hashlib.sha1("".join(keys).encode()).hexdigest()[:12],
    }
    save_index(index_dir, vectors, [{f: c.get(f) for f in KEEP_FIELDS} for c in chunks], manifest)
    log(f"Index written to {index_dir}/ ({len(chunks)} chunks, {vectors.nbytes / 1e6:.1f} MB of vectors).")
    return 0


class _PlanOnly(Embedder):
    def __init__(self, model: str, dim: int):
        self.model, self.dim = model, dim


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--chunks", default="data/chunks.jsonl")
    ap.add_argument("--index", default="index")
    ap.add_argument("--cache", default="data/embed_cache.npz")
    ap.add_argument("--batch-size", type=int, default=40)
    ap.add_argument("--tpm", type=int, default=None, help="tokens per minute budget (env EMBED_TPM, default 25000)")
    ap.add_argument("--min-interval", type=float, default=1.0)
    ap.add_argument("--max-retries", type=int, default=5)
    ap.add_argument("--limit", type=int, default=None, help="embed at most N chunks (test the key cheaply)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--fake", action="store_true", help="offline stand-in embedder (plumbing test only)")
    a = ap.parse_args()

    try:
        settings = load_settings(require_key=not (a.fake or a.dry_run))
    except RuntimeError as exc:
        print(exc)
        return 1
    tpm = a.tpm or int(os.environ.get("EMBED_TPM", "25000"))
    if a.fake:
        embedder, tpm, a.min_interval = HashEmbedder(settings.embed_dim), 10**9, 0.0
    elif a.dry_run:
        embedder = _PlanOnly(settings.embed_model, settings.embed_dim)
    else:
        embedder = GeminiEmbedder(settings.gemini_api_key, settings.embed_model, settings.embed_dim)
    return run(a.chunks, a.index, a.cache, embedder, batch_size=a.batch_size, tpm=tpm,
               min_interval=a.min_interval, max_retries=a.max_retries, limit=a.limit, dry_run=a.dry_run)


if __name__ == "__main__":
    sys.exit(main())
