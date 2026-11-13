"""The index: vectors + chunk records + a manifest saying how they were made.

The manifest is the safety rail. Vectors made with one model cannot be compared with
a query embedded by another, so the live API refuses to start if they disagree.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


class IndexMismatch(RuntimeError):
    pass


@dataclass
class Index:
    vectors: np.ndarray        # (n_chunks, dim), unit length
    chunks: list[dict]
    manifest: dict


def save_index(index_dir: str, vectors: np.ndarray, chunks: list[dict], manifest: dict) -> None:
    d = Path(index_dir)
    d.mkdir(parents=True, exist_ok=True)
    np.save(d / "vectors.npy", vectors.astype(np.float32))
    (d / "chunks.json").write_text(json.dumps(chunks, ensure_ascii=False), encoding="utf-8")
    (d / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def load_index(index_dir: str, expect_model: str | None = None, expect_dim: int | None = None) -> Index:
    d = Path(index_dir)
    for name in ("vectors.npy", "chunks.json", "manifest.json"):
        if not (d / name).exists():
            raise IndexMismatch(f"{d / name} is missing. Build it with: python -m ingest.embed")
    manifest = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    if expect_model and manifest["model"] != expect_model:
        raise IndexMismatch(f"index was built with {manifest['model']!r} but EMBED_MODEL is {expect_model!r}. "
                            "Rebuild the index (python -m ingest.embed) or fix the setting.")
    if expect_dim and manifest["dim"] != expect_dim:
        raise IndexMismatch(f"index has {manifest['dim']} dimensions but EMBED_DIM is {expect_dim}.")
    vectors = np.load(d / "vectors.npy")
    chunks = json.loads((d / "chunks.json").read_text(encoding="utf-8"))
    if vectors.shape != (len(chunks), manifest["dim"]):
        raise IndexMismatch(f"vectors {vectors.shape} do not match {len(chunks)} chunks x {manifest['dim']} dims.")
    return Index(vectors, chunks, manifest)


def dense_search(index: Index, query_vec: np.ndarray, k: int = 5,
                 source_types: set[str] | None = None) -> list[tuple[float, dict]]:
    """Baseline retrieval: cosine similarity (a dot product, since vectors are unit length)."""
    scores = index.vectors @ query_vec.reshape(-1)
    if source_types:
        mask = np.array([c["source_type"] in source_types for c in index.chunks])
        scores = np.where(mask, scores, -np.inf)
    top = np.argsort(-scores)[:k]
    return [(float(scores[i]), index.chunks[i]) for i in top if np.isfinite(scores[i])]
