"""Measure how the retrieval signals differ for questions the corpus CAN answer and ones it cannot.

    python -m eval.run_calibration

The refusal gate (step 1.6) needs a threshold: below it, the assistant says "I don't have that" instead of
guessing. We pick it from data. Answerable questions = the 15 probe questions + 6 extra; unanswerable = 13
off-topic, missing-fact and adversarial questions. Needs GEMINI_API_KEY (about 20 new embedding requests;
the probe questions are already cached).
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

from app.config import load_settings
from app.embeddings import CachedEmbedder, GeminiEmbedder, is_quota_exhausted, quota_help
from app.index import load_index
from app.retrieval import Retriever

SIGNALS = ("dense_top", "kw_coverage", "kw_top")


def best_threshold(answerable: list[float], unanswerable: list[float]) -> dict:
    """The cut-off that best separates the two groups: answer when value >= threshold.
    Scored by balanced accuracy = average of (answerable kept) and (unanswerable refused)."""
    values = sorted(set(answerable) | set(unanswerable))
    candidates = [values[0] - 1e-6] + [(a + b) / 2 for a, b in zip(values, values[1:])] + [values[-1] + 1e-6]
    best = None
    for t in candidates:
        kept = sum(v >= t for v in answerable) / len(answerable)
        refused = sum(v < t for v in unanswerable) / len(unanswerable)
        score = (kept + refused) / 2
        if best is None or score > best["balanced"] + 1e-12:
            best = {"threshold": t, "kept": kept, "refused": refused, "balanced": score}
    return best


def spread(values: list[float]) -> str:
    return f"{min(values):.2f} / {statistics.median(values):.2f} / {max(values):.2f}"


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--index", default="index")
    ap.add_argument("--probe", default="eval/retrieval_probe.json")
    ap.add_argument("--extra", default="eval/calibration_questions.json")
    ap.add_argument("--cache", default="data/query_cache.json")
    ap.add_argument("--out", default="eval/results/calibration_signals.json")
    a = ap.parse_args()
    try:
        settings = load_settings()
        index = load_index(a.index, settings.embed_model, settings.embed_dim)
    except Exception as exc:  # noqa: BLE001
        print(exc)
        return 1
    extra = json.loads(Path(a.extra).read_text(encoding="utf-8"))
    answerable = [q["q"] for q in json.loads(Path(a.probe).read_text(encoding="utf-8"))] + extra["answerable_extra"]
    unanswerable = extra["unanswerable"]
    embedder = CachedEmbedder(GeminiEmbedder(settings.gemini_api_key, settings.embed_model, settings.embed_dim), a.cache)
    retriever = Retriever(index, embedder)

    rows = []
    try:
        for label, qs in (("answerable", answerable), ("unanswerable", unanswerable)):
            for q in qs:
                rows.append({"group": label, "q": q, **retriever.signals(q)})
    except Exception as exc:  # noqa: BLE001
        if is_quota_exhausted(exc):
            print(quota_help(exc))
            return 2
        raise

    print(f"\n{'group':<13}{'dense_top':>10}{'kw_cover':>10}{'kw_top':>8}   question")
    for r in rows:
        print(f"{r['group']:<13}{r['dense_top']:>10.3f}{r['kw_coverage']:>10.2f}{r['kw_top']:>8.1f}   {r['q']}")

    print("\nSpread as min / median / max")
    for s in SIGNALS:
        pos = [r[s] for r in rows if r["group"] == "answerable"]
        neg = [r[s] for r in rows if r["group"] == "unanswerable"]
        b = best_threshold(pos, neg)
        print(f"  {s:<12} answerable {spread(pos):<22} unanswerable {spread(neg):<22} "
              f"best cut-off {b['threshold']:.3f}: keeps {b['kept']:.0%} of answerable, refuses {b['refused']:.0%} of unanswerable")

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"\nSaved to {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
