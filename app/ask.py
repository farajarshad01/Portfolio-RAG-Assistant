"""Ask the assistant a question from the command line (uses your Gemini key: 1 embedding + 1 generation request).

    python -m app.ask "How does Trace avoid Gemini rate limit errors?"
    python -m app.ask "Does Faraj know Rust?" --verbose
"""
from __future__ import annotations

import argparse
import sys

from app.config import load_settings
from app.factory import build_pipeline


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("question")
    ap.add_argument("--index", default="index")
    ap.add_argument("--verbose", action="store_true", help="also show the confidence signal and the model calls used")
    a = ap.parse_args(argv)
    try:
        settings = load_settings()
        pipeline = build_pipeline(settings, a.index, with_guards=False)
    except Exception as exc:  # noqa: BLE001
        print(exc)
        return 1
    ans = pipeline.answer(a.question)
    print("\n" + ans.text)
    for c in ans.citations:
        print(f"  [{c.id}] {c.label}" + (f"\n       {c.url}" if c.url else f"\n       ({c.path})"))
    if a.verbose or ans.refused:
        print(f"\n(refused: {ans.refused} | reason: {ans.reason} | {ans.meta})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
