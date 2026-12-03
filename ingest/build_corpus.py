"""Build data/chunks.jsonl: every retrievable piece of the knowledge pack and the repos.

    python -m ingest.build_corpus

Pipeline for each file:  skip rules -> redact secrets -> cut into pieces -> attach metadata.
Each chunk keeps two texts:
  text        what the visitor sees as a source and what the model reads
  embed_text  the same text plus a short context line ("Project: Trace | File: ...")
              so a piece like `def run():` still tells the embedding model where it lives.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import sys
from collections import Counter
from pathlib import Path

import yaml

from ingest.chunkers import Piece, chunk_file, chunk_stack_yaml
from ingest.rules import find_leftovers, redact, should_index

CODE_EXTS = {".py", ".js", ".jsx", ".mjs", ".ts", ".tsx"}
KNOWLEDGE_TYPES = {"resume.md": "resume", "contact.md": "contact", "roles.md": "roles", "about.md": "about"}


def _chunk_id(*parts) -> str:
    return hashlib.sha1(":".join(str(p) for p in parts).encode()).hexdigest()[:12]


def _project_from_title(text: str, fallback: str) -> str:
    first = next((l for l in text.splitlines() if l.startswith("# ")), "")
    title = first[2:].strip()
    return title.split(" — ")[0].strip() if title else fallback


def _embed_text(c: dict) -> str:
    t, sec = c["text"], c.get("section")
    st = c["source_type"]
    if st == "writeup":
        return f"Project: {c['project']}\nSection: {sec}\n\n{t}"
    if st in ("resume", "contact", "roles", "about"):
        return f"{st.capitalize()}\nSection: {sec}\n\n{t}" if sec else f"{st.capitalize()}\n\n{t}"
    if st == "stack":
        return t
    head = f"Project: {c['project']} | File: {c['path']}"
    if st == "code":
        return f"{head} | {c['kind']}: {c['name']}\n\n{t}"
    return f"{head}\nSection: {sec}\n\n{t}" if sec else f"{head}\n\n{t}"


def _make(piece: Piece, **meta) -> dict:
    c = {"text": piece.text, "kind": piece.kind, "name": piece.name, "section": piece.section,
         "start_line": piece.start, "end_line": piece.end, **meta}
    c["id"] = _chunk_id(meta.get("repo") or meta["source_type"], meta["path"], piece.start, piece.end, piece.name)
    c["embed_text"] = _embed_text(c)
    return c


def build(repos_dir: str, knowledge_dir: str, sources_path: str, out_path: str) -> int:
    cfg = yaml.safe_load(Path(sources_path).read_text(encoding="utf-8"))
    user = cfg["github_user"]
    chunks: list[dict] = []
    skipped: Counter = Counter()
    skipped_examples: dict[str, list[str]] = {}
    redactions: Counter = Counter()
    leftovers: list[str] = []

    writeup_project = {r["writeup"]: r["project"] for r in cfg["repos"] if r.get("writeup")}

    # ---- 1. the knowledge pack (written by the owner) -----------------------
    for f in sorted(Path(knowledge_dir).iterdir()):
        if not f.is_file():
            continue
        raw = f.read_text(encoding="utf-8")
        text, hits = redact(raw, is_markdown=f.suffix == ".md")
        redactions.update(hits)
        if f.suffix in (".yaml", ".yml"):
            pieces, st, project = chunk_stack_yaml(text), "stack", None
        else:
            pieces = chunk_file(f.name, text)
            st = KNOWLEDGE_TYPES.get(f.name, "writeup")
            project = writeup_project.get(f.name) or _project_from_title(text, f.stem) if st == "writeup" else None
        for p in pieces:
            chunks.append(_make(p, source_type=st, project=project, repo=None, path=f"knowledge/{f.name}",
                                url=None, language=None))

    # ---- 2. the repos --------------------------------------------------------
    for r in cfg["repos"]:
        root = Path(repos_dir) / r["repo"]
        if not root.is_dir():
            print(f"warning: {root} not found (run: python -m ingest.fetch_repos)", file=sys.stderr)
            continue
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = sorted(d for d in dirnames if d not in (".git", "node_modules"))
            for fn in sorted(filenames):
                full = Path(dirpath) / fn
                rel = full.relative_to(root).as_posix()
                ok, why = should_index(rel, full.stat().st_size)
                if not ok:
                    skipped[why] += 1
                    skipped_examples.setdefault(why, [])
                    if len(skipped_examples[why]) < 3:
                        skipped_examples[why].append(f"{r['repo']}/{rel}")
                    continue
                try:
                    raw = full.read_text(encoding="utf-8")
                except UnicodeDecodeError:
                    skipped["not utf-8 text"] += 1
                    continue
                text, hits = redact(raw, is_markdown=full.suffix == ".md")
                redactions.update({f"{r['repo']}: {k}": v for k, v in hits.items()})
                ext = full.suffix.lower()
                st = ("readme" if fn.lower().startswith("readme") else "doc") if ext == ".md" \
                    else ("code" if ext in CODE_EXTS else "config")
                for p in chunk_file(rel, text):
                    url = None
                    if p.start:
                        url = f"https://github.com/{user}/{r['repo']}/blob/{r['branch']}/{rel}#L{p.start}-L{p.end}"
                    chunks.append(_make(p, source_type=st, project=r["project"], repo=r["repo"], path=rel,
                                        url=url, language=ext.lstrip(".")))

    # ---- 3. safety check: no secret shapes may remain ------------------------
    for c in chunks:
        left = find_leftovers(c["text"])
        if left:
            leftovers.append(f"{c['path']}: {left}")

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        for c in chunks:
            fh.write(json.dumps(c, ensure_ascii=False) + "\n")

    # ---- 4. report -----------------------------------------------------------
    sizes = [len(c["text"]) for c in chunks]
    total_chars = sum(len(c["embed_text"]) for c in chunks)
    print(f"\nWrote {len(chunks)} chunks to {out_path}")
    print("\nBy source type:", dict(Counter(c["source_type"] for c in chunks)))
    print("By project:    ", dict(Counter(c["project"] or "(profile)" for c in chunks)))
    if sizes:
        print(f"\nChunk size (chars): min {min(sizes)}, median {int(statistics.median(sizes))}, max {max(sizes)}")
    print(f"Estimated embedding input: ~{total_chars // 4:,} tokens")
    print(f"Estimated vector file at 768 dims (float32): ~{len(chunks) * 768 * 4 / 1e6:.1f} MB")
    print("\nSkipped files:")
    for why, n in skipped.most_common():
        print(f"  {n:4d}  {why}   e.g. {', '.join(skipped_examples.get(why, []))}")
    print("\nRedactions applied:", dict(redactions) or "none")
    if leftovers:
        print("\nERROR: secret-shaped text survived redaction:", *leftovers, sep="\n  ")
        return 1
    print("\nSafety check passed: no secret-shaped text in any chunk.")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--repos", default="repos")
    ap.add_argument("--knowledge", default="knowledge")
    ap.add_argument("--sources", default="config/sources.yaml")
    ap.add_argument("--out", default="data/chunks.jsonl")
    a = ap.parse_args()
    return build(a.repos, a.knowledge, a.sources, a.out)


if __name__ == "__main__":
    sys.exit(main())
