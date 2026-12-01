"""Promote skills from learning to working once the work behind them is finished, and record the evidence.

    python scripts/promote_skills.py               # the seven skills behind the finished RAG assistant
    python scripts/promote_skills.py --serverless  # run this after the Vercel deployment is live

knowledge/stack.yaml is edited as plain text, so comments and every other entry stay exactly as they are.
Afterwards run  python scripts/export_skills.py  to refresh the website's data.
"""
import re
import sys
from pathlib import Path

PROJECT = "Portfolio RAG Assistant"

# Evidence lines are plain YAML text: no colons followed by a space, no " #".
RAG_SKILLS = {
    "Retrieval-Augmented Generation (RAG)": "Built a RAG assistant over a resume, project write-ups and source code with hybrid retrieval, cited answers, and a refusal when the sources lack the answer.",
    "Embeddings and Semantic Search": "Embedded the portfolio corpus with Gemini embeddings and searched it by cosine similarity over a prebuilt read-only index.",
    "Hybrid Retrieval (BM25 plus dense search)": "Combined BM25 keyword search with vector search using reciprocal rank fusion, and measured each approach against the merged result on a question set.",
    "Code-Aware Chunking and Code Search": "Split Python and JavaScript into function-level chunks with line numbers so answers link to the exact lines on GitHub.",
    "LLM Output Validation": "Validated every model reply in code (JSON shape, citations only from retrieved sources, no invented numbers or links) with one corrected retry before refusing.",
    "Prompt Injection Defense": "Treated sources and questions as data, blocked blatant injection phrases, and tested adversarial questions as part of the evaluation.",
    "RAG Evaluation": "Built a 42-question evaluation (answerable, honest gaps, unanswerable and adversarial) and measured retrieval hit rate, answer facts, citations and refusals.",
}
SERVERLESS = {
    "Serverless Python Functions (Vercel)": "Deployed the FastAPI backend as a Vercel serverless function alongside a React frontend.",
}


def promote(text: str, updates: dict) -> tuple[str, list]:
    changed = []
    for name, evidence in updates.items():
        m = re.search(rf"(^  - skill: {re.escape(name)}\n)(.*?)(?=^  - skill: |^  # |\Z)", text, re.S | re.M)
        if not m:
            raise ValueError(f"skill not found in stack.yaml: {name}")
        block = m.group(2)
        if "    level: learning" not in block:
            continue                                   # already promoted
        block = block.replace("    level: learning", "    level: working", 1)
        block = re.sub(r"^    projects: .*$", f"    projects: [{PROJECT}]", block, count=1, flags=re.M)
        block = re.sub(r"^    evidence: .*$", lambda _: f"    evidence: {evidence}", block, count=1, flags=re.M)
        text = text[:m.start(2)] + block + text[m.end(2):]
        changed.append(name)
    text = text.replace("# Entries marked learning for the Portfolio RAG Assistant are in progress; they move to working once the project is complete.\n", "")
    text = text.replace("# Planned for the Portfolio RAG Assistant (in progress)", "# Portfolio RAG Assistant")
    return text, changed


def main(argv: list) -> int:
    path = Path("knowledge/stack.yaml")
    updates = SERVERLESS if "--serverless" in argv else RAG_SKILLS
    text, changed = promote(path.read_text(encoding="utf-8"), updates)
    path.write_text(text, encoding="utf-8")
    print("promoted to working:", ", ".join(changed) if changed else "nothing (already done)")
    print("next: python scripts/export_skills.py, then rebuild the corpus and the index (see the step notes)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
