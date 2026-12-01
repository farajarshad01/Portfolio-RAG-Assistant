"""Export the skills shown on the website from knowledge/stack.yaml, the same file the assistant reads,
so the site and the assistant can never disagree about a skill level.

    python scripts/export_skills.py          # rewrites web/src/skills.json

Only skills named in GROUPS are shown, and only those at level working, strong or learning. Skills marked
"none" (honest gaps) are never listed on the site; the assistant still answers questions about them.
"""
import json
import sys
from pathlib import Path

import yaml

GROUPS = {
    "AI and machine learning": [
        "Machine Learning", "CatBoost", "XGBoost", "Scikit-learn", "SHAP", "Time-Series Forecasting",
        "Feature Engineering", "Hyperparameter Tuning", "Generative AI Integration", "Google Gemini API",
        "Retrieval-Augmented Generation (RAG)", "Embeddings and Semantic Search",
        "Hybrid Retrieval (BM25 plus dense search)", "LLM Output Validation", "Prompt Injection Defense", "RAG Evaluation",
    ],
    "Backend and data": [
        "Python", "FastAPI", "REST API Development", "SQL", "PostgreSQL", "Supabase", "SQLAlchemy", "Pandas", "NumPy",
        "Hopsworks", "Web Scraping", "API Rate Limiting and Quota Management",
    ],
    "Frontend": ["JavaScript", "React", "Next.js", "HTML and CSS", "Tailwind CSS", "Framer Motion", "Streamlit"],
    "Automation and deployment": [
        "Git and GitHub", "GitHub Actions", "CI/CD Automation", "Pytest", "Vercel", "Streamlit Community Cloud",
        "Serverless Python Functions (Vercel)",
    ],
}
SHOWN = ("strong", "working", "learning")


def build_groups(stack: dict, groups: dict = GROUPS) -> list[dict]:
    levels = {s["skill"]: s["level"] for s in stack["skills"]}
    missing = [n for names in groups.values() for n in names if n not in levels]
    if missing:
        raise ValueError(f"named in GROUPS but missing from stack.yaml: {missing}")
    out = []
    for group, names in groups.items():
        picked = [{"name": n, "level": levels[n]} for n in names if levels[n] in SHOWN]
        picked.sort(key=lambda s: SHOWN.index(s["level"]))      # strong, then working, then learning (stable)
        if picked:
            out.append({"group": group, "skills": picked})
    return out


def main(stack_path: str = "knowledge/stack.yaml", out_path: str = "web/src/skills.json") -> int:
    stack = yaml.safe_load(Path(stack_path).read_text(encoding="utf-8"))
    groups = build_groups(stack)
    Path(out_path).write_text(json.dumps(groups, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    shown = {s["name"] for g in groups for s in g["skills"]}
    unlisted = sorted(s["skill"] for s in stack["skills"] if s["level"] in SHOWN and s["skill"] not in shown)
    print(f"wrote {out_path}: {sum(len(g['skills']) for g in groups)} skills in {len(groups)} groups")
    if unlisted:
        print("working/learning skills not shown on the site (add them to GROUPS if you want them):", ", ".join(unlisted))
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
