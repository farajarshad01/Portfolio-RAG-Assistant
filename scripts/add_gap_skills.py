"""Keep knowledge/stack.yaml honest about stacks Faraj does not use and about what he is still studying.

    python scripts/add_gap_skills.py

Edits the file as plain text (comments and every other entry stay as they are). Safe to run again.
"""
import re
import sys
from pathlib import Path

# Evidence lines are plain YAML text: no colons followed by a space, no " #".
GAPS = {
    "MERN Stack (MongoDB, Express.js, React, Node.js)":
        "No hands-on work in the MERN stack. His main stack is Python based, and React is used on the frontend only.",
    "Django": "No hands-on experience with Django.",
    "Flask": "No hands-on experience with Flask.",
    "Java": "No hands-on experience with Java.",
}
STUDYING = {
    "PyTorch": "Currently studying deep learning with PyTorch. No finished project yet.",
    "TensorFlow": "Currently studying deep learning with TensorFlow. No finished project yet.",
    "Deep Learning": "Currently studying deep learning. No finished project yet.",
}


def _block(name: str, level: str, evidence: str) -> str:
    return f"\n  - skill: {name}\n    level: {level}\n    projects: []\n    evidence: {evidence}\n"


def add_gaps(text: str, gaps: dict = GAPS) -> tuple[str, list]:
    added = []
    for name, evidence in gaps.items():
        if f"- skill: {name}\n" in text:
            continue
        text = text.rstrip("\n") + "\n" + _block(name, "none", evidence)
        added.append(name)
    return text, added


def set_studying(text: str, items: dict = STUDYING) -> tuple[str, list]:
    """Mark skills as learning: update an existing entry that says none, or add the entry if it is missing."""
    changed = []
    for name, evidence in items.items():
        m = re.search(rf"(^  - skill: {re.escape(name)}\n)(.*?)(?=^  - skill: |^  # |\Z)", text, re.S | re.M)
        if not m:
            text = text.rstrip("\n") + "\n" + _block(name, "learning", evidence)
            changed.append(name)
            continue
        block = m.group(2)
        if "    level: none" not in block:
            continue                                   # already learning or working
        block = block.replace("    level: none", "    level: learning", 1)
        block = re.sub(r"^    evidence: .*$", lambda _: f"    evidence: {evidence}", block, count=1, flags=re.M)
        text = text[:m.start(2)] + block + text[m.end(2):]
        changed.append(name)
    return text, changed


def main() -> int:
    path = Path("knowledge/stack.yaml")
    text, added = add_gaps(path.read_text(encoding="utf-8"))
    text, studying = set_studying(text)
    path.write_text(text, encoding="utf-8")
    print("added as not used:", ", ".join(added) if added else "nothing (already there)")
    print("marked as studying:", ", ".join(studying) if studying else "nothing (already done)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
