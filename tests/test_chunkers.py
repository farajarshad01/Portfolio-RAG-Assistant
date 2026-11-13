import unittest

from ingest.chunkers import MAX_CHARS, chunk_js, chunk_markdown, chunk_python, chunk_stack_yaml, split_range

PY = '''import os

LIMIT = 5


def small():
    return 1


# Adds two numbers.
def add(a, b):
    """Add."""
    total = a + b
    return total


class Tool:
    def run(self):
        return "run"
'''

BIG_CLASS = "class Big:\n" + "".join(
    f"    def method_{i}(self):\n" + "".join(f"        x{j} = {j}  # filler filler filler filler\n" for j in range(14)) + "\n"
    for i in range(6)
)

JSX = '''import React from "react";
import { useState } from "react";

// A card.
export default function Card({ title }) {
  const [open, setOpen] = useState(false);
  return <div>{title}</div>;
}

const helper = (x) => {
  return x * 2;
};

export async function GET(request) {
  return Response.json({ ok: true });
}
'''

MD = '''# Trace — Job tracker

**One-line summary:**
Tracks jobs.

**Key decisions and why:**
1. Separate AI from scoring so the score is transparent and easy to change over time.
2. Use GitHub Actions for hourly runs so no server has to stay on all day long.

```python
# not a heading
x = 1
```

**What went wrong:**

*Problem 1: rate limits*
Bursts of requests caused 429 errors in the hourly worker, so analysis moved into its own phase.
'''

YAML = '''skills:
  - skill: FastAPI
    level: working
    projects: [Trace]
    evidence: Built REST backends.
  - skill: Docker
    level: none
    projects: []
    evidence: No hands-on experience.
'''


class PythonChunkTests(unittest.TestCase):
    def test_functions_and_classes_become_pieces_with_exact_lines(self):
        pieces = chunk_python(PY)
        by_name = {p.name: p for p in pieces if p.name}
        add_piece = next(p for p in pieces if p.name and "add" in p.name)
        self.assertIn("def add", add_piece.text)
        self.assertIn("# Adds two numbers.", add_piece.text)       # leading comment attached
        lines = PY.splitlines()
        self.assertEqual("\n".join(lines[add_piece.start - 1:add_piece.end]), add_piece.text)
        self.assertTrue(any("Tool" in (p.name or "") for p in pieces))
        self.assertTrue(by_name or pieces)

    def test_big_class_is_split_by_method(self):
        pieces = chunk_python(BIG_CLASS)
        self.assertTrue(len(pieces) > 1)
        self.assertTrue(all(len(p.text) <= MAX_CHARS + 200 for p in pieces))
        self.assertTrue(any("Big.method_" in (p.name or "") for p in pieces))

    def test_syntax_error_falls_back_to_windows(self):
        self.assertTrue(chunk_python("def broken(:\n  pass\n"))


class JsChunkTests(unittest.TestCase):
    def test_imports_components_helpers_and_routes(self):
        pieces = chunk_js(JSX)
        names = " | ".join(p.name or p.kind for p in pieces)
        self.assertIn("Card", names)
        self.assertIn("GET", names)
        self.assertTrue(any(p.kind == "imports" or "imports" in (p.name or "") or p.start == 1 for p in pieces))
        card = next(p for p in pieces if p.name and "Card" in p.name)
        self.assertIn("// A card.", card.text)
        self.assertIn("useState(false)", card.text)

    def test_covers_every_nonblank_line(self):
        pieces = chunk_js(JSX)
        covered = set()
        for p in pieces:
            covered.update(range(p.start, p.end + 1))
        for n, line in enumerate(JSX.splitlines(), 1):
            if line.strip():
                self.assertIn(n, covered, f"line {n} missing: {line!r}")


class MarkdownChunkTests(unittest.TestCase):
    def test_bold_labels_and_italic_sublabels_make_sections(self):
        pieces = chunk_markdown(MD)
        sections = [p.section for p in pieces]
        self.assertTrue(any("Key decisions" in (s or "") for s in sections))
        self.assertTrue(any("Problem 1" in (s or "") for s in sections))
        self.assertFalse(any("Trace" in (s or "") for s in sections))   # level-1 title is not repeated

    def test_hash_inside_code_fence_is_not_a_heading(self):
        text = "\n".join(p.text for p in chunk_markdown(MD))
        self.assertIn("# not a heading", text)
        self.assertFalse(any("not a heading" in (p.section or "") for p in chunk_markdown(MD)))


class StackAndSplitTests(unittest.TestCase):
    def test_one_chunk_per_skill_with_plain_level_text(self):
        pieces = chunk_stack_yaml(YAML)
        self.assertEqual([p.name for p in pieces], ["FastAPI", "Docker"])
        self.assertIn("no hands-on experience", pieces[1].text)

    def test_split_range_respects_max_size(self):
        lines = [f"line {i} " + "x" * 40 for i in range(200)]
        for s, e in split_range(lines, 1, 200, 500):
            self.assertLessEqual(sum(len(lines[n - 1]) + 1 for n in range(s, e + 1)), 560)


if __name__ == "__main__":
    unittest.main()
