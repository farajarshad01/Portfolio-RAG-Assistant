import unittest
from pathlib import Path

import yaml

from scripts.promote_skills import PROJECT, RAG_SKILLS, SERVERLESS, promote

SAMPLE = """# header
# Entries marked learning for the Portfolio RAG Assistant are in progress; they move to working once the project is complete.
skills:
  - skill: Python
    level: working
    projects: [Trace]
    evidence: Built backends.

  # Planned for the Portfolio RAG Assistant (in progress)
  - skill: RAG Evaluation
    level: learning
    projects: [Portfolio RAG Assistant (in progress)]
    evidence: Building a test set.

  - skill: Docker
    level: none
    projects: []
    evidence: None.
"""


class PromoteTests(unittest.TestCase):
    def test_promotes_only_the_named_skill_and_keeps_the_rest_valid_yaml(self):
        out, changed = promote(SAMPLE, {"RAG Evaluation": "Built and measured a 42-question evaluation."})
        data = {s["skill"]: s for s in yaml.safe_load(out)["skills"]}
        self.assertEqual(changed, ["RAG Evaluation"])
        self.assertEqual(data["RAG Evaluation"]["level"], "working")
        self.assertEqual(data["RAG Evaluation"]["projects"], [PROJECT])
        self.assertIn("42-question", data["RAG Evaluation"]["evidence"])
        self.assertEqual((data["Python"]["level"], data["Docker"]["level"]), ("working", "none"))
        self.assertNotIn("in progress", out)

    def test_running_it_twice_changes_nothing_more(self):
        once, _ = promote(SAMPLE, {"RAG Evaluation": "x"})
        twice, changed = promote(once, {"RAG Evaluation": "x"})
        self.assertEqual((once, changed), (twice, []))

    def test_an_unknown_skill_is_an_error(self):
        with self.assertRaises(ValueError):
            promote(SAMPLE, {"Nope": "x"})

    def test_every_evidence_line_is_safe_plain_yaml(self):
        for text in list(RAG_SKILLS.values()) + list(SERVERLESS.values()):
            self.assertNotIn(": ", text)
            self.assertNotIn(" #", text)
        out, _ = promote(SAMPLE, {"RAG Evaluation": RAG_SKILLS["RAG Evaluation"]})
        yaml.safe_load(out)

    def test_the_real_stack_file_contains_every_skill_the_script_promotes(self):
        text = Path("knowledge/stack.yaml").read_text(encoding="utf-8")
        for name in list(RAG_SKILLS) + list(SERVERLESS):
            self.assertIn(f"- skill: {name}\n", text)


if __name__ == "__main__":
    unittest.main()
