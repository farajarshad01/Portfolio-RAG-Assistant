import unittest
from pathlib import Path

import yaml

from scripts.add_gap_skills import GAPS, STUDYING, add_gaps, set_studying

SAMPLE = """skills:
  - skill: Docker
    level: none
    projects: []
    evidence: None.

  - skill: PyTorch
    level: none
    projects: []
    evidence: No verified PyTorch work.
"""


def load(text):
    return {s["skill"]: s for s in yaml.safe_load(text)["skills"]}


class GapTests(unittest.TestCase):
    def test_adds_none_entries_and_keeps_the_yaml_valid(self):
        out, added = add_gaps(SAMPLE)
        data = load(out)
        self.assertEqual(added, list(GAPS))
        for name in GAPS:
            self.assertEqual(data[name]["level"], "none")
        self.assertEqual(data["Docker"]["level"], "none")

    def test_studying_updates_an_existing_none_entry_and_adds_missing_ones(self):
        out, changed = set_studying(SAMPLE)
        data = load(out)
        self.assertEqual(sorted(changed), sorted(STUDYING))
        self.assertEqual(data["PyTorch"]["level"], "learning")
        self.assertIn("studying", data["PyTorch"]["evidence"])
        self.assertEqual(data["TensorFlow"]["level"], "learning")      # was missing, so it was added
        self.assertEqual(data["Docker"]["level"], "none")              # untouched

    def test_running_everything_twice_changes_nothing_more(self):
        once, _ = set_studying(add_gaps(SAMPLE)[0])
        twice, a = add_gaps(once)
        twice, b = set_studying(twice)
        self.assertEqual((once, a, b), (twice, [], []))

    def test_a_skill_that_is_already_working_is_not_downgraded(self):
        text = SAMPLE.replace("level: none\n    projects: []\n    evidence: No verified PyTorch work.", "level: working\n    projects: []\n    evidence: Built it.")
        out, changed = set_studying(text)
        self.assertEqual(load(out)["PyTorch"]["level"], "working")
        self.assertNotIn("PyTorch", changed)

    def test_evidence_is_safe_plain_yaml(self):
        for text in list(GAPS.values()) + list(STUDYING.values()):
            self.assertNotIn(": ", text)
            self.assertNotIn(" #", text)

    def test_works_on_the_real_stack_file(self):
        out, _ = add_gaps(Path("knowledge/stack.yaml").read_text(encoding="utf-8"))
        out, _ = set_studying(out)
        data = load(out)
        self.assertEqual(data["Django"]["level"], "none")
        self.assertEqual(data["PyTorch"]["level"], "learning")


if __name__ == "__main__":
    unittest.main()
