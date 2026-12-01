import json
import unittest
from pathlib import Path

import yaml

from scripts.export_skills import GROUPS, build_groups

STACK = {"skills": [
    {"skill": "Python", "level": "working"}, {"skill": "Docker", "level": "none"},
    {"skill": "RAG", "level": "learning"}, {"skill": "SQL", "level": "working"},
]}


class ExportTests(unittest.TestCase):
    def test_keeps_shown_levels_hides_gaps_and_puts_learning_last(self):
        out = build_groups(STACK, {"Mixed": ["RAG", "Python", "Docker", "SQL"]})
        self.assertEqual([(s["name"], s["level"]) for s in out[0]["skills"]],
                         [("Python", "working"), ("SQL", "working"), ("RAG", "learning")])

    def test_groups_with_nothing_to_show_are_dropped(self):
        self.assertEqual(build_groups(STACK, {"Gaps": ["Docker"]}), [])

    def test_a_skill_missing_from_the_stack_file_is_an_error(self):
        with self.assertRaises(ValueError):
            build_groups(STACK, {"G": ["Nope"]})

    def test_the_real_stack_file_contains_every_listed_skill(self):
        stack = yaml.safe_load(Path("knowledge/stack.yaml").read_text(encoding="utf-8"))
        build_groups(stack, GROUPS)        # raises with the names if any are missing

    def test_the_committed_site_data_is_current(self):
        stack = yaml.safe_load(Path("knowledge/stack.yaml").read_text(encoding="utf-8"))
        site = json.loads(Path("web/src/skills.json").read_text(encoding="utf-8"))
        self.assertEqual(site, build_groups(stack), "stack.yaml changed: run  python scripts/export_skills.py")


if __name__ == "__main__":
    unittest.main()
