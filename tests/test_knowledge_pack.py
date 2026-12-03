import unittest
from pathlib import Path

from app.answer import PROFILE_TYPES, PINNED
from ingest.build_corpus import KNOWLEDGE_TYPES
from ingest.chunkers import chunk_file

K = Path("knowledge")


def text(name):
    return (K / name).read_text(encoding="utf-8")


class KnowledgePackTests(unittest.TestCase):
    def test_every_personal_file_has_a_type_the_experience_route_searches(self):
        for name in ("resume.md", "contact.md", "roles.md", "about.md"):
            self.assertIn(KNOWLEDGE_TYPES[name], PROFILE_TYPES)

    def test_about_facts_are_present(self):
        about = text("about.md")
        self.assertIn("24 years old", about)
        self.assertIn("MERN", about)
        self.assertIn("Python", about)

    def test_location_and_relocation_are_present(self):
        contact = text("contact.md")
        for word in ("Gujranwala", "Lahore", "Islamabad"):
            self.assertIn(word, contact)

    def test_experience_lists_the_internship_and_both_freelance_periods(self):
        pieces = [p for p in chunk_file("knowledge/resume.md", text("resume.md")) if (p.section or "").startswith(PINNED[1])]
        self.assertEqual(len(pieces), 3)                       # all of them fit in the pinned slots
        joined = " ".join(p.text + (p.section or "") for p in pieces)
        for needle in ("10 Pearls", "June 2026", "March 2023", "self-directed"):
            self.assertIn(needle, joined)

    def test_what_he_is_looking_for_is_recorded(self):
        roles = text("roles.md")
        for needle in ("full-time", "remote and on-site", "10 days", "salary expectations directly"):
            self.assertIn(needle, roles)

    def test_english_stacks_and_deep_learning_are_recorded(self):
        about = text("about.md")
        for needle in ("professional level", "Django, Flask or Java", "studying deep learning"):
            self.assertIn(needle, about)

    def test_the_resume_file_matches_the_pdf_skills_line(self):
        resume = text("resume.md")
        for skill in ("RAG", "Embeddings", "Hybrid Search", "LLM Evaluation", "React.js", "Pytest", "Gemini API"):
            self.assertIn(skill, resume)


if __name__ == "__main__":
    unittest.main()
