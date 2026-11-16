import unittest
from datetime import date

from app.dates import _months_text, calculations_for, find_spans, wants_durations

TODAY = date(2026, 11, 16)


class FindSpanTests(unittest.TestCase):
    def months(self, text):
        return [s.months for s in find_spans(text, TODAY)]

    def test_the_forms_a_resume_uses(self):
        self.assertEqual(self.months("### Data Science Intern, 10 Pearls (July 2026 – Sept 2026)"), [2])
        self.assertEqual(self.months("Dec 2022 - June 2026"), [42])
        self.assertEqual(self.months("Nov 2024 to Jan 2025"), [2])
        self.assertEqual(self.months("Sept. 2026 – Oct. 2026"), [1])

    def test_present_is_measured_against_todays_date_in_any_capitalisation(self):
        self.assertEqual(self.months("Social Media Marketing Manager, freelance (March 2023 – present)"), [44])
        self.assertEqual(self.months("Mar 2023 – Present"), [44])
        self.assertEqual([s.months for s in find_spans("Mar 2023 – Present", date(2027, 3, 1))], [48])

    def test_single_months_and_backwards_ranges_are_ignored(self):
        self.assertEqual(self.months("Trace | Personal  Sept. 2026"), [])
        self.assertEqual(self.months("June 2026 – Jan 2026"), [])

    def test_data_file_style_borrows_the_role_from_the_lines_above(self):
        text = '    role: "Social Media Manager",\n    org: "Sunways Solar",\n    period: "Oct 2026 – Present",'
        span = find_spans(text, TODAY)[0]
        self.assertEqual(span.months, 1)
        self.assertIn("Sunways Solar", span.label)
        self.assertIn("Social Media Manager", span.label)

    def test_duplicates_are_removed_and_the_list_is_capped(self):
        line = "Role (March 2023 – present)"
        block = calculations_for([{"text": line}, {"text": line}], TODAY)      # the same text in two retrieved chunks
        self.assertEqual(block.count("March 2023 – present"), 1)
        many = "\n".join(f"Role {i} (Jan 20{10 + i} – Feb 20{10 + i})" for i in range(12))
        self.assertEqual(len(find_spans(many, TODAY)), 8)


class TextTests(unittest.TestCase):
    def test_human_durations(self):
        self.assertEqual([_months_text(m) for m in (0, 1, 2, 12, 13, 44)],
                         ["under 1 month", "1 month", "2 months", "1 year", "1 year 1 month", "3 years 8 months"])

    def test_calculation_block_states_today_the_numbers_and_does_not_repeat_the_range(self):
        chunks = [{"text": "### Data Science Intern, 10 Pearls (July 2026 – Sept 2026)\n"
                           "### Social Media Marketing Manager, freelance (March 2023 – present)"}]
        block = calculations_for(chunks, TODAY)
        self.assertIn("2026-11-16", block)
        self.assertIn("= 2 months (2 months; 3 calendar months", block)
        self.assertIn("= 3 years 8 months (44 months; 45 calendar months", block)
        self.assertEqual(block.count("March 2023 – present"), 1)

    def test_no_dates_means_no_block(self):
        self.assertIsNone(calculations_for([{"text": "no dates here, only 2026 on its own"}], TODAY))

    def test_which_questions_get_calculations(self):
        for q in ("How many years of experience does Faraj have?", "How long was the internship?",
                  "How many months at 10 Pearls?", "Since when has he freelanced?"):
            self.assertTrue(wants_durations(q), q)
        for q in ("What is Faraj's email?", "Which database does Origin IV use?"):
            self.assertFalse(wants_durations(q), q)


if __name__ == "__main__":
    unittest.main()
