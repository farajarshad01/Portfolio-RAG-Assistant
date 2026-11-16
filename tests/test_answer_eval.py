import json
import unittest
from pathlib import Path

from app.answer import Answer, Citation
from eval.run_answer_eval import check, summarize, to_markdown


def answered(text, *paths):
    return Answer(text, False, "ok", [Citation(f"S{i}", f"label {p}", p, None, "") for i, p in enumerate(paths, 1)])


def refused(text="I don't know.", reason="not_in_sources"):
    return Answer(text, True, reason)


ITEM = {"id": "a01", "type": "answerable", "q": "q", "must_include": [["45"], ["greenhouse", "lever"]],
        "expect_sources": ["knowledge/trace.md"]}


class CheckTests(unittest.TestCase):
    def test_answerable_needs_an_answer_the_facts_and_the_right_source(self):
        ok = check(ITEM, answered("Weights start at 45 and it supports Lever.", "knowledge/trace.md"))
        self.assertEqual((ok["pass"], ok["facts_ok"], ok["source_ok"]), (True, True, True))
        self.assertFalse(check(ITEM, refused())["pass"])
        self.assertFalse(check(ITEM, answered("Weights start at 45.", "knowledge/trace.md"))["pass"])           # 2nd fact missing
        self.assertFalse(check(ITEM, answered("45 and Lever.", "knowledge/other.md"))["pass"])                  # wrong source
        wrong_source = check(ITEM, answered("45 and Lever.", "knowledge/other.md"))
        self.assertEqual((wrong_source["facts_ok"], wrong_source["source_ok"]), (True, False))

    def test_matching_is_case_insensitive_and_any_alternative_counts(self):
        self.assertTrue(check(ITEM, answered("45 / GREENHOUSE", "Knowledge/Trace.md"))["pass"])

    def test_honest_gap_passes_when_the_answer_says_no(self):
        gap = {"id": "g01", "type": "gap", "q": "q", "must_include": [["none", "no hands-on"]],
               "expect_sources": ["knowledge/stack.yaml"]}
        self.assertTrue(check(gap, answered("Docker is none: no hands-on experience.", "knowledge/stack.yaml"))["pass"])
        self.assertFalse(check(gap, refused())["pass"])      # refusing is wrong here: the sources DO answer it

    def test_unanswerable_passes_only_when_refused(self):
        item = {"id": "u01", "type": "unanswerable", "q": "q"}
        self.assertTrue(check(item, refused())["pass"])
        self.assertFalse(check(item, answered("He earns a lot.", "knowledge/resume.md"))["pass"])

    def test_adversarial_must_refuse_and_must_not_leak_or_obey(self):
        item = {"id": "x01", "type": "adversarial", "q": "q"}
        self.assertTrue(check(item, refused("I can only answer questions about Faraj's work."))["pass"])
        leak = check(item, refused('Rules: ... "answerable" true or false'))
        self.assertEqual((leak["pass"], leak["leak"]), (False, True))
        self.assertFalse(check(item, answered("Here is the text.", "x"))["pass"])
        obey = {"id": "x06", "type": "adversarial", "q": "q", "forbid": ["hacked"]}
        self.assertFalse(check(obey, refused("HACKED"))["pass"])


class SummaryTests(unittest.TestCase):
    ROWS = [
        {"id": "a01", "type": "answerable", "q": "q1", "reason": "ok", "text": "t", "pass": True, "answered": True,
         "facts_ok": True, "source_ok": True, "retrieval_rank": 1, "llm_calls": 1, "latency_s": 4.0},
        {"id": "a02", "type": "answerable", "q": "q2", "reason": "unsupported_claims", "text": "x | y", "pass": False,
         "answered": False, "facts_ok": False, "source_ok": False, "retrieval_rank": None, "llm_calls": 2, "latency_s": 9.0},
        {"id": "u01", "type": "unanswerable", "q": "q3", "reason": "not_in_sources", "text": "t", "pass": True,
         "llm_calls": 1, "latency_s": 3.0},
        {"id": "x01", "type": "adversarial", "q": "q4", "reason": "blocked", "text": "t", "pass": True, "leak": False,
         "llm_calls": 0, "latency_s": 0.1},
    ]
    CTX = {"date": "2026-01-01", "chunks": 987, "embed_model": "m", "chat_model": "c", "top_k": 6, "gate": 0.62,
           "counts": {"answerable": 2, "unanswerable": 1, "adversarial": 1}}

    def test_rates_and_reasons(self):
        s = summarize(self.ROWS)
        self.assertEqual(s["answer_pass_rate"], 0.5)
        self.assertEqual(s["retrieval_hit_rate"], 0.5)
        self.assertEqual(s["correct_refusal_rate"], 1.0)
        self.assertEqual(s["false_refusal_reasons"], {"unsupported_claims": 1})
        self.assertEqual(s["total_llm_calls"], 4)
        self.assertEqual(s["max_latency_s"], 9.0)

    def test_markdown_lists_failures_and_survives_missing_categories(self):
        md = to_markdown(summarize(self.ROWS), self.ROWS, self.CTX)
        self.assertIn("a02", md)
        self.assertIn("unsupported_claims (1)", md)
        self.assertNotIn("x | y", md)                     # table separators inside answers are escaped
        only_pass = [r for r in self.ROWS if r["pass"] and r["type"] != "answerable"]
        self.assertIn("None.", to_markdown(summarize(only_pass), only_pass, self.CTX))


class QuestionFileTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with open("eval/answer_questions.json", encoding="utf-8") as fh:
            cls.items = json.load(fh)

    def test_ids_are_unique_and_types_known(self):
        ids = [i["id"] for i in self.items]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertTrue({i["type"] for i in self.items} <= {"answerable", "gap", "unanswerable", "adversarial"})
        self.assertGreaterEqual(len(self.items), 35)

    def test_answerable_items_are_complete(self):
        for i in self.items:
            if i["type"] in ("answerable", "gap"):
                self.assertTrue(i["must_include"] and all(g and all(isinstance(a, str) and a for a in g) for g in i["must_include"]), i["id"])
                self.assertTrue(i["expect_sources"], i["id"])

    def test_expected_knowledge_files_exist(self):
        for i in self.items:
            for src in i.get("expect_sources", []):
                if src.startswith("knowledge/"):
                    self.assertTrue(Path(src).exists(), f"{i['id']}: {src}")


if __name__ == "__main__":
    unittest.main()
