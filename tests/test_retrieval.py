import json
import unittest

import numpy as np

from app.embeddings import HashEmbedder
from app.index import Index
from app.retrieval import BM25, Retriever, rrf, tokenize
from eval.run_calibration import best_threshold
from eval.run_retrieval_probe import evaluate, first_hit_rank

DIM = 128

CHUNKS = [
    {"id": "c0", "source_type": "code", "project": "Trace", "path": "backend/worker/monitor.py", "name": "run_monitor",
     "section": None, "start_line": 1, "end_line": 9,
     "text": "def run_monitor(): the circuit breaker stops after repeated 429 errors from gemini"},
    {"id": "c1", "source_type": "writeup", "project": "Trace", "path": "knowledge/trace.md", "name": None,
     "section": "What went wrong", "start_line": 1, "end_line": 5,
     "text": "Trace uses a circuit breaker and request pacing to avoid Gemini rate limit errors"},
    {"id": "c2", "source_type": "code", "project": "Origin IV", "path": "src/lib/session.js", "name": "encryptSession",
     "section": None, "start_line": 3, "end_line": 12,
     "text": "export function encryptSession(payload) { AES-256 cookie session encryption }"},
    {"id": "c3", "source_type": "stack", "project": None, "path": "knowledge/stack.yaml", "name": "Docker",
     "section": "none", "start_line": None, "end_line": None,
     "text": "Skill: Docker Level: none (no hands-on experience) Projects: none"},
    {"id": "c4", "source_type": "code", "project": "Promptify", "path": "backend/shopify_service.py", "name": "deploy_store",
     "section": None, "start_line": 10, "end_line": 40,
     "text": "def deploy_store(blueprint): run the Shopify GraphQL mutation productCreate to deploy the store"},
]


def make_retriever():
    emb = HashEmbedder(DIM)
    vectors = emb.embed_documents([c["text"] for c in CHUNKS])
    return Retriever(Index(vectors, CHUNKS, {"model": "fake-hash", "dim": DIM}), emb)


class TokenizeTests(unittest.TestCase):
    def test_identifiers_keep_whole_form_and_parts(self):
        t = tokenize("handleSubmit get_user_id HTTPServer")
        for expected in ("handlesubmit", "handle", "submit", "get_user_id", "get", "user", "id", "httpserver", "http", "server"):
            self.assertIn(expected, t)

    def test_drops_stopwords_and_single_letters(self):
        self.assertEqual(tokenize("How does the a x circuit work"), ["circuit", "work"])


class BM25Tests(unittest.TestCase):
    def test_rare_matching_words_rank_first(self):
        docs = [tokenize(c["text"]) for c in CHUNKS]
        s = BM25(docs).scores(tokenize("circuit breaker"))
        self.assertEqual(set(np.argsort(-s)[:2]), {0, 1})
        self.assertEqual(float(s[3]), 0.0)

    def test_exact_identifier_wins(self):
        r = make_retriever()
        self.assertEqual(r.search("run_monitor", mode="bm25")[0].chunk["id"], "c0")

    def test_no_matching_words_means_no_keyword_results(self):
        self.assertEqual(make_retriever().search("zzzzqqq", mode="bm25"), [])


class FusionTests(unittest.TestCase):
    def test_chunk_in_both_lists_beats_chunks_in_one(self):
        fused = rrf([[1, 2, 3], [3, 4, 5]], k=60)
        self.assertEqual(max(fused, key=fused.get), 3)

    def test_formula(self):
        self.assertAlmostEqual(rrf([[7]], k=60)[7], 1 / 61)


class RetrieverTests(unittest.TestCase):
    def test_hybrid_finds_the_right_chunk_and_reports_both_ranks(self):
        top = make_retriever().search("Shopify GraphQL productCreate", k=3)[0]
        self.assertEqual(top.chunk["id"], "c4")
        self.assertIsNotNone(top.dense_rank)
        self.assertIsNotNone(top.bm25_rank)

    def test_filters_by_source_type_and_project(self):
        r = make_retriever()
        self.assertTrue(all(h.chunk["source_type"] == "code" for h in r.search("circuit breaker", k=5, source_types={"code"})))
        only = r.search("encryption", k=5, projects={"Origin IV"})
        self.assertEqual([h.chunk["id"] for h in only], ["c2"])

    def test_unknown_mode_is_rejected(self):
        with self.assertRaises(ValueError):
            make_retriever().search("x", mode="magic")

    def test_query_embedding_is_cached(self):
        r = make_retriever()
        calls = []
        original = r.embedder.embed_queries
        r.embedder.embed_queries = lambda texts: (calls.append(texts), original(texts))[1]
        r.search("circuit breaker", mode="dense")
        r.search("circuit breaker", mode="hybrid")
        self.assertEqual(len(calls), 1)


class ProbeTests(unittest.TestCase):
    def test_first_hit_rank_uses_project_and_path(self):
        hits = make_retriever().search("circuit breaker", k=5, mode="bm25")
        self.assertEqual(first_hit_rank(hits, ["knowledge/trace.md"]), 2 if hits[0].chunk["id"] == "c0" else 1)
        self.assertIsNone(first_hit_rank(hits, ["does/not/exist.py"]))
        self.assertIsNotNone(first_hit_rank(hits, ["Trace/backend/worker"]))

    def test_evaluate_reports_hit_rate_and_mrr(self):
        qs = [{"q": "Shopify GraphQL productCreate", "expect": ["backend/shopify_service.py"]},
              {"q": "circuit breaker", "expect": ["nothing/matches"]}]
        out = evaluate(make_retriever(), qs, k=3)
        self.assertEqual(out["summary"]["hybrid"]["hit@k"], 0.5)
        self.assertAlmostEqual(out["summary"]["hybrid"]["mrr"], 0.5)

    def test_probe_file_is_valid_and_points_at_real_knowledge_files(self):
        with open("eval/retrieval_probe.json", encoding="utf-8") as fh:
            qs = json.load(fh)
        self.assertGreaterEqual(len(qs), 15)
        self.assertTrue(all(q["q"] and q["expect"] for q in qs))


class SignalTests(unittest.TestCase):
    def test_covered_question_has_full_keyword_coverage_and_the_owner_name_is_ignored(self):
        r = make_retriever()
        s = r.signals("circuit breaker gemini")
        self.assertEqual(s["kw_coverage"], 1.0)
        self.assertGreater(s["kw_top"], 0)
        self.assertEqual(r.signals("faraj circuit breaker gemini")["kw_coverage"], 1.0)

    def test_unrelated_question_has_no_keyword_coverage(self):
        s = make_retriever().signals("zzzzqqq vvvvwww")
        self.assertEqual((s["kw_top"], s["kw_coverage"]), (0.0, 0.0))

    def test_partial_coverage_is_a_fraction(self):
        s = make_retriever().signals("circuit breaker unicorn rainbow")
        self.assertAlmostEqual(s["kw_coverage"], 0.5)

    def test_dense_top_is_a_cosine_in_range(self):
        self.assertLessEqual(make_retriever().signals("anything at all")["dense_top"], 1.0 + 1e-6)


class ThresholdTests(unittest.TestCase):
    def test_perfectly_separable_groups_get_a_clean_cut_between_them(self):
        b = best_threshold([0.7, 0.8, 0.9], [0.2, 0.3, 0.4])
        self.assertTrue(0.4 < b["threshold"] < 0.7)
        self.assertEqual((b["kept"], b["refused"]), (1.0, 1.0))

    def test_overlapping_groups_report_the_trade_off(self):
        b = best_threshold([0.5, 0.7, 0.9], [0.3, 0.6])
        self.assertAlmostEqual(b["balanced"], 0.5 * (1.0 + 0.5) if b["kept"] == 1.0 else b["balanced"])
        self.assertGreaterEqual(b["balanced"], 0.75)


class HelperTests(unittest.TestCase):
    def test_project_words_come_from_project_names(self):
        words = make_retriever().project_words()
        self.assertTrue({"trace", "origin", "promptify"} <= words)
        self.assertNotIn("site", words)

    def test_pinned_finds_chunks_by_source_type_and_section_prefix(self):
        r = make_retriever()
        self.assertEqual([c["id"] for c in r.pinned("writeup", "what went")], ["c1"])
        self.assertEqual(r.pinned("resume", "Experience"), [])


if __name__ == "__main__":
    unittest.main()
