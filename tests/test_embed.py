import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from app.embeddings import HashEmbedder, is_retryable, normalize
from app.index import IndexMismatch, dense_search, load_index
from ingest.embed import Pacer, run

DIM = 64


class ApiErr(Exception):
    def __init__(self, code, msg=""):
        super().__init__(f"{code} {msg}")
        self.code = code


class Counting(HashEmbedder):
    def __init__(self):
        super().__init__(DIM)
        self.calls, self.texts_seen = 0, 0

    def embed_documents(self, texts):
        self.calls += 1
        self.texts_seen += len(texts)
        return super().embed_documents(texts)


class GoodThenBad(Counting):
    def embed_documents(self, texts):
        if self.calls >= 1:
            self.calls += 1
            raise ApiErr(503, "UNAVAILABLE")
        return super().embed_documents(texts)


class AlwaysFail(Counting):
    def __init__(self, code):
        super().__init__()
        self.code = code

    def embed_documents(self, texts):
        self.calls += 1
        raise ApiErr(self.code)


class Flaky(Counting):
    def embed_documents(self, texts):
        if self.calls == 0:
            self.calls += 1
            raise ApiErr(503, "UNAVAILABLE")
        return super().embed_documents(texts)


class SingleOnly(Counting):
    def embed_documents(self, texts):
        if len(texts) > 1:
            self.calls += 1
            raise ApiErr(400, "INVALID_ARGUMENT")
        return super().embed_documents(texts)


def write_chunks(path, n=10, source_type="writeup"):
    with open(path, "w", encoding="utf-8") as fh:
        for i in range(n):
            c = {"id": f"id{i}", "text": f"text {i}", "embed_text": f"chunk number {i} about topic{i % 3} and more words",
                 "source_type": source_type, "project": "P", "path": "x.md", "start_line": 1, "end_line": 2,
                 "section": None, "name": None, "kind": "section", "url": None, "language": None}
            fh.write(json.dumps(c) + "\n")


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.chunks = str(self.dir / "chunks.jsonl")
        self.index = str(self.dir / "index")
        self.cache = str(self.dir / "cache.npz")
        write_chunks(self.chunks)
        self.sleeps = []

    def tearDown(self):
        self.tmp.cleanup()

    def go(self, embedder, **kw):
        kw.setdefault("batch_size", 3)
        kw.setdefault("tpm", 10**9)
        kw.setdefault("min_interval", 0.0)
        return run(self.chunks, self.index, self.cache, embedder, sleep=self.sleeps.append, log=lambda *a: None, **kw)


class VectorBasics(unittest.TestCase):
    def test_normalize_gives_unit_length_and_survives_zero_vectors(self):
        out = normalize(np.array([[3.0, 4.0], [0.0, 0.0]]))
        self.assertAlmostEqual(float(np.linalg.norm(out[0])), 1.0, places=5)
        self.assertTrue(np.isfinite(out).all())

    def test_hash_embedder_is_deterministic_and_prefers_shared_words(self):
        e = HashEmbedder(DIM)
        a, b, c = e.embed_documents(["gemini rate limit errors", "gemini rate limit errors again", "react gallery animation"])
        self.assertTrue(np.allclose(a, e.embed_documents(["gemini rate limit errors"])[0]))
        self.assertGreater(float(a @ b), float(a @ c))

    def test_retryable_errors(self):
        self.assertTrue(is_retryable(ApiErr(429)))
        self.assertTrue(is_retryable(RuntimeError("RESOURCE_EXHAUSTED: quota")))
        self.assertFalse(is_retryable(ApiErr(400)))
        self.assertFalse(is_retryable(ApiErr(403)))
        self.assertFalse(is_retryable(ValueError("bad value")))

    def test_pacer_spaces_requests_by_token_budget(self):
        slept, t = [], [100.0]
        p = Pacer(tpm=1000, min_interval=1.0, clock=lambda: t[0], sleep=slept.append)
        p.wait(500)
        self.assertEqual(slept, [])                 # first request goes straight away
        p.wait(500)                                 # 500 tokens at 1000/min = 30 s
        self.assertEqual(slept, [30.0])


class BuildTests(Base):
    def test_builds_index_then_second_run_embeds_nothing(self):
        e = Counting()
        self.assertEqual(self.go(e), 0)
        idx = load_index(self.index, expect_model="fake-hash", expect_dim=DIM)
        self.assertEqual(idx.vectors.shape, (10, DIM))
        self.assertEqual(idx.manifest["model"], "fake-hash")
        self.assertEqual(e.texts_seen, 10)
        e2 = Counting()
        self.assertEqual(self.go(e2), 0)
        self.assertEqual(e2.calls, 0)

    def test_changed_chunk_is_the_only_one_re_embedded(self):
        self.go(Counting())
        lines = Path(self.chunks).read_text(encoding="utf-8").splitlines()
        c = json.loads(lines[4]); c["embed_text"] += " EDITED"; lines[4] = json.dumps(c)
        Path(self.chunks).write_text("\n".join(lines) + "\n", encoding="utf-8")
        e = Counting()
        self.assertEqual(self.go(e), 0)
        self.assertEqual(e.texts_seen, 1)

    def test_temporary_error_is_retried_with_backoff(self):
        self.assertEqual(self.go(Flaky()), 0)
        self.assertEqual(self.sleeps, [2.0])

    def test_circuit_breaker_stops_and_progress_is_kept_for_resume(self):
        bad = GoodThenBad()
        self.assertEqual(self.go(bad, max_retries=0, breaker_threshold=3), 2)
        self.assertFalse((Path(self.index) / "manifest.json").exists())
        good = Counting()
        self.assertEqual(self.go(good), 0)
        self.assertEqual(good.texts_seen, 7)         # 10 chunks minus the 3 saved before the failure

    def test_breaker_call_count(self):
        e = AlwaysFail(503)
        self.assertEqual(self.go(e, max_retries=1, breaker_threshold=3), 2)
        self.assertEqual(e.calls, 6)                 # 3 batches x (1 try + 1 retry)

    def test_bad_key_fails_fast_without_hammering(self):
        e = AlwaysFail(403)
        self.assertEqual(self.go(e), 2)
        self.assertEqual(e.calls, 2)                 # the batch, then one probe

    def test_falls_back_to_single_requests_when_batches_are_rejected(self):
        e = SingleOnly()
        self.assertEqual(self.go(e), 0)
        self.assertEqual(load_index(self.index).vectors.shape[0], 10)

    def test_limit_warms_the_cache_but_does_not_write_a_partial_index(self):
        self.assertEqual(self.go(Counting(), limit=3), 3)
        self.assertFalse((Path(self.index) / "manifest.json").exists())

    def test_dry_run_makes_no_calls_and_writes_nothing(self):
        e = Counting()
        self.assertEqual(self.go(e, dry_run=True), 0)
        self.assertEqual(e.calls, 0)
        self.assertFalse(Path(self.index).exists())


class IndexTests(Base):
    def test_index_refuses_a_different_model_or_dimension(self):
        self.go(Counting())
        with self.assertRaises(IndexMismatch):
            load_index(self.index, expect_model="gemini-embedding-001")
        with self.assertRaises(IndexMismatch):
            load_index(self.index, expect_model="fake-hash", expect_dim=768)
        with self.assertRaises(IndexMismatch):
            load_index(str(self.dir / "nope"))

    def test_dense_search_finds_a_chunk_by_its_own_text_and_respects_filters(self):
        self.go(Counting())
        idx = load_index(self.index)
        q = HashEmbedder(DIM).embed_queries(["chunk number 7 about topic1 and more words"])[0]
        top = dense_search(idx, q, k=3)
        self.assertEqual(top[0][1]["id"], "id7")
        self.assertEqual(dense_search(idx, q, k=3, source_types={"code"}), [])


if __name__ == "__main__":
    unittest.main()
