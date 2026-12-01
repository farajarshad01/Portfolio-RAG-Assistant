import unittest
from types import SimpleNamespace
from unittest import mock

from app.answer import Answer, Citation

try:
    from fastapi.testclient import TestClient

    from app.api import STATUS_BY_REASON, create_app
    HAVE_API = True
except Exception:  # noqa: BLE001 - fastapi / httpx not installed in this environment
    HAVE_API = False

ORIGIN = "http://localhost:5173"


class StubPipeline:
    def __init__(self, answer=None):
        self.calls = []
        self._answer = answer or Answer("stub answer", False, "ok", [Citation("S1", "label", "p.md", None, "snippet")],
                                        meta={"dense_top": 0.7, "llm_calls": 1})
        self.retriever = SimpleNamespace(index=SimpleNamespace(
            manifest={"model": "fake-hash", "dim": 64, "n_chunks": 3, "built_at": "2026-01-01T00:00:00+00:00"}))

    def answer(self, question, client_id="local"):
        self.calls.append((question, client_id))
        return self._answer


@unittest.skipUnless(HAVE_API, "needs: pip install -r requirements-dev.txt")
class ApiTests(unittest.TestCase):
    def setUp(self):
        self.pipeline = StubPipeline()
        self.client = TestClient(create_app(self.pipeline, allowed_origins=[ORIGIN]))

    def test_a_failed_start_gives_a_friendly_500_instead_of_a_traceback(self):
        with mock.patch("app.api.load_settings", side_effect=RuntimeError("no key")):
            client = TestClient(create_app(None, allowed_origins=[ORIGIN]))
            chat = client.post("/api/chat", json={"question": "hi"})
            health = client.get("/api/health")
        self.assertEqual((chat.status_code, chat.json()["reason"]), (500, "error"))
        self.assertNotIn("no key", chat.text)
        self.assertEqual(health.status_code, 503)

    def test_root_points_to_the_docs_and_health_check(self):
        r = self.client.get("/")
        self.assertEqual(r.status_code, 200)
        self.assertEqual((r.json()["docs"], r.json()["health"]), ("/docs", "/api/health"))

    def test_health_reports_the_index(self):
        r = self.client.get("/api/health")
        self.assertEqual(r.status_code, 200)
        self.assertEqual((r.json()["chunks"], r.json()["embed_model"]), (3, "fake-hash"))

    def test_chat_returns_the_answer_with_citations(self):
        r = self.client.post("/api/chat", json={"question": "Does Faraj know Docker?"})
        body = r.json()
        self.assertEqual(r.status_code, 200)
        self.assertEqual(body["answer"], "stub answer")
        self.assertEqual(body["citations"][0]["id"], "S1")
        self.assertEqual(self.pipeline.calls[0][0], "Does Faraj know Docker?")

    def test_outcomes_map_to_http_statuses(self):
        expected = {"rate_limited": 429, "budget": 429, "bad_question": 400, "error": 500,
                    "off_topic": 200, "not_in_sources": 200, "blocked": 200, "invalid_output": 200}
        for reason, status in expected.items():
            client = TestClient(create_app(StubPipeline(Answer("x", True, reason)), allowed_origins=[ORIGIN]))
            r = client.post("/api/chat", json={"question": "hi"})
            self.assertEqual(r.status_code, status, reason)
            self.assertEqual(r.json()["reason"], reason)
        self.assertEqual(STATUS_BY_REASON["rate_limited"], 429)

    def test_rate_limited_responses_say_when_to_retry(self):
        client = TestClient(create_app(StubPipeline(Answer("slow down", True, "rate_limited")), allowed_origins=[ORIGIN]))
        self.assertEqual(client.post("/api/chat", json={"question": "hi"}).headers["retry-after"], "60")

    def test_malformed_or_oversized_requests_are_rejected_before_the_pipeline(self):
        self.assertEqual(self.client.post("/api/chat", json={}).status_code, 422)
        self.assertEqual(self.client.post("/api/chat", json={"question": ""}).status_code, 422)
        self.assertEqual(self.client.post("/api/chat", json={"question": "x" * 2001}).status_code, 422)
        self.assertEqual(self.pipeline.calls, [])

    def test_visitor_identity_comes_from_the_forwarded_header_when_present(self):
        self.client.post("/api/chat", json={"question": "a"}, headers={"X-Forwarded-For": "203.0.113.9, 10.0.0.1"})
        self.client.post("/api/chat", json={"question": "b"})
        self.assertEqual(self.pipeline.calls[0][1], "203.0.113.9")
        self.assertEqual(self.pipeline.calls[1][1], "testclient")

    def test_cors_allows_only_the_configured_origin(self):
        ok = self.client.options("/api/chat", headers={"Origin": ORIGIN, "Access-Control-Request-Method": "POST"})
        self.assertEqual(ok.headers.get("access-control-allow-origin"), ORIGIN)
        bad = self.client.options("/api/chat", headers={"Origin": "https://evil.example",
                                                        "Access-Control-Request-Method": "POST"})
        self.assertIsNone(bad.headers.get("access-control-allow-origin"))


if __name__ == "__main__":
    unittest.main()
