"""The web API: a thin layer over the answer pipeline.

    uvicorn app.api:app --reload          # then open http://127.0.0.1:8000/docs

The endpoint functions are plain `def`, not `async def`: answering waits on network calls, and FastAPI runs
plain functions in a thread pool, so one slow question does not block the others.
"""
import logging
import os
import threading
import time
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from app.config import load_settings
from app.factory import build_pipeline

log = logging.getLogger("rag")
ROOT = Path(__file__).resolve().parents[1]      # the project folder, wherever the app is started from
_BUILD_LOCK = threading.Lock()

# How an outcome is reported to the browser. Everything not listed (answers, polite refusals) is a plain 200.
STATUS_BY_REASON = {"rate_limited": 429, "budget": 429, "bad_question": 400, "error": 500}


class ChatRequest(BaseModel):
    # the pipeline enforces the friendlier 300-character limit; this only stops absurdly large bodies
    question: str = Field(min_length=1, max_length=2000)


def client_id_from(request: Request) -> str:
    """Who is asking, for the per-visitor rate limit. Behind a proxy (such as Vercel) the visitor's address is
    the first entry of X-Forwarded-For. Only trust that header when a proxy you control sets it."""
    forwarded = request.headers.get("x-forwarded-for", "")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def get_pipeline(app: FastAPI):
    """The answer pipeline, built the first time it is needed. Serverless hosts do not always run startup events,
    so nothing depends on them. The lock stops two simultaneous first requests from building it twice."""
    if app.state.pipeline is None:
        with _BUILD_LOCK:
            if app.state.pipeline is None:
                settings = load_settings()
                cache = None if os.environ.get("QUERY_CACHE", "on").lower() == "off" else str(ROOT / "data" / "query_cache.json")
                app.state.pipeline = build_pipeline(settings, index_dir=str(ROOT / "index"), query_cache_path=cache)
    return app.state.pipeline


UNAVAILABLE = {"answer": "The assistant is not available right now. Please try again later.", "refused": True,
               "reason": "error", "cached": False, "citations": []}


def create_app(pipeline=None, allowed_origins=None) -> FastAPI:
    app = FastAPI(title="Portfolio RAG Assistant")
    app.state.pipeline = pipeline

    if allowed_origins is None:
        raw = os.environ.get("ALLOWED_ORIGINS", "http://localhost:5173,http://localhost:3000")
        allowed_origins = [o.strip() for o in raw.split(",") if o.strip()]
    app.add_middleware(CORSMiddleware, allow_origins=allowed_origins, allow_methods=["GET", "POST"],
                       allow_headers=["Content-Type"])

    @app.get("/")
    def root():
        """A friendly pointer, so opening the server's address in a browser does not just say Not Found."""
        return {"name": "Portfolio RAG Assistant API", "docs": "/docs", "health": "/api/health",
                "chat": "POST /api/chat with {\"question\": \"...\"}"}

    @app.get("/api/health")
    def health(request: Request):
        try:
            manifest = get_pipeline(request.app).retriever.index.manifest
        except Exception:  # noqa: BLE001 - missing key or index
            log.exception("could not start the assistant")
            return JSONResponse(status_code=503, content={"status": "error"})
        return {"status": "ok", "embed_model": manifest.get("model"), "dim": manifest.get("dim"),
                "chunks": manifest.get("n_chunks"), "built_at": manifest.get("built_at")}

    @app.post("/api/chat")
    def chat(body: ChatRequest, request: Request):
        started = time.perf_counter()
        try:
            pipeline = get_pipeline(request.app)
        except Exception:  # noqa: BLE001 - missing key or index: tell the visitor nothing technical
            log.exception("could not start the assistant")
            return JSONResponse(status_code=500, content=UNAVAILABLE)
        answer = pipeline.answer(body.question, client_id_from(request))
        # log the outcome, never the question text: visitors' questions are their data
        log.info("chat reason=%s cached=%s dense_top=%s llm_calls=%s ms=%d", answer.reason, answer.cached,
                 answer.meta.get("dense_top"), answer.meta.get("llm_calls"), (time.perf_counter() - started) * 1000)
        headers = {"Retry-After": "60"} if answer.reason == "rate_limited" else None
        return JSONResponse(status_code=STATUS_BY_REASON.get(answer.reason, 200), content=answer.to_dict(),
                            headers=headers)

    return app


app = create_app()
