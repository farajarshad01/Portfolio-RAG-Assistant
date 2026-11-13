"""Settings, read from environment variables (and an optional local .env file)."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def load_dotenv(path: str = ".env") -> None:
    """Minimal .env reader: KEY=VALUE lines. Real environment variables win."""
    p = Path(path)
    if not p.exists():
        return
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


@dataclass(frozen=True)
class Settings:
    gemini_api_key: str
    embed_model: str
    embed_dim: int
    chat_model: str


def load_settings(require_key: bool = True) -> Settings:
    load_dotenv()
    key = os.environ.get("GEMINI_API_KEY", "")
    if require_key and not key:
        raise RuntimeError("GEMINI_API_KEY is not set. Copy .env.example to .env and fill it in.")
    return Settings(
        gemini_api_key=key,
        embed_model=os.environ.get("EMBED_MODEL", "gemini-embedding-001"),
        embed_dim=int(os.environ.get("EMBED_DIM", "768")),
        chat_model=os.environ.get("CHAT_MODEL", "gemini-2.5-flash"),
    )
