"""Entry point for Vercel: it serves the FastAPI app below as a Python function."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))   # so `import app` finds the project folder

from app.api import app  # noqa: E402,F401
