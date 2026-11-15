"""The language model behind a tiny interface, so tests can use a scripted stand-in."""
from __future__ import annotations

import logging


class _DropAfcNotice(logging.Filter):
    """The SDK prints an advisory about automatic function calling on every call. We never use tools."""

    def filter(self, record: logging.LogRecord) -> bool:
        return "automatic function calling" not in record.getMessage().lower()


class LLM:
    def generate_json(self, system: str, user: str) -> str:
        raise NotImplementedError


class GeminiLLM(LLM):
    def __init__(self, api_key: str, model: str, temperature: float = 0.2):
        from google import genai            # imported here so tests need no SDK installed
        from google.genai import types

        self.model, self.temperature = model, temperature
        self._client = genai.Client(api_key=api_key)
        self._types = types
        logging.getLogger("google_genai.models").addFilter(_DropAfcNotice())

    def _config(self, system: str):
        settings = dict(system_instruction=system, temperature=self.temperature,
                        response_mime_type="application/json")
        afc = getattr(self._types, "AutomaticFunctionCallingConfig", None)
        if afc is not None:
            try:                                           # no tools are used, so switch the feature off
                return self._types.GenerateContentConfig(automatic_function_calling=afc(disable=True), **settings)
            except Exception:  # noqa: BLE001 - older SDK versions: fall back to the plain config
                pass
        return self._types.GenerateContentConfig(**settings)

    def generate_json(self, system: str, user: str) -> str:
        resp = self._client.models.generate_content(model=self.model, contents=user, config=self._config(system))
        return resp.text or ""
