"""The language model behind a tiny interface, so tests can use a scripted stand-in."""
from __future__ import annotations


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

    def generate_json(self, system: str, user: str) -> str:
        resp = self._client.models.generate_content(
            model=self.model,
            contents=user,
            config=self._types.GenerateContentConfig(
                system_instruction=system,
                temperature=self.temperature,
                response_mime_type="application/json",
            ),
        )
        return resp.text or ""
