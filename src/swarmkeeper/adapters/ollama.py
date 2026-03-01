"""Ollama adapter with proper error handling."""

from __future__ import annotations

from typing import Optional

from .base import BaseAdapter


class OllamaAdapter(BaseAdapter):
    def __init__(
        self,
        model: str = "llama3.1",
        base_url: str = "http://localhost:11434",
    ):
        try:
            import httpx
        except ImportError:
            raise ImportError("httpx required: pip install swarmkeeper[ollama]")
        self._client = httpx
        self._model = model
        self._base_url = base_url.rstrip("/")

    def _call(self, system: str, user: str, max_tokens: int = 1024) -> str:
        import httpx

        resp = httpx.post(
            f"{self._base_url}/api/chat",
            json={
                "model": self._model,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                "stream": False,
                "options": {"num_predict": max_tokens},
            },
            timeout=120.0,
        )
        resp.raise_for_status()
        return resp.json()["message"]["content"]
