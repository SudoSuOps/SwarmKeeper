"""OpenAI adapter with error handling."""

from __future__ import annotations

from typing import Optional

from .base import BaseAdapter


class OpenAIAdapter(BaseAdapter):
    def __init__(self, api_key: Optional[str] = None, model: str = "gpt-4o-mini"):
        try:
            import openai
        except ImportError:
            raise ImportError("openai required: pip install swarmkeeper[openai]")
        self._client = openai.OpenAI(api_key=api_key)
        self._model = model

    def _call(self, system: str, user: str, max_tokens: int = 1024) -> str:
        resp = self._client.chat.completions.create(
            model=self._model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            max_tokens=max_tokens,
        )
        return resp.choices[0].message.content or ""
