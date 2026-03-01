"""Anthropic adapter with proper system prompt handling."""

from __future__ import annotations

from typing import Optional

from .base import BaseAdapter


class AnthropicAdapter(BaseAdapter):
    def __init__(self, api_key: Optional[str] = None, model: str = "claude-sonnet-4-6"):
        try:
            import anthropic
        except ImportError:
            raise ImportError("anthropic required: pip install swarmkeeper[anthropic]")
        self._client = anthropic.Anthropic(api_key=api_key)
        self._model = model

    def _call(self, system: str, user: str, max_tokens: int = 1024) -> str:
        resp = self._client.messages.create(
            model=self._model,
            system=system,
            messages=[{"role": "user", "content": user}],
            max_tokens=max_tokens,
        )
        return resp.content[0].text
