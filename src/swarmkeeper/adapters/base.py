"""Base LLM adapter with memory-aware query."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional


class BaseAdapter(ABC):
    """
    LLM provider adapter.

    Subclasses implement _call() for the raw API call.
    The query() method handles memory context injection.
    """

    @abstractmethod
    def _call(self, system: str, user: str, max_tokens: int = 1024) -> str:
        """Raw LLM call. Returns the response text."""
        ...

    def query(
        self,
        user_message: str,
        system_prompt: str = "",
        memory_context: str = "",
        max_tokens: int = 1024,
    ) -> str:
        """
        Query the LLM with optional memory context injected into system prompt.

        Memory context is prepended to the system prompt, separated by a newline.
        This preserves system prompt semantics (unlike AgentKeeper's Gemini adapter).
        """
        parts = []
        if memory_context:
            parts.append(memory_context)
        if system_prompt:
            parts.append(system_prompt)
        full_system = "\n\n".join(parts) if parts else "You are a helpful assistant."

        return self._call(full_system, user_message, max_tokens)
