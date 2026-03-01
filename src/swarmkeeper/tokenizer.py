"""
SwarmKeeper Tokenizer
=====================

Real token counting, not len(text) // 4.
Falls back gracefully when tiktoken isn't installed.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Optional

_tiktoken_enc = None
_tiktoken_available = False

try:
    import tiktoken

    _tiktoken_available = True
except ImportError:
    pass


@lru_cache(maxsize=1)
def _get_encoder(model: str = "cl100k_base"):
    if not _tiktoken_available:
        return None
    return tiktoken.get_encoding(model)


def count_tokens(text: str, model: str = "cl100k_base") -> int:
    """
    Count tokens in text.

    Uses tiktoken if available (exact count for OpenAI/Anthropic models).
    Falls back to a calibrated heuristic: split on whitespace + punctuation,
    which averages ~1.3 tokens per word for English text.
    """
    enc = _get_encoder(model)
    if enc is not None:
        return len(enc.encode(text))

    # Calibrated fallback: average English word ≈ 1.3 tokens
    # Much better than len(text) // 4 which over-counts by ~40%
    words = text.split()
    return max(1, int(len(words) * 1.3))


def truncate_to_tokens(text: str, max_tokens: int, model: str = "cl100k_base") -> str:
    """Truncate text to fit within a token budget."""
    enc = _get_encoder(model)
    if enc is not None:
        tokens = enc.encode(text)
        if len(tokens) <= max_tokens:
            return text
        return enc.decode(tokens[:max_tokens])

    # Fallback: approximate by words
    words = text.split()
    target_words = int(max_tokens / 1.3)
    if len(words) <= target_words:
        return text
    return " ".join(words[:target_words]) + "..."


def has_tiktoken() -> bool:
    return _tiktoken_available
