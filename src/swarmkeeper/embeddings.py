"""
SwarmKeeper Embedding Providers
===============================

Pluggable embedding backends:
  - LocalEmbedder:   sentence-transformers (default, no API needed)
  - OpenAIEmbedder:  text-embedding-3-small via OpenAI API
  - NumpyEmbedder:   Bag-of-words fallback (zero deps beyond numpy)

All embedders return normalized float vectors for cosine similarity.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from typing import Optional

import numpy as np


class BaseEmbedder(ABC):
    """Abstract embedding provider."""

    dim: int = 384  # default dimension

    @abstractmethod
    def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of texts. Returns list of float vectors."""
        ...

    def embed_one(self, text: str) -> list[float]:
        return self.embed([text])[0]


class NumpyEmbedder(BaseEmbedder):
    """
    Lightweight bag-of-words embedder using only numpy.
    Uses character trigram hashing for zero-dependency operation.
    Not as good as transformer embeddings but works everywhere.
    """

    def __init__(self, dim: int = 384):
        self.dim = dim

    def embed(self, texts: list[str]) -> list[list[float]]:
        results = []
        for text in texts:
            vec = np.zeros(self.dim, dtype=np.float32)
            text_lower = text.lower()
            # Character trigram hashing
            for i in range(len(text_lower) - 2):
                trigram = text_lower[i : i + 3]
                h = hash(trigram) % self.dim
                vec[h] += 1.0
            # Word unigram hashing (different hash space)
            for word in text_lower.split():
                h = hash(word + "_w") % self.dim
                vec[h] += 2.0
            # Normalize to unit vector
            norm = np.linalg.norm(vec)
            if norm > 0:
                vec = vec / norm
            results.append(vec.tolist())
        return results


class LocalEmbedder(BaseEmbedder):
    """
    sentence-transformers embedder. Runs locally, no API key needed.
    Default model: all-MiniLM-L6-v2 (384-dim, fast, good quality).
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError:
            raise ImportError(
                "sentence-transformers required: pip install swarmkeeper[embeddings]"
            )
        self._model = SentenceTransformer(model_name)
        self.dim = self._model.get_sentence_embedding_dimension()

    def embed(self, texts: list[str]) -> list[list[float]]:
        embeddings = self._model.encode(texts, normalize_embeddings=True)
        return embeddings.tolist()


class OpenAIEmbedder(BaseEmbedder):
    """OpenAI text-embedding-3-small (1536-dim)."""

    def __init__(self, api_key: Optional[str] = None, model: str = "text-embedding-3-small"):
        try:
            import openai
        except ImportError:
            raise ImportError("openai required: pip install swarmkeeper[openai]")
        self._client = openai.OpenAI(api_key=api_key)
        self._model = model
        self.dim = 1536

    def embed(self, texts: list[str]) -> list[list[float]]:
        resp = self._client.embeddings.create(input=texts, model=self._model)
        return [d.embedding for d in resp.data]


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """Cosine similarity between two vectors."""
    a_arr = np.array(a, dtype=np.float32)
    b_arr = np.array(b, dtype=np.float32)
    dot = np.dot(a_arr, b_arr)
    norm_a = np.linalg.norm(a_arr)
    norm_b = np.linalg.norm(b_arr)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(dot / (norm_a * norm_b))
