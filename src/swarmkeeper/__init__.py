"""
SwarmKeeper — Production-grade agent memory
============================================

Semantic retrieval, conflict detection, temporal decay,
multi-agent sharing, and SwarmJudge integration.

    from swarmkeeper import SwarmKeeper

    keeper = SwarmKeeper(agent_id="my-agent")
    keeper.remember("Project deadline is March 15", importance=0.9)
    keeper.remember("Budget is $50,000", importance=0.8, tags=["budget"])

    results = keeper.recall("When is the deadline?")
    context = keeper.build_context("What's the project status?", token_budget=2000)

Built by Swarm & Bee — https://swarmandbee.com
"""

__version__ = "0.1.0"

from .memory import SwarmKeeper
from .types import (
    Conflict,
    ConflictType,
    Memory,
    MemoryStats,
    MemoryTier,
    RetrievalResult,
)
from .embeddings import (
    BaseEmbedder,
    NumpyEmbedder,
    LocalEmbedder,
    OpenAIEmbedder,
    cosine_similarity,
)
from .tokenizer import count_tokens, truncate_to_tokens, has_tiktoken
from .storage import BaseStore, SQLiteStore
from .judge import evaluate_retrieval, MemoryEvalResult

__all__ = [
    # Core
    "SwarmKeeper",
    # Types
    "Memory",
    "MemoryTier",
    "MemoryStats",
    "RetrievalResult",
    "Conflict",
    "ConflictType",
    # Embeddings
    "BaseEmbedder",
    "NumpyEmbedder",
    "LocalEmbedder",
    "OpenAIEmbedder",
    "cosine_similarity",
    # Storage
    "BaseStore",
    "SQLiteStore",
    # Tokenizer
    "count_tokens",
    "truncate_to_tokens",
    "has_tiktoken",
    # Judge
    "evaluate_retrieval",
    "MemoryEvalResult",
]
