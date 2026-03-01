"""
SwarmKeeper Memory Types
========================

Three memory tiers modeled on cognitive science:

  Semantic  — Facts, knowledge, stable beliefs (long-term)
  Episodic  — Conversation turns, events, experiences (medium-term)
  Procedural — Learned skills, tool-use patterns, workflows (long-term)

Each memory has an embedding vector for semantic retrieval,
importance score, timestamps, and provenance tracking.
"""

from __future__ import annotations

import hashlib
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional


class MemoryTier(str, Enum):
    SEMANTIC = "semantic"
    EPISODIC = "episodic"
    PROCEDURAL = "procedural"


class ConflictType(str, Enum):
    CONTRADICTION = "contradiction"
    SUPERSEDED = "superseded"
    AMBIGUOUS = "ambiguous"


@dataclass
class Memory:
    """A single memory unit with embedding, importance, and metadata."""

    content: str
    tier: MemoryTier
    importance: float = 0.5  # 0.0 to 1.0 — auto-scored or manual
    embedding: Optional[list[float]] = None
    tags: list[str] = field(default_factory=list)
    source: str = ""  # provenance: "user", "agent:name", "tool:name", "inferred"
    agent_id: str = ""
    memory_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    created_at: float = field(default_factory=time.time)
    accessed_at: float = field(default_factory=time.time)
    access_count: int = 0
    decay_rate: float = 0.01  # per-hour decay multiplier
    superseded_by: Optional[str] = None  # memory_id of replacement
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def fingerprint(self) -> str:
        return hashlib.md5(self.content.encode()).hexdigest()[:12]

    @property
    def age_hours(self) -> float:
        return (time.time() - self.created_at) / 3600

    @property
    def effective_importance(self) -> float:
        """Importance decayed by time since last access."""
        hours_since_access = (time.time() - self.accessed_at) / 3600
        decay = max(0.0, 1.0 - self.decay_rate * hours_since_access)
        recency_boost = min(0.2, self.access_count * 0.02)
        return min(1.0, self.importance * decay + recency_boost)

    def touch(self) -> None:
        """Record an access."""
        self.accessed_at = time.time()
        self.access_count += 1

    def to_dict(self) -> dict:
        return {
            "memory_id": self.memory_id,
            "content": self.content,
            "tier": self.tier.value,
            "importance": self.importance,
            "embedding": self.embedding,
            "tags": self.tags,
            "source": self.source,
            "agent_id": self.agent_id,
            "created_at": self.created_at,
            "accessed_at": self.accessed_at,
            "access_count": self.access_count,
            "decay_rate": self.decay_rate,
            "superseded_by": self.superseded_by,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, d: dict) -> Memory:
        d = dict(d)
        d["tier"] = MemoryTier(d["tier"])
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


@dataclass
class Conflict:
    """A detected conflict between two memories."""

    memory_a_id: str
    memory_b_id: str
    conflict_type: ConflictType
    confidence: float  # 0.0 to 1.0
    explanation: str = ""
    resolved: bool = False
    resolution: str = ""  # "keep_a", "keep_b", "merge", "keep_both"


@dataclass
class RetrievalResult:
    """A memory returned by semantic search with scoring breakdown."""

    memory: Memory
    relevance_score: float  # cosine similarity to query
    importance_score: float  # effective importance after decay
    combined_score: float  # weighted final score
    rank: int = 0


@dataclass
class MemoryStats:
    """Statistics about an agent's memory state."""

    total_memories: int = 0
    by_tier: dict[str, int] = field(default_factory=dict)
    avg_importance: float = 0.0
    avg_age_hours: float = 0.0
    conflicts_detected: int = 0
    conflicts_resolved: int = 0
    total_tokens: int = 0
    embeddings_cached: int = 0
