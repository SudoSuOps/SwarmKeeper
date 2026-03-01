"""
SwarmKeeper Memory Engine
=========================

The core. Handles:
  - Memory storage with automatic embedding
  - Semantic retrieval (cosine similarity + importance weighting)
  - Deduplication via content fingerprinting
  - Conflict detection between contradictory memories
  - Context building with real token budgets
  - Multi-agent shared memory pools
"""

from __future__ import annotations

import time
from typing import Optional

from .embeddings import BaseEmbedder, NumpyEmbedder, cosine_similarity
from .storage import BaseStore, SQLiteStore
from .tokenizer import count_tokens, truncate_to_tokens
from .types import (
    Conflict,
    ConflictType,
    Memory,
    MemoryStats,
    MemoryTier,
    RetrievalResult,
)


class SwarmKeeper:
    """
    Production-grade agent memory engine.

    Usage:
        keeper = SwarmKeeper(agent_id="my-agent")
        keeper.remember("The project deadline is March 15", importance=0.9, tags=["deadline"])
        keeper.remember("Budget is $50,000", importance=0.8, tags=["budget"])

        results = keeper.recall("When is the deadline?", top_k=5)
        context = keeper.build_context("What's the project status?", token_budget=2000)
    """

    def __init__(
        self,
        agent_id: str = "default",
        store: Optional[BaseStore] = None,
        embedder: Optional[BaseEmbedder] = None,
        db_path: str = "swarmkeeper.db",
        relevance_weight: float = 0.6,
        importance_weight: float = 0.4,
    ):
        self.agent_id = agent_id
        self.store = store or SQLiteStore(db_path)
        self.embedder = embedder or NumpyEmbedder()
        self.relevance_weight = relevance_weight
        self.importance_weight = importance_weight
        self._embedding_cache: dict[str, list[float]] = {}

    # ─── Write Operations ─────────────────────────────────────────

    def remember(
        self,
        content: str,
        tier: MemoryTier = MemoryTier.SEMANTIC,
        importance: float = 0.5,
        tags: Optional[list[str]] = None,
        source: str = "user",
        metadata: Optional[dict] = None,
        deduplicate: bool = True,
        decay_rate: float = 0.01,
    ) -> Memory:
        """
        Store a memory. Auto-embeds, deduplicates, and persists.

        Returns the Memory object (new or existing if deduplicated).
        """
        memory = Memory(
            content=content,
            tier=tier,
            importance=importance,
            tags=tags or [],
            source=source,
            agent_id=self.agent_id,
            metadata=metadata or {},
            decay_rate=decay_rate,
        )

        # Deduplicate by content fingerprint
        if deduplicate:
            existing = self.store.find_by_fingerprint(self.agent_id, memory.fingerprint)
            if existing is not None:
                # Update importance if new is higher, touch access time
                if importance > existing.importance:
                    existing.importance = importance
                existing.touch()
                self.store.update_memory(existing)
                return existing

        # Embed
        memory.embedding = self._embed(content)

        # Persist
        self.store.save_memory(memory)
        return memory

    def remember_episode(
        self,
        content: str,
        importance: float = 0.4,
        source: str = "conversation",
        tags: Optional[list[str]] = None,
    ) -> Memory:
        """Shorthand for episodic memories (conversations, events)."""
        return self.remember(
            content=content,
            tier=MemoryTier.EPISODIC,
            importance=importance,
            source=source,
            tags=tags,
            decay_rate=0.05,  # Episodes decay faster
        )

    def remember_skill(
        self,
        content: str,
        importance: float = 0.7,
        source: str = "learned",
        tags: Optional[list[str]] = None,
    ) -> Memory:
        """Shorthand for procedural memories (skills, patterns)."""
        return self.remember(
            content=content,
            tier=MemoryTier.PROCEDURAL,
            importance=importance,
            source=source,
            tags=tags,
            decay_rate=0.001,  # Skills persist longer
        )

    def forget(self, memory_id: str) -> bool:
        """Delete a memory by ID."""
        return self.store.delete_memory(memory_id)

    def supersede(self, old_id: str, new_content: str, **kwargs) -> Optional[Memory]:
        """Replace a memory with updated content. Marks old as superseded."""
        old = self.store.load_memory(old_id)
        if old is None:
            return None
        new_mem = self.remember(content=new_content, deduplicate=False, **kwargs)
        old.superseded_by = new_mem.memory_id
        self.store.update_memory(old)
        return new_mem

    # ─── Read Operations ──────────────────────────────────────────

    def recall(
        self,
        query: str,
        top_k: int = 10,
        tier: Optional[MemoryTier] = None,
        min_importance: float = 0.0,
        tags: Optional[list[str]] = None,
    ) -> list[RetrievalResult]:
        """
        Semantic recall: find memories most relevant to a query.

        Scores = relevance_weight × cosine_sim + importance_weight × effective_importance
        """
        query_embedding = self._embed(query)
        all_memories = self.store.load_all(self.agent_id)

        # Filter
        candidates = []
        for mem in all_memories:
            if tier and mem.tier != tier:
                continue
            if mem.effective_importance < min_importance:
                continue
            if tags and not any(t in mem.tags for t in tags):
                continue
            if mem.embedding is None:
                continue
            candidates.append(mem)

        # Score
        results = []
        for mem in candidates:
            rel_score = cosine_similarity(query_embedding, mem.embedding)
            imp_score = mem.effective_importance
            combined = self.relevance_weight * rel_score + self.importance_weight * imp_score

            results.append(
                RetrievalResult(
                    memory=mem,
                    relevance_score=rel_score,
                    importance_score=imp_score,
                    combined_score=combined,
                )
            )

        # Sort by combined score
        results.sort(key=lambda r: r.combined_score, reverse=True)

        # Touch accessed memories
        for i, r in enumerate(results[:top_k]):
            r.rank = i + 1
            r.memory.touch()
            self.store.update_memory(r.memory)

        return results[:top_k]

    def build_context(
        self,
        query: str,
        token_budget: int = 2000,
        top_k: int = 20,
        include_metadata: bool = False,
    ) -> str:
        """
        Build a context prompt from relevant memories within a token budget.

        Unlike AgentKeeper's greedy knapsack, this uses semantic relevance
        to select the RIGHT memories, not just the shortest ones.
        """
        results = self.recall(query, top_k=top_k)
        if not results:
            return ""

        # Build context lines, respecting token budget
        lines = []
        tokens_used = 0
        header = "Relevant memories from previous sessions:\n"
        tokens_used += count_tokens(header)

        for r in results:
            tier_label = r.memory.tier.value.upper()
            imp_label = f"[importance:{r.memory.importance:.1f}]"
            tag_str = f" #{','.join(r.memory.tags)}" if r.memory.tags else ""

            if include_metadata:
                line = f"- [{tier_label}] {imp_label}{tag_str} {r.memory.content}"
            else:
                line = f"- {r.memory.content}"

            line_tokens = count_tokens(line)
            if tokens_used + line_tokens > token_budget:
                # Try to fit a truncated version
                remaining = token_budget - tokens_used - 10
                if remaining > 20:
                    truncated = truncate_to_tokens(r.memory.content, remaining)
                    line = f"- {truncated}"
                    lines.append(line)
                break

            lines.append(line)
            tokens_used += line_tokens

        if not lines:
            return ""

        return header + "\n".join(lines)

    def get(self, memory_id: str) -> Optional[Memory]:
        """Get a specific memory by ID."""
        return self.store.load_memory(memory_id)

    def list_all(self, tier: Optional[MemoryTier] = None) -> list[Memory]:
        """List all active memories, optionally filtered by tier."""
        memories = self.store.load_all(self.agent_id)
        if tier:
            memories = [m for m in memories if m.tier == tier]
        return memories

    def search_tags(self, tag: str) -> list[Memory]:
        """Find memories by tag."""
        return self.store.search_by_tag(self.agent_id, tag)

    # ─── Conflict Detection ───────────────────────────────────────

    def detect_conflicts(self, threshold: float = 0.85) -> list[Conflict]:
        """
        Detect potential contradictions between memories.

        Finds memory pairs with high semantic similarity but different content,
        which may indicate contradictory information.
        """
        memories = self.store.load_all(self.agent_id)
        semantic = [m for m in memories if m.tier == MemoryTier.SEMANTIC and m.embedding]
        conflicts = []

        for i in range(len(semantic)):
            for j in range(i + 1, len(semantic)):
                a, b = semantic[i], semantic[j]
                sim = cosine_similarity(a.embedding, b.embedding)

                # High similarity + different content = potential conflict
                if sim >= threshold and a.fingerprint != b.fingerprint:
                    conflict = Conflict(
                        memory_a_id=a.memory_id,
                        memory_b_id=b.memory_id,
                        conflict_type=ConflictType.AMBIGUOUS,
                        confidence=sim,
                        explanation=(
                            f"High semantic similarity ({sim:.2f}) between different memories: "
                            f"'{a.content[:80]}...' vs '{b.content[:80]}...'"
                        ),
                    )
                    conflicts.append(conflict)
                    self.store.save_conflict(conflict)

        return conflicts

    # ─── Multi-Agent ──────────────────────────────────────────────

    def share_memory(self, memory_id: str, target_agent_id: str) -> Optional[Memory]:
        """Share a memory with another agent."""
        original = self.store.load_memory(memory_id)
        if original is None:
            return None

        shared = Memory(
            content=original.content,
            tier=original.tier,
            importance=original.importance * 0.8,  # Slightly lower importance for shared
            embedding=original.embedding,
            tags=original.tags + ["shared"],
            source=f"agent:{self.agent_id}",
            agent_id=target_agent_id,
            metadata={**original.metadata, "shared_from": self.agent_id},
        )
        self.store.save_memory(shared)
        return shared

    def import_memories(self, source_agent_id: str, min_importance: float = 0.7) -> int:
        """Import high-importance memories from another agent."""
        source_memories = self.store.load_all(source_agent_id)
        imported = 0
        for mem in source_memories:
            if mem.importance >= min_importance:
                self.remember(
                    content=mem.content,
                    tier=mem.tier,
                    importance=mem.importance * 0.8,
                    tags=mem.tags + ["imported"],
                    source=f"agent:{source_agent_id}",
                    metadata={**mem.metadata, "imported_from": source_agent_id},
                )
                imported += 1
        return imported

    # ─── Stats ────────────────────────────────────────────────────

    def stats(self) -> MemoryStats:
        """Get statistics about this agent's memory state."""
        memories = self.store.load_all(self.agent_id)
        conflicts = self.store.load_conflicts(self.agent_id)

        if not memories:
            return MemoryStats()

        by_tier = {}
        total_importance = 0.0
        total_age = 0.0
        total_tokens = 0
        embeddings_cached = 0

        for m in memories:
            tier_name = m.tier.value
            by_tier[tier_name] = by_tier.get(tier_name, 0) + 1
            total_importance += m.importance
            total_age += m.age_hours
            total_tokens += count_tokens(m.content)
            if m.embedding:
                embeddings_cached += 1

        return MemoryStats(
            total_memories=len(memories),
            by_tier=by_tier,
            avg_importance=total_importance / len(memories),
            avg_age_hours=total_age / len(memories),
            conflicts_detected=len(conflicts),
            conflicts_resolved=sum(1 for c in conflicts if c.resolved),
            total_tokens=total_tokens,
            embeddings_cached=embeddings_cached,
        )

    # ─── Clear ────────────────────────────────────────────────────

    def clear(self) -> int:
        """Delete all memories for this agent."""
        return self.store.clear(self.agent_id)

    # ─── Internal ─────────────────────────────────────────────────

    def _embed(self, text: str) -> list[float]:
        """Embed text with caching."""
        key = text[:200]  # Cache key on first 200 chars
        if key in self._embedding_cache:
            return self._embedding_cache[key]
        vec = self.embedder.embed_one(text)
        self._embedding_cache[key] = vec
        return vec
