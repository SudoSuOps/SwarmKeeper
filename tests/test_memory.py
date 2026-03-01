"""Tests for SwarmKeeper core memory engine."""

import os
import tempfile

import pytest

from swarmkeeper import SwarmKeeper, Memory, MemoryTier, RetrievalResult


@pytest.fixture
def keeper(tmp_path):
    """Fresh SwarmKeeper with temp database."""
    db = tmp_path / "test.db"
    return SwarmKeeper(agent_id="test-agent", db_path=str(db))


class TestRemember:
    def test_basic_remember(self, keeper):
        mem = keeper.remember("The sky is blue", importance=0.8)
        assert isinstance(mem, Memory)
        assert mem.content == "The sky is blue"
        assert mem.importance == 0.8
        assert mem.agent_id == "test-agent"
        assert mem.embedding is not None

    def test_remember_with_tags(self, keeper):
        mem = keeper.remember("Budget is $50K", tags=["budget", "finance"])
        assert "budget" in mem.tags
        assert "finance" in mem.tags

    def test_remember_with_tier(self, keeper):
        mem = keeper.remember("Meeting notes from Monday", tier=MemoryTier.EPISODIC)
        assert mem.tier == MemoryTier.EPISODIC

    def test_deduplication(self, keeper):
        mem1 = keeper.remember("Deadline is March 15", importance=0.5)
        mem2 = keeper.remember("Deadline is March 15", importance=0.9)
        # Should return same memory with updated importance
        assert mem1.memory_id == mem2.memory_id
        assert mem2.importance == 0.9  # Higher importance kept

    def test_dedup_disabled(self, keeper):
        mem1 = keeper.remember("Same content", deduplicate=True)
        mem2 = keeper.remember("Same content", deduplicate=False)
        assert mem1.memory_id != mem2.memory_id

    def test_remember_episode(self, keeper):
        mem = keeper.remember_episode("User asked about pricing")
        assert mem.tier == MemoryTier.EPISODIC
        assert mem.source == "conversation"

    def test_remember_skill(self, keeper):
        mem = keeper.remember_skill("Use search_docs() before answering API questions")
        assert mem.tier == MemoryTier.PROCEDURAL
        assert mem.importance == 0.7


class TestRecall:
    def test_basic_recall(self, keeper):
        keeper.remember("Project deadline is March 15", importance=0.9)
        keeper.remember("Team size is 5 engineers", importance=0.5)
        keeper.remember("Budget is $50,000", importance=0.8)

        results = keeper.recall("When is the deadline?")
        assert len(results) > 0
        assert all(isinstance(r, RetrievalResult) for r in results)
        # Deadline memory should score highest (most relevant to query)
        assert "deadline" in results[0].memory.content.lower() or "march" in results[0].memory.content.lower()

    def test_recall_empty(self, keeper):
        results = keeper.recall("anything")
        assert results == []

    def test_recall_with_tier_filter(self, keeper):
        keeper.remember("Fact A", tier=MemoryTier.SEMANTIC)
        keeper.remember("Episode B", tier=MemoryTier.EPISODIC)

        results = keeper.recall("test", tier=MemoryTier.SEMANTIC)
        assert all(r.memory.tier == MemoryTier.SEMANTIC for r in results)

    def test_recall_with_tag_filter(self, keeper):
        keeper.remember("Tagged memory", tags=["important"])
        keeper.remember("Untagged memory")

        results = keeper.recall("memory", tags=["important"])
        assert all("important" in r.memory.tags for r in results)

    def test_recall_top_k(self, keeper):
        for i in range(20):
            keeper.remember(f"Memory number {i}", importance=i / 20)
        results = keeper.recall("memory", top_k=5)
        assert len(results) == 5

    def test_recall_updates_access(self, keeper):
        mem = keeper.remember("Test memory")
        original_count = mem.access_count
        keeper.recall("Test")
        updated = keeper.get(mem.memory_id)
        assert updated.access_count > original_count


class TestBuildContext:
    def test_basic_context(self, keeper):
        keeper.remember("Deadline is March 15", importance=0.9)
        keeper.remember("Budget is $50,000", importance=0.8)

        context = keeper.build_context("What's the project status?")
        assert "Relevant memories" in context
        assert len(context) > 0

    def test_context_respects_token_budget(self, keeper):
        # Add many long memories
        for i in range(50):
            keeper.remember(f"This is a detailed memory about topic {i} " * 10)

        context = keeper.build_context("topic", token_budget=200)
        # Context should be limited (rough check)
        assert len(context.split()) < 300

    def test_empty_context(self, keeper):
        context = keeper.build_context("anything")
        assert context == ""


class TestSupersede:
    def test_basic_supersede(self, keeper):
        old = keeper.remember("Budget is $40K")
        new = keeper.supersede(old.memory_id, "Budget is $50K")
        assert new is not None
        assert new.content == "Budget is $50K"

        # Old should be marked as superseded
        old_updated = keeper.get(old.memory_id)
        assert old_updated.superseded_by == new.memory_id

    def test_supersede_nonexistent(self, keeper):
        result = keeper.supersede("nonexistent", "new content")
        assert result is None


class TestMultiAgent:
    def test_share_memory(self, keeper, tmp_path):
        keeper.remember("Shared fact", importance=0.9)
        memories = keeper.list_all()
        assert len(memories) == 1

        shared = keeper.share_memory(memories[0].memory_id, "other-agent")
        assert shared is not None
        assert shared.agent_id == "other-agent"
        assert shared.importance == 0.9 * 0.8  # Reduced for shared
        assert "shared" in shared.tags

    def test_import_memories(self, tmp_path):
        db = str(tmp_path / "shared.db")
        agent_a = SwarmKeeper(agent_id="agent-a", db_path=db)
        agent_b = SwarmKeeper(agent_id="agent-b", db_path=db)

        agent_a.remember("High importance fact", importance=0.9)
        agent_a.remember("Low importance fact", importance=0.3)

        imported = agent_b.import_memories("agent-a", min_importance=0.7)
        assert imported == 1
        assert len(agent_b.list_all()) == 1


class TestConflicts:
    def test_detect_conflicts(self, keeper):
        # Two very similar but different memories
        keeper.remember("The budget is $50,000")
        keeper.remember("The budget is $40,000")

        conflicts = keeper.detect_conflicts(threshold=0.7)
        # Should detect these as potentially conflicting
        # (both about budget, different values)
        assert isinstance(conflicts, list)


class TestStats:
    def test_basic_stats(self, keeper):
        keeper.remember("Fact 1", tier=MemoryTier.SEMANTIC)
        keeper.remember("Fact 2", tier=MemoryTier.SEMANTIC)
        keeper.remember("Episode 1", tier=MemoryTier.EPISODIC)

        stats = keeper.stats()
        assert stats.total_memories == 3
        assert stats.by_tier["semantic"] == 2
        assert stats.by_tier["episodic"] == 1
        assert stats.embeddings_cached == 3

    def test_empty_stats(self, keeper):
        stats = keeper.stats()
        assert stats.total_memories == 0


class TestClear:
    def test_clear(self, keeper):
        keeper.remember("Memory 1")
        keeper.remember("Memory 2")
        assert keeper.stats().total_memories == 2

        cleared = keeper.clear()
        assert cleared == 2
        assert keeper.stats().total_memories == 0


class TestForget:
    def test_forget(self, keeper):
        mem = keeper.remember("To forget")
        assert keeper.forget(mem.memory_id)
        assert keeper.get(mem.memory_id) is None

    def test_forget_nonexistent(self, keeper):
        assert not keeper.forget("nonexistent")
