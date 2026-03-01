"""Tests for SQLite storage backend."""

import pytest

from swarmkeeper import Memory, MemoryTier, SQLiteStore
from swarmkeeper.types import Conflict, ConflictType


@pytest.fixture
def store(tmp_path):
    return SQLiteStore(tmp_path / "test.db")


@pytest.fixture
def sample_memory():
    return Memory(
        content="Test memory content",
        tier=MemoryTier.SEMANTIC,
        importance=0.8,
        agent_id="test-agent",
        tags=["test", "sample"],
        source="unit-test",
    )


class TestSQLiteStore:
    def test_save_and_load(self, store, sample_memory):
        store.save_memory(sample_memory)
        loaded = store.load_memory(sample_memory.memory_id)
        assert loaded is not None
        assert loaded.content == sample_memory.content
        assert loaded.importance == sample_memory.importance
        assert loaded.tier == MemoryTier.SEMANTIC

    def test_load_nonexistent(self, store):
        assert store.load_memory("nonexistent") is None

    def test_load_all(self, store):
        for i in range(5):
            mem = Memory(
                content=f"Memory {i}",
                tier=MemoryTier.SEMANTIC,
                agent_id="test-agent",
            )
            store.save_memory(mem)

        all_mems = store.load_all("test-agent")
        assert len(all_mems) == 5

    def test_load_all_excludes_superseded(self, store):
        mem1 = Memory(content="Old", tier=MemoryTier.SEMANTIC, agent_id="test-agent")
        mem2 = Memory(content="New", tier=MemoryTier.SEMANTIC, agent_id="test-agent")
        mem1.superseded_by = mem2.memory_id
        store.save_memory(mem1)
        store.save_memory(mem2)

        all_mems = store.load_all("test-agent")
        assert len(all_mems) == 1
        assert all_mems[0].content == "New"

    def test_agent_isolation(self, store):
        mem_a = Memory(content="Agent A memory", tier=MemoryTier.SEMANTIC, agent_id="agent-a")
        mem_b = Memory(content="Agent B memory", tier=MemoryTier.SEMANTIC, agent_id="agent-b")
        store.save_memory(mem_a)
        store.save_memory(mem_b)

        assert len(store.load_all("agent-a")) == 1
        assert len(store.load_all("agent-b")) == 1

    def test_delete(self, store, sample_memory):
        store.save_memory(sample_memory)
        assert store.delete_memory(sample_memory.memory_id)
        assert store.load_memory(sample_memory.memory_id) is None

    def test_delete_nonexistent(self, store):
        assert not store.delete_memory("nonexistent")

    def test_update(self, store, sample_memory):
        store.save_memory(sample_memory)
        sample_memory.importance = 1.0
        store.update_memory(sample_memory)
        loaded = store.load_memory(sample_memory.memory_id)
        assert loaded.importance == 1.0

    def test_search_by_tag(self, store):
        mem1 = Memory(
            content="Tagged", tier=MemoryTier.SEMANTIC, agent_id="test-agent", tags=["important"]
        )
        mem2 = Memory(
            content="Not tagged", tier=MemoryTier.SEMANTIC, agent_id="test-agent", tags=["other"]
        )
        store.save_memory(mem1)
        store.save_memory(mem2)

        results = store.search_by_tag("test-agent", "important")
        assert len(results) == 1
        assert results[0].content == "Tagged"

    def test_count(self, store):
        for i in range(3):
            store.save_memory(
                Memory(content=f"Mem {i}", tier=MemoryTier.SEMANTIC, agent_id="test-agent")
            )
        assert store.count("test-agent") == 3

    def test_clear(self, store):
        for i in range(3):
            store.save_memory(
                Memory(content=f"Mem {i}", tier=MemoryTier.SEMANTIC, agent_id="test-agent")
            )
        cleared = store.clear("test-agent")
        assert cleared == 3
        assert store.count("test-agent") == 0

    def test_find_by_fingerprint(self, store, sample_memory):
        store.save_memory(sample_memory)
        found = store.find_by_fingerprint("test-agent", sample_memory.fingerprint)
        assert found is not None
        assert found.memory_id == sample_memory.memory_id

    def test_embedding_roundtrip(self, store):
        mem = Memory(
            content="With embedding",
            tier=MemoryTier.SEMANTIC,
            agent_id="test-agent",
            embedding=[0.1, 0.2, 0.3, 0.4],
        )
        store.save_memory(mem)
        loaded = store.load_memory(mem.memory_id)
        assert loaded.embedding == [0.1, 0.2, 0.3, 0.4]

    def test_conflict_roundtrip(self, store, sample_memory):
        store.save_memory(sample_memory)
        mem2 = Memory(content="Conflicting", tier=MemoryTier.SEMANTIC, agent_id="test-agent")
        store.save_memory(mem2)

        conflict = Conflict(
            memory_a_id=sample_memory.memory_id,
            memory_b_id=mem2.memory_id,
            conflict_type=ConflictType.CONTRADICTION,
            confidence=0.9,
            explanation="Test conflict",
        )
        store.save_conflict(conflict)

        conflicts = store.load_conflicts("test-agent")
        assert len(conflicts) == 1
        assert conflicts[0].confidence == 0.9
