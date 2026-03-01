"""
SQLite Storage Backend
======================

Proper relational schema — not a JSON blob dump.
Thread-safe with WAL mode. Supports concurrent reads.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path
from typing import Optional

from ..types import Conflict, ConflictType, Memory, MemoryTier
from .base import BaseStore

SCHEMA = """
CREATE TABLE IF NOT EXISTS memories (
    memory_id     TEXT PRIMARY KEY,
    agent_id      TEXT NOT NULL,
    content       TEXT NOT NULL,
    tier          TEXT NOT NULL,
    importance    REAL NOT NULL DEFAULT 0.5,
    embedding     BLOB,
    tags          TEXT DEFAULT '[]',
    source        TEXT DEFAULT '',
    created_at    REAL NOT NULL,
    accessed_at   REAL NOT NULL,
    access_count  INTEGER DEFAULT 0,
    decay_rate    REAL DEFAULT 0.01,
    superseded_by TEXT,
    metadata      TEXT DEFAULT '{}',
    fingerprint   TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_memories_agent ON memories(agent_id);
CREATE INDEX IF NOT EXISTS idx_memories_tier ON memories(agent_id, tier);
CREATE INDEX IF NOT EXISTS idx_memories_importance ON memories(agent_id, importance DESC);
CREATE INDEX IF NOT EXISTS idx_memories_fingerprint ON memories(fingerprint);
CREATE INDEX IF NOT EXISTS idx_memories_created ON memories(agent_id, created_at DESC);

CREATE TABLE IF NOT EXISTS conflicts (
    conflict_id   INTEGER PRIMARY KEY AUTOINCREMENT,
    memory_a_id   TEXT NOT NULL,
    memory_b_id   TEXT NOT NULL,
    conflict_type TEXT NOT NULL,
    confidence    REAL NOT NULL,
    explanation   TEXT DEFAULT '',
    resolved      INTEGER DEFAULT 0,
    resolution    TEXT DEFAULT '',
    created_at    REAL NOT NULL DEFAULT (unixepoch('now')),
    FOREIGN KEY (memory_a_id) REFERENCES memories(memory_id),
    FOREIGN KEY (memory_b_id) REFERENCES memories(memory_id)
);

CREATE INDEX IF NOT EXISTS idx_conflicts_memories ON conflicts(memory_a_id, memory_b_id);
"""


class SQLiteStore(BaseStore):
    """Thread-safe SQLite storage with WAL mode."""

    def __init__(self, path: str | Path = "swarmkeeper.db"):
        self._path = str(path)
        self._local = threading.local()
        self._init_db()

    @property
    def _conn(self) -> sqlite3.Connection:
        if not hasattr(self._local, "conn") or self._local.conn is None:
            conn = sqlite3.connect(self._path, check_same_thread=False)
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute("PRAGMA foreign_keys=ON")
            conn.row_factory = sqlite3.Row
            self._local.conn = conn
        return self._local.conn

    def _init_db(self) -> None:
        self._conn.executescript(SCHEMA)
        self._conn.commit()

    def save_memory(self, memory: Memory) -> None:
        emb_blob = json.dumps(memory.embedding).encode() if memory.embedding else None
        self._conn.execute(
            """INSERT OR REPLACE INTO memories
            (memory_id, agent_id, content, tier, importance, embedding,
             tags, source, created_at, accessed_at, access_count,
             decay_rate, superseded_by, metadata, fingerprint)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                memory.memory_id,
                memory.agent_id,
                memory.content,
                memory.tier.value,
                memory.importance,
                emb_blob,
                json.dumps(memory.tags),
                memory.source,
                memory.created_at,
                memory.accessed_at,
                memory.access_count,
                memory.decay_rate,
                memory.superseded_by,
                json.dumps(memory.metadata),
                memory.fingerprint,
            ),
        )
        self._conn.commit()

    def load_memory(self, memory_id: str) -> Optional[Memory]:
        row = self._conn.execute(
            "SELECT * FROM memories WHERE memory_id = ?", (memory_id,)
        ).fetchone()
        if not row:
            return None
        return self._row_to_memory(row)

    def load_all(self, agent_id: str) -> list[Memory]:
        rows = self._conn.execute(
            "SELECT * FROM memories WHERE agent_id = ? AND superseded_by IS NULL ORDER BY importance DESC",
            (agent_id,),
        ).fetchall()
        return [self._row_to_memory(r) for r in rows]

    def delete_memory(self, memory_id: str) -> bool:
        cur = self._conn.execute("DELETE FROM memories WHERE memory_id = ?", (memory_id,))
        self._conn.commit()
        return cur.rowcount > 0

    def update_memory(self, memory: Memory) -> None:
        self.save_memory(memory)

    def search_by_tag(self, agent_id: str, tag: str) -> list[Memory]:
        rows = self._conn.execute(
            "SELECT * FROM memories WHERE agent_id = ? AND tags LIKE ?",
            (agent_id, f'%"{tag}"%'),
        ).fetchall()
        return [self._row_to_memory(r) for r in rows]

    def find_by_fingerprint(self, agent_id: str, fingerprint: str) -> Optional[Memory]:
        row = self._conn.execute(
            "SELECT * FROM memories WHERE agent_id = ? AND fingerprint = ?",
            (agent_id, fingerprint),
        ).fetchone()
        return self._row_to_memory(row) if row else None

    def save_conflict(self, conflict: Conflict) -> None:
        self._conn.execute(
            """INSERT INTO conflicts (memory_a_id, memory_b_id, conflict_type,
               confidence, explanation, resolved, resolution)
            VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (
                conflict.memory_a_id,
                conflict.memory_b_id,
                conflict.conflict_type.value,
                conflict.confidence,
                conflict.explanation,
                int(conflict.resolved),
                conflict.resolution,
            ),
        )
        self._conn.commit()

    def load_conflicts(self, agent_id: str) -> list[Conflict]:
        rows = self._conn.execute(
            """SELECT c.* FROM conflicts c
            JOIN memories m ON c.memory_a_id = m.memory_id
            WHERE m.agent_id = ? AND c.resolved = 0""",
            (agent_id,),
        ).fetchall()
        return [
            Conflict(
                memory_a_id=r["memory_a_id"],
                memory_b_id=r["memory_b_id"],
                conflict_type=ConflictType(r["conflict_type"]),
                confidence=r["confidence"],
                explanation=r["explanation"],
                resolved=bool(r["resolved"]),
                resolution=r["resolution"],
            )
            for r in rows
        ]

    def count(self, agent_id: str) -> int:
        row = self._conn.execute(
            "SELECT COUNT(*) as cnt FROM memories WHERE agent_id = ? AND superseded_by IS NULL",
            (agent_id,),
        ).fetchone()
        return row["cnt"]

    def clear(self, agent_id: str) -> int:
        cur = self._conn.execute("DELETE FROM memories WHERE agent_id = ?", (agent_id,))
        self._conn.commit()
        return cur.rowcount

    def _row_to_memory(self, row: sqlite3.Row) -> Memory:
        emb = json.loads(row["embedding"]) if row["embedding"] else None
        return Memory(
            memory_id=row["memory_id"],
            agent_id=row["agent_id"],
            content=row["content"],
            tier=MemoryTier(row["tier"]),
            importance=row["importance"],
            embedding=emb,
            tags=json.loads(row["tags"]),
            source=row["source"],
            created_at=row["created_at"],
            accessed_at=row["accessed_at"],
            access_count=row["access_count"],
            decay_rate=row["decay_rate"],
            superseded_by=row["superseded_by"],
            metadata=json.loads(row["metadata"]),
        )
