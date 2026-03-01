"""Abstract storage backend."""

from __future__ import annotations

from abc import ABC, abstractmethod

from ..types import Conflict, Memory


class BaseStore(ABC):
    """Storage backend interface for SwarmKeeper."""

    @abstractmethod
    def save_memory(self, memory: Memory) -> None: ...

    @abstractmethod
    def load_memory(self, memory_id: str) -> Memory | None: ...

    @abstractmethod
    def load_all(self, agent_id: str) -> list[Memory]: ...

    @abstractmethod
    def delete_memory(self, memory_id: str) -> bool: ...

    @abstractmethod
    def update_memory(self, memory: Memory) -> None: ...

    @abstractmethod
    def search_by_tag(self, agent_id: str, tag: str) -> list[Memory]: ...

    @abstractmethod
    def save_conflict(self, conflict: Conflict) -> None: ...

    @abstractmethod
    def load_conflicts(self, agent_id: str) -> list[Conflict]: ...

    @abstractmethod
    def count(self, agent_id: str) -> int: ...

    @abstractmethod
    def clear(self, agent_id: str) -> int: ...
