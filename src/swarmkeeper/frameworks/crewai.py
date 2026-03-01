"""
CrewAI Integration
==================

SwarmKeeper as a shared memory backend for CrewAI crews.

Usage:
    from swarmkeeper.frameworks.crewai import SwarmKeeperCrewMemory

    crew_memory = SwarmKeeperCrewMemory(crew_id="research-team")
    crew_memory.remember_for("researcher", "Found 3 papers on topic X", importance=0.8)
    crew_memory.share_between("researcher", "writer", min_importance=0.7)
"""

from __future__ import annotations

from typing import Optional

from ..memory import SwarmKeeper
from ..types import MemoryTier, RetrievalResult


class SwarmKeeperCrewMemory:
    """
    Multi-agent memory for CrewAI crews.

    Each agent in the crew gets its own SwarmKeeper instance,
    but they share a common database for cross-agent memory sharing.
    """

    def __init__(self, crew_id: str = "crew", db_path: str = "swarmkeeper.db"):
        self.crew_id = crew_id
        self.db_path = db_path
        self._agents: dict[str, SwarmKeeper] = {}

    def agent(self, agent_name: str) -> SwarmKeeper:
        """Get or create a SwarmKeeper for a specific agent."""
        agent_id = f"{self.crew_id}:{agent_name}"
        if agent_id not in self._agents:
            self._agents[agent_id] = SwarmKeeper(
                agent_id=agent_id, db_path=self.db_path
            )
        return self._agents[agent_id]

    def remember_for(
        self,
        agent_name: str,
        content: str,
        importance: float = 0.5,
        tags: Optional[list[str]] = None,
    ) -> None:
        """Store a memory for a specific agent."""
        self.agent(agent_name).remember(
            content=content,
            importance=importance,
            tags=tags,
            source=f"crew:{self.crew_id}",
        )

    def recall_for(
        self,
        agent_name: str,
        query: str,
        top_k: int = 10,
    ) -> list[RetrievalResult]:
        """Recall memories for a specific agent."""
        return self.agent(agent_name).recall(query, top_k=top_k)

    def share_between(
        self,
        from_agent: str,
        to_agent: str,
        min_importance: float = 0.7,
    ) -> int:
        """Share high-importance memories from one agent to another."""
        source = self.agent(from_agent)
        target_id = f"{self.crew_id}:{to_agent}"
        return source.import_memories(target_id, min_importance=min_importance)

    def broadcast(self, content: str, importance: float = 0.8) -> int:
        """Broadcast a memory to all agents in the crew."""
        count = 0
        for agent_id, keeper in self._agents.items():
            keeper.remember(
                content=content,
                importance=importance,
                source=f"crew:{self.crew_id}:broadcast",
                tags=["broadcast"],
            )
            count += 1
        return count

    def context_for(
        self,
        agent_name: str,
        query: str,
        token_budget: int = 2000,
    ) -> str:
        """Build context prompt for a specific agent's query."""
        return self.agent(agent_name).build_context(
            query=query, token_budget=token_budget
        )
