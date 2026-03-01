"""
LangChain Integration
=====================

SwarmKeeper as a LangChain memory backend.

Usage:
    from swarmkeeper.frameworks.langchain import SwarmKeeperMemory

    memory = SwarmKeeperMemory(agent_id="my-agent")
    chain = ConversationChain(llm=llm, memory=memory)
"""

from __future__ import annotations

from typing import Any, Optional

try:
    from langchain_core.memory import BaseMemory
except ImportError:
    # Stub for when langchain isn't installed
    class BaseMemory:  # type: ignore[no-redef]
        pass

from ..memory import SwarmKeeper
from ..types import MemoryTier


class SwarmKeeperMemory(BaseMemory):
    """LangChain-compatible memory backed by SwarmKeeper."""

    keeper: Any = None  # SwarmKeeper instance
    memory_key: str = "history"
    input_key: str = "input"
    output_key: str = "output"
    top_k: int = 10
    token_budget: int = 2000
    return_messages: bool = False

    def __init__(
        self,
        agent_id: str = "langchain",
        db_path: str = "swarmkeeper.db",
        top_k: int = 10,
        token_budget: int = 2000,
        **kwargs: Any,
    ):
        super().__init__(**kwargs)
        self.keeper = SwarmKeeper(agent_id=agent_id, db_path=db_path)
        self.top_k = top_k
        self.token_budget = token_budget

    @property
    def memory_variables(self) -> list[str]:
        return [self.memory_key]

    def load_memory_variables(self, inputs: dict[str, Any]) -> dict[str, str]:
        query = inputs.get(self.input_key, "")
        context = self.keeper.build_context(
            query=query,
            token_budget=self.token_budget,
            top_k=self.top_k,
        )
        return {self.memory_key: context}

    def save_context(self, inputs: dict[str, Any], outputs: dict[str, str]) -> None:
        user_input = inputs.get(self.input_key, "")
        ai_output = outputs.get(self.output_key, "")

        if user_input:
            self.keeper.remember_episode(
                content=f"User: {user_input}",
                source="langchain:user",
            )
        if ai_output:
            self.keeper.remember_episode(
                content=f"Assistant: {ai_output}",
                source="langchain:assistant",
            )

    def clear(self) -> None:
        self.keeper.clear()
