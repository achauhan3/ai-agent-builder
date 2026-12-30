"""Base interface and scratch-loop adapter for swappable agent engines.

Defining a small ``AgentEngine`` abstract base class lets the server, CLI, and
evaluation harness swap between our from-scratch ReAct loop, the 3-stage
multi-agent orchestrator, and framework-backed engines (LangGraph, PydanticAI)
without changing any streaming or UI code.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from typing import Any

from src.agent.events import AgentEvent
from src.agent.loop import ResearchAgent
from src.config import Settings
from src.llm.provider import LLMProvider
from src.memory.conversation import BaseMemory


class AgentEngine(ABC):
    """Abstract contract implemented by every agent execution engine."""

    name: str
    description: str = ""

    @abstractmethod
    async def run(
        self,
        user_message: str,
        memory: BaseMemory | None = None,
        model: str | None = None,
    ) -> AsyncIterator[AgentEvent]:
        """Run the engine on ``user_message`` and yield :class:`AgentEvent` items."""
        # Yielding makes type checkers recognize this as an async generator.
        raise NotImplementedError
        yield  # pragma: no cover


class ScratchEngine(AgentEngine):
    """Thin :class:`AgentEngine` adapter wrapping :class:`ResearchAgent`."""

    name = "scratch"
    description = "From-scratch ReAct tool-calling loop with streaming events and step guardrails."

    def __init__(
        self,
        provider: LLMProvider,
        registry: Any,
        settings: Settings | None = None,
        system_prompt: str | None = None,
    ) -> None:
        self.provider = provider
        self.registry = registry
        self.settings = settings
        self._agent = ResearchAgent(
            provider=provider,
            registry=registry,
            settings=settings,
            system_prompt=system_prompt,
        )

    async def run(
        self,
        user_message: str,
        memory: BaseMemory | None = None,
        model: str | None = None,
    ) -> AsyncIterator[AgentEvent]:
        """Delegate execution directly to the from-scratch :class:`ResearchAgent`."""
        async for event in self._agent.run(
            user_message=user_message,
            memory=memory,
            model=model,
        ):
            yield event
