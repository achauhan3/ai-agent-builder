"""Conversation memory abstractions for multi-turn agent state.

An LLM API is stateless: every request must include the relevant conversation
history. Defining a minimal ``BaseMemory`` interface separates *how* messages
are stored (in RAM, SQLite, Redis, etc.) from *how* the agent loop reasons over
them.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class BaseMemory(ABC):
    """Abstract interface for storing and retrieving chat messages."""

    @abstractmethod
    def add_message(self, role: str, content: str | None, **extra: Any) -> None:
        """Append a message with ``role``, ``content``, and optional metadata."""

    @abstractmethod
    def get_messages(self) -> list[dict[str, Any]]:
        """Return the ordered list of messages in OpenAI chat format."""

    @abstractmethod
    def clear(self) -> None:
        """Remove all stored messages."""


class InMemoryConversation(BaseMemory):
    """Simple sliding-window conversation memory stored in process memory.

    When ``max_messages`` is set, the oldest messages are dropped once the limit
    is exceeded so the conversation does not grow without bound.
    """

    def __init__(self, max_messages: int | None = 40) -> None:
        self.max_messages = max_messages
        self._messages: list[dict[str, Any]] = []

    def add_message(self, role: str, content: str | None, **extra: Any) -> None:
        """Record a new message and trim the oldest entries if over capacity."""
        message: dict[str, Any] = {"role": role, "content": content, **extra}
        self._messages.append(message)

        if self.max_messages is not None and len(self._messages) > self.max_messages:
            if self.max_messages <= 0:
                self._messages.clear()
            else:
                self._messages = self._messages[-self.max_messages :]

    def get_messages(self) -> list[dict[str, Any]]:
        """Return shallow copies of stored messages to prevent accidental mutation."""
        return [dict(msg) for msg in self._messages]

    def clear(self) -> None:
        """Erase the conversation history."""
        self._messages.clear()
