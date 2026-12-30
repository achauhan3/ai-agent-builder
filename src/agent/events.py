"""Structured events emitted by the agent loop for streaming UIs and logs.

Because an agent may spend several seconds thinking, searching the web, and
fetching pages before producing a final answer, streaming typed events over
Server-Sent Events (SSE) lets a user watch every step unfold in real time.
"""

from __future__ import annotations

import time
from typing import Any, Literal

from pydantic import BaseModel, Field

EventType = Literal["thinking", "tool_call", "tool_result", "final_answer", "error", "done"]


class AgentEvent(BaseModel):
    """A single observable event produced during an agent run."""

    type: EventType
    step: int = 0
    timestamp: float = Field(default_factory=time.time)
    data: dict[str, Any] = Field(default_factory=dict)


def to_sse(event: AgentEvent) -> str:
    """Format an :class:`AgentEvent` as a Server-Sent Events (SSE) frame.

    Each frame carries the event name on an ``event:`` line, the serialized JSON
    payload on a ``data:`` line, and a trailing blank line to delimit the frame.
    """
    return f"event: {event.type}\ndata: {event.model_dump_json()}\n\n"
