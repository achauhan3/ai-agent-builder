"""Factory and metadata registry for selectable agent execution engines."""

from __future__ import annotations

import importlib.util
from typing import Any

from src.agent.multi_agent import MultiAgentOrchestrator
from src.config import Settings
from src.engines.base import AgentEngine, ScratchEngine
from src.engines.langgraph_engine import LangGraphEngine
from src.engines.pydantic_ai_engine import PydanticAIEngine
from src.llm.provider import LLMProvider

ENGINE_METADATA: list[dict[str, str]] = [
    {
        "id": "scratch",
        "label": "From-Scratch Loop",
        "description": (
            "Our handwritten ReAct tool-calling loop with streaming events and step caps."
        ),
    },
    {
        "id": "multi_agent",
        "label": "Multi-Agent (Planner → Researcher → Writer)",
        "description": "Three-stage pipeline assigning planning, tool research, and writing roles.",
    },
    {
        "id": "langgraph",
        "label": "LangGraph",
        "description": "StateGraph ReAct loop with explicit agent ↔ tools conditional edges.",
    },
    {
        "id": "pydantic_ai",
        "label": "PydanticAI",
        "description": "Typed Agent runtime connecting to an OpenAI-compatible LLM endpoint.",
    },
]

_OPTIONAL_PACKAGES: dict[str, str] = {
    "langgraph": "langgraph",
    "pydantic_ai": "pydantic_ai",
}


def list_available_engines() -> list[dict[str, Any]]:
    """Return engine metadata enriched with whether optional dependencies exist."""
    engines: list[dict[str, Any]] = []
    for meta in ENGINE_METADATA:
        pkg = _OPTIONAL_PACKAGES.get(meta["id"])
        available = True if pkg is None else importlib.util.find_spec(pkg) is not None
        engines.append({**meta, "available": available})
    return engines


def create_engine(
    engine_name: str,
    provider: LLMProvider,
    registry: Any,
    settings: Settings | None = None,
) -> AgentEngine:
    """Instantiate an :class:`AgentEngine` by name.

    Raises:
        ValueError: If ``engine_name`` is not one of the supported engine IDs.
    """
    if engine_name == "scratch":
        return ScratchEngine(provider=provider, registry=registry, settings=settings)
    if engine_name == "multi_agent":
        return MultiAgentOrchestrator(provider=provider, registry=registry, settings=settings)
    if engine_name == "langgraph":
        return LangGraphEngine(provider=provider, registry=registry, settings=settings)
    if engine_name == "pydantic_ai":
        return PydanticAIEngine(provider=provider, registry=registry, settings=settings)

    valid = ", ".join(meta["id"] for meta in ENGINE_METADATA)
    raise ValueError(f"Unknown engine: {engine_name!r}. Expected one of: {valid}")
