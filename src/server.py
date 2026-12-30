"""FastAPI server exposing the Research Agent API and static web UI.

Serves Server-Sent Events (SSE) for real-time agent reasoning traces, health
and model discovery endpoints, session reset, and static mounts for the web
workbench (``/``) and capstone learning portal (``/learn``).
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from src.agent.events import to_sse
from src.agent.loop import ResearchAgent
from src.config import Settings, get_settings
from src.llm.provider import LLMProvider
from src.memory.conversation import InMemoryConversation
from src.tools.registry import create_default_registry

BASE_DIR = Path(__file__).resolve().parent.parent
DOCS_DIR = BASE_DIR / "docs"
WEB_DIR = BASE_DIR / "web"

settings: Settings = get_settings()
provider = LLMProvider(
    base_url=settings.llm_base_url,
    api_key=settings.llm_api_key,
    default_model=settings.llm_model,
)
registry = create_default_registry(settings)
agent = ResearchAgent(provider=provider, registry=registry, settings=settings)
sessions: dict[str, InMemoryConversation] = {}


class ChatRequest(BaseModel):
    """Payload for ``POST /api/chat``."""

    message: str
    session_id: str = "default"
    model: str | None = None


def get_session(session_id: str) -> InMemoryConversation:
    """Return the conversation memory for ``session_id``, creating one if absent."""
    if session_id not in sessions:
        sessions[session_id] = InMemoryConversation()
    return sessions[session_id]


app = FastAPI(
    title="AI Agent Builder — Research Assistant",
    docs_url="/api/docs",
    redoc_url="/api/redoc",
)


@app.get("/api/health")
async def health() -> dict[str, Any]:
    """Report server status, LLM reachability, registered tools, and step limit."""
    return {
        "status": "ok",
        "llm": await provider.health_check(),
        "tools": registry.list_names(),
        "max_steps": settings.max_steps,
    }


@app.get("/api/models")
async def list_models() -> dict[str, Any]:
    """Discover available models from the configured OpenAI-compatible endpoint."""
    llm_health = await provider.health_check()
    return {
        "default_model": settings.llm_model,
        "base_url": settings.llm_base_url,
        "models": llm_health.get("models", []),
        "reachable": bool(llm_health.get("ok", False)),
        "error": llm_health.get("error"),
    }


@app.post("/api/chat")
async def chat(request: ChatRequest) -> StreamingResponse:
    """Stream agent reasoning steps and final answer as Server-Sent Events."""
    cleaned_message = request.message.strip()
    if not cleaned_message:
        raise HTTPException(status_code=400, detail="Message must not be empty.")

    session = get_session(request.session_id)

    async def event_stream() -> AsyncIterator[str]:
        async for event in agent.run(
            user_message=cleaned_message,
            memory=session,
            model=request.model,
        ):
            yield to_sse(event)

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/api/sessions/{session_id}/reset")
async def reset_session(session_id: str) -> dict[str, str]:
    """Clear conversation memory for the given session."""
    if session_id in sessions:
        sessions[session_id].clear()
    return {"status": "reset", "session_id": session_id}


# Mount static directories after API routes so /api/* always takes precedence.
if DOCS_DIR.is_dir():
    app.mount("/learn", StaticFiles(directory=DOCS_DIR, html=True), name="learn")
if WEB_DIR.is_dir():
    app.mount("/", StaticFiles(directory=WEB_DIR, html=True), name="web")
