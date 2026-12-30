"""FastAPI server exposing the Research Agent API and static web UI.

Serves Server-Sent Events (SSE) for real-time agent reasoning traces, selectable
agent engines, persistent SQLite sessions and notes, local ChromaDB RAG document
management, trace observability endpoints, and static mounts for the web
workbench (``/``) and capstone learning portal (``/learn``).
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.agent.events import to_sse
from src.agent.loop import ResearchAgent
from src.config import Settings, get_settings
from src.engines.factory import create_engine, list_available_engines
from src.llm.provider import LLMProvider
from src.memory.conversation import BaseMemory, InMemoryConversation
from src.memory.sqlite_store import NotesStore, SQLiteMemory
from src.rag.ingestion import SUPPORTED_EXTENSIONS
from src.rag.vector_store import VectorRAGStore
from src.tools.registry import ToolRegistry, create_default_registry
from src.tracing.store import TraceStore

BASE_DIR = Path(__file__).resolve().parent.parent
DOCS_DIR = BASE_DIR / "docs"
WEB_DIR = BASE_DIR / "web"

settings: Settings = get_settings()
provider = LLMProvider(
    base_url=settings.llm_base_url,
    api_key=settings.llm_api_key,
    default_model=settings.llm_model,
    timeout=settings.llm_timeout_seconds,
    max_retries=settings.llm_max_retries,
)
notes_store = NotesStore(settings.sqlite_db_path)
trace_store = TraceStore(settings.sqlite_db_path)
rag_store: VectorRAGStore | None = None


def get_rag_store() -> VectorRAGStore:
    """Return the singleton ``VectorRAGStore``, creating it lazily on first use."""
    global rag_store
    if rag_store is None:
        rag_store = VectorRAGStore(
            persist_dir=settings.chroma_dir,
            embedding_model=settings.embedding_model,
            chunk_size=settings.rag_chunk_size,
            chunk_overlap=settings.rag_chunk_overlap,
        )
    return rag_store


def get_registry() -> ToolRegistry:
    """Build a tool registry configured with web, notes, and lazy RAG tools."""
    return create_default_registry(
        settings,
        notes_store=notes_store,
        rag_store=get_rag_store(),
    )


registry = get_registry()
agent = ResearchAgent(provider=provider, registry=registry, settings=settings)
_DEFAULT_AGENT = agent
sessions: dict[str, BaseMemory] = {}


class ChatRequest(BaseModel):
    """Payload for ``POST /api/chat``."""

    message: str
    session_id: str = "default"
    model: str | None = None
    engine: str | None = None


class NoteCreateRequest(BaseModel):
    """Payload for ``POST /api/notes``."""

    title: str
    content: str
    tags: list[str] = Field(default_factory=list)


def get_session(session_id: str) -> BaseMemory:
    """Return conversation memory for ``session_id``, creating one if absent."""
    if session_id not in sessions:
        if settings.memory_backend == "sqlite":
            sessions[session_id] = SQLiteMemory(
                db_path=settings.sqlite_db_path,
                session_id=session_id,
            )
        else:
            sessions[session_id] = InMemoryConversation()
    return sessions[session_id]


app = FastAPI(
    title="AI Agent Builder — Research Assistant",
    docs_url="/api/docs",
    redoc_url="/api/redoc",
)


@app.get("/api/health")
async def health() -> dict[str, Any]:
    """Report server status, LLM reachability, registered tools, and v2 config."""
    return {
        "status": "ok",
        "llm": await provider.health_check(),
        "tools": registry.list_names(),
        "max_steps": settings.max_steps,
        "engine": settings.agent_engine,
        "memory_backend": settings.memory_backend,
        "tracing": settings.enable_tracing,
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


@app.get("/api/engines")
async def list_engines() -> dict[str, Any]:
    """Return the default engine and metadata for all supported agent engines."""
    return {
        "default_engine": settings.agent_engine,
        "engines": list_available_engines(),
    }


@app.post("/api/chat")
async def chat(request: ChatRequest) -> StreamingResponse:
    """Stream agent reasoning steps and final answer as Server-Sent Events."""
    cleaned_message = request.message.strip()
    if not cleaned_message:
        raise HTTPException(status_code=400, detail="Message must not be empty.")

    active_engine = request.engine or settings.agent_engine
    session = get_session(request.session_id)
    active_model = request.model or settings.llm_model

    if active_engine == "scratch" and agent is not _DEFAULT_AGENT:
        # Preserve backward compatibility with v1 tests that monkeypatch server.agent.
        raw_stream = agent.run(
            user_message=cleaned_message,
            memory=session,
            model=request.model,
        )
    else:
        try:
            runner = create_engine(active_engine, provider, registry, settings)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        raw_stream = runner.run(
            user_message=cleaned_message,
            memory=session,
            model=request.model,
        )

    event_source = (
        trace_store.trace_stream(
            raw_stream,
            session_id=request.session_id,
            engine=active_engine,
            model=active_model,
            prompt=cleaned_message,
        )
        if settings.enable_tracing
        else raw_stream
    )

    async def event_stream() -> AsyncIterator[str]:
        async for event in event_source:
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
    if settings.memory_backend == "sqlite":
        SQLiteMemory(db_path=settings.sqlite_db_path, session_id=session_id).clear()
    return {"status": "reset", "session_id": session_id}


# ---------- v2: Sessions API ----------


@app.get("/api/sessions")
async def list_sessions() -> dict[str, Any]:
    """List persistent SQLite chat sessions ordered by most recently updated."""
    return {"sessions": SQLiteMemory.list_sessions(settings.sqlite_db_path)}


@app.get("/api/sessions/{session_id}/messages")
async def get_session_messages(session_id: str) -> dict[str, Any]:
    """Return ordered message history for ``session_id``."""
    return {
        "session_id": session_id,
        "messages": get_session(session_id).get_messages(),
    }


@app.delete("/api/sessions/{session_id}")
async def delete_session(session_id: str) -> dict[str, Any]:
    """Delete a session from cache and SQLite persistence."""
    existed_in_cache = sessions.pop(session_id, None) is not None
    deleted_in_db = SQLiteMemory.delete_session(session_id, settings.sqlite_db_path)
    return {
        "status": "deleted" if (existed_in_cache or deleted_in_db) else "not_found",
        "session_id": session_id,
        "deleted": bool(existed_in_cache or deleted_in_db),
    }


# ---------- v2: Notes API ----------


@app.get("/api/notes")
async def list_notes(q: str | None = Query(default=None)) -> dict[str, Any]:
    """List saved research notes, optionally filtered by substring query ``q``."""
    if q is not None and q.strip():
        notes = notes_store.search_notes(q.strip())
    else:
        notes = notes_store.list_notes()
    return {"notes": notes}


@app.post("/api/notes", status_code=201)
async def create_note(request: NoteCreateRequest) -> dict[str, Any]:
    """Create a persistent research note."""
    if not request.title.strip() or not request.content.strip():
        raise HTTPException(status_code=400, detail="Title and content must not be empty.")
    return notes_store.save_note(
        title=request.title,
        content=request.content,
        tags=request.tags,
    )


@app.delete("/api/notes/{note_id}")
async def delete_note(note_id: int) -> dict[str, Any]:
    """Delete a research note by ID."""
    deleted = notes_store.delete_note(note_id)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Note {note_id} not found.")
    return {"status": "deleted", "note_id": note_id}


# ---------- v2: RAG Knowledge API ----------


@app.get("/api/rag/sources")
async def list_rag_sources() -> dict[str, Any]:
    """Return indexed RAG document sources and summary statistics."""
    try:
        store = get_rag_store()
        sources = store.list_sources()
        stats = store.stats()
        return {"sources": sources, "stats": stats}
    except Exception:
        return {
            "sources": [],
            "stats": {
                "total_chunks": 0,
                "sources": 0,
                "embedding_model": settings.embedding_model,
                "persist_dir": settings.chroma_dir,
            },
        }


@app.post("/api/rag/upload")
async def upload_rag_document(file: UploadFile = File(...)) -> dict[str, Any]:
    """Save an uploaded document into ``knowledge_dir`` and index it into ChromaDB."""
    raw_name = file.filename or ""
    safe_name = Path(raw_name).name
    if not safe_name:
        raise HTTPException(status_code=400, detail="Uploaded file must have a filename.")

    ext = Path(safe_name).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        allowed = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file extension '{ext}'. Allowed: {allowed}.",
        )

    knowledge_dir = Path(settings.knowledge_dir)
    knowledge_dir.mkdir(parents=True, exist_ok=True)
    target_path = knowledge_dir / safe_name

    content = await file.read()
    target_path.write_bytes(content)

    result = get_rag_store().index_file(target_path, source_name=safe_name)
    return {
        "status": "indexed",
        **result,
    }


@app.delete("/api/rag/sources/{source_name}")
async def delete_rag_source(source_name: str) -> dict[str, Any]:
    """Remove all indexed chunks belonging to ``source_name`` from ChromaDB."""
    deleted_chunks = get_rag_store().delete_source(source_name)
    return {
        "status": "deleted",
        "source": source_name,
        "deleted_chunks": deleted_chunks,
    }


# ---------- v2: Tracing API ----------


@app.get("/api/traces")
async def list_traces(
    limit: int = Query(default=50, ge=1, le=500),
    engine: str | None = Query(default=None),
) -> dict[str, Any]:
    """Return recent execution traces and aggregate summary statistics."""
    traces = trace_store.list_traces(limit=limit, engine=engine)
    stats = trace_store.get_summary_stats()
    return {"traces": traces, "stats": stats}


@app.get("/api/traces/{trace_id}")
async def get_trace(trace_id: str) -> dict[str, Any]:
    """Return a single trace together with its ordered event timeline."""
    trace = trace_store.get_trace(trace_id)
    if trace is None:
        raise HTTPException(status_code=404, detail=f"Trace '{trace_id}' not found.")
    return trace


# Mount static directories after API routes so /api/* always takes precedence.
if DOCS_DIR.is_dir():
    app.mount("/learn", StaticFiles(directory=DOCS_DIR, html=True), name="learn")
if WEB_DIR.is_dir():
    app.mount("/", StaticFiles(directory=WEB_DIR, html=True), name="web")
