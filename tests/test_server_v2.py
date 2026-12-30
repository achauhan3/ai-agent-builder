"""Offline API tests for v2 FastAPI endpoints using TestClient."""

from __future__ import annotations

import json
from types import SimpleNamespace

from fastapi.testclient import TestClient

import src.server as server
from src.agent.events import AgentEvent
from src.memory.sqlite_store import NotesStore
from src.tracing.store import TraceStore


def _parse_sse_frames(body: str) -> list[tuple[str, dict]]:
    frames: list[tuple[str, dict]] = []
    for raw_frame in body.strip().split("\n\n"):
        if not raw_frame.strip():
            continue
        event_name = ""
        data_json = "{}"
        for line in raw_frame.splitlines():
            if line.startswith("event: "):
                event_name = line[len("event: ") :].strip()
            elif line.startswith("data: "):
                data_json = line[len("data: ") :].strip()
        frames.append((event_name, json.loads(data_json)))
    return frames


class TestServerV2Endpoints:
    """Verify v2 endpoints for engines, sessions, notes, RAG, traces, and chat."""

    def test_get_engines(self) -> None:
        client = TestClient(server.app)
        resp = client.get("/api/engines")

        assert resp.status_code == 200
        data = resp.json()
        engines = data["engines"] if isinstance(data, dict) and "engines" in data else data
        assert isinstance(engines, list)
        ids = [item["id"] for item in engines]
        assert "scratch" in ids
        assert "multi_agent" in ids
        assert "langgraph" in ids
        assert "pydantic_ai" in ids

    def test_get_sessions(self) -> None:
        client = TestClient(server.app)
        resp = client.get("/api/sessions")

        assert resp.status_code == 200
        data = resp.json()
        sessions = data["sessions"] if isinstance(data, dict) and "sessions" in data else data
        assert isinstance(sessions, list)

    def test_notes_crud_endpoints(self, monkeypatch, tmp_path) -> None:
        notes_store = NotesStore(db_path=str(tmp_path / "api_notes.db"))
        if hasattr(server, "notes_store"):
            monkeypatch.setattr(server, "notes_store", notes_store)

        client = TestClient(server.app)

        create_resp = client.post(
            "/api/notes",
            json={
                "title": "API Note",
                "content": "Saved through FastAPI TestClient.",
                "tags": ["api", "test"],
            },
        )
        assert create_resp.status_code in (200, 201)
        created = create_resp.json()
        note_id = created["id"]
        assert created["title"] == "API Note"

        list_resp = client.get("/api/notes")
        assert list_resp.status_code == 200
        data = list_resp.json()
        notes = data["notes"] if isinstance(data, dict) and "notes" in data else data
        assert any(n["id"] == note_id for n in notes)

        delete_resp = client.delete(f"/api/notes/{note_id}")
        assert delete_resp.status_code == 200

        missing_delete = client.delete(f"/api/notes/{note_id}")
        assert missing_delete.status_code == 404

    def test_rag_sources_and_upload_rejects_exe(self, monkeypatch, tmp_path) -> None:
        fake_rag = SimpleNamespace(
            list_sources=lambda: [],
            stats=lambda: {
                "total_chunks": 0,
                "sources": 0,
                "embedding_model": "fake-offline",
                "persist_dir": str(tmp_path / "chroma"),
            },
            index_file=lambda path, source_name=None: {
                "source": source_name or str(path),
                "chunks_indexed": 1,
            },
        )
        if hasattr(server, "rag_store"):
            monkeypatch.setattr(server, "rag_store", fake_rag)

        client = TestClient(server.app)

        sources_resp = client.get("/api/rag/sources")
        assert sources_resp.status_code == 200
        sources_data = sources_resp.json()
        sources = (
            sources_data["sources"]
            if isinstance(sources_data, dict) and "sources" in sources_data
            else sources_data
        )
        assert isinstance(sources, list)

        bad_upload = client.post(
            "/api/rag/upload",
            files={"file": ("payload.exe", b"MZ-not-allowed", "application/octet-stream")},
        )
        assert bad_upload.status_code == 400

    def test_traces_list_and_missing_returns_404(self, monkeypatch, tmp_path) -> None:
        trace_store = TraceStore(db_path=str(tmp_path / "api_traces.db"))
        if hasattr(server, "trace_store"):
            monkeypatch.setattr(server, "trace_store", trace_store)

        client = TestClient(server.app)

        list_resp = client.get("/api/traces")
        assert list_resp.status_code == 200
        data = list_resp.json()
        traces = data["traces"] if isinstance(data, dict) and "traces" in data else data
        assert isinstance(traces, list)

        missing_resp = client.get("/api/traces/does-not-exist-id")
        assert missing_resp.status_code == 404

    def test_chat_with_scratch_engine(self, monkeypatch) -> None:
        async def fake_run(user_message: str, memory=None, model=None):
            if memory is not None:
                memory.add_message("user", user_message)
                memory.add_message("assistant", "Scratch engine reply.")
            yield AgentEvent(type="thinking", step=1, data={"message": "Thinking..."})
            yield AgentEvent(
                type="final_answer",
                step=1,
                data={
                    "content": "Scratch engine reply.",
                    "steps_used": 1,
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
                },
            )
            yield AgentEvent(type="done", step=1, data={"status": "completed"})

        fake_engine = SimpleNamespace(name="scratch", run=fake_run)
        if hasattr(server, "create_engine"):
            monkeypatch.setattr(server, "create_engine", lambda *args, **kwargs: fake_engine)
        if hasattr(server, "agent"):
            monkeypatch.setattr(server, "agent", fake_engine)

        client = TestClient(server.app)
        resp = client.post(
            "/api/chat",
            json={
                "message": "Hello scratch engine",
                "session_id": "v2-scratch-session",
                "engine": "scratch",
            },
        )

        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("text/event-stream")
        frames = _parse_sse_frames(resp.text)
        assert [name for name, _ in frames] == ["thinking", "final_answer", "done"]
        assert frames[1][1]["data"]["content"] == "Scratch engine reply."
