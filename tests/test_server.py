"""Offline API tests for the FastAPI server using TestClient."""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

from fastapi.testclient import TestClient

import src.server as server
from src.agent.events import AgentEvent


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


class TestServerAPI:
    """Verify HTTP endpoints and SSE streaming with mocked provider and agent."""

    def test_health_endpoint(self, monkeypatch) -> None:
        fake_provider = SimpleNamespace(
            health_check=AsyncMock(
                return_value={
                    "ok": True,
                    "base_url": "http://localhost:1234/v1",
                    "models": ["local-model"],
                    "error": None,
                }
            )
        )
        monkeypatch.setattr(server, "provider", fake_provider)

        client = TestClient(server.app)
        resp = client.get("/api/health")

        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"
        assert data["llm"]["ok"] is True
        assert isinstance(data["tools"], list)
        assert data["max_steps"] == server.settings.max_steps

    def test_models_endpoint_handles_unreachable(self, monkeypatch) -> None:
        fake_provider = SimpleNamespace(
            health_check=AsyncMock(
                return_value={
                    "ok": False,
                    "base_url": "http://localhost:1234/v1",
                    "models": [],
                    "error": "Connection refused",
                }
            )
        )
        monkeypatch.setattr(server, "provider", fake_provider)

        client = TestClient(server.app)
        resp = client.get("/api/models")

        assert resp.status_code == 200
        data = resp.json()
        assert data["reachable"] is False
        assert data["models"] == []
        assert data["error"] == "Connection refused"
        assert data["default_model"] == server.settings.llm_model
        assert data["base_url"] == server.settings.llm_base_url

    def test_chat_rejects_blank_message(self) -> None:
        client = TestClient(server.app)
        resp = client.post("/api/chat", json={"message": "   "})

        assert resp.status_code == 400
        assert "empty" in resp.json()["detail"].lower()

    def test_chat_streams_valid_sse_events(self, monkeypatch) -> None:
        async def fake_run(user_message: str, memory=None, model=None):
            if memory is not None:
                memory.add_message("user", user_message)
                memory.add_message("assistant", "Mocked answer.")
            yield AgentEvent(type="thinking", step=1, data={"message": "Thinking..."})
            yield AgentEvent(
                type="final_answer",
                step=1,
                data={"content": "Mocked answer.", "steps_used": 1},
            )
            yield AgentEvent(type="done", step=1, data={"status": "completed"})

        fake_agent = SimpleNamespace(run=fake_run)
        monkeypatch.setattr(server, "agent", fake_agent)
        server.sessions.clear()
        server.get_session("test-sse").clear()

        client = TestClient(server.app)
        resp = client.post(
            "/api/chat",
            json={"message": "What is an AI agent?", "session_id": "test-sse"},
        )

        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("text/event-stream")
        frames = _parse_sse_frames(resp.text)
        assert [name for name, _ in frames] == ["thinking", "final_answer", "done"]
        assert frames[1][1]["data"]["content"] == "Mocked answer."
        assert len(server.sessions["test-sse"].get_messages()) == 2

    def test_reset_session_clears_memory(self) -> None:
        session = server.get_session("reset-me")
        session.clear()
        session.add_message("user", "Remember this")
        assert len(session.get_messages()) == 1

        client = TestClient(server.app)
        resp = client.post("/api/sessions/reset-me/reset")

        assert resp.status_code == 200
        assert resp.json() == {"status": "reset", "session_id": "reset-me"}
        assert session.get_messages() == []
