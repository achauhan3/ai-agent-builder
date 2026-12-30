"""Offline unit tests for SQLiteMemory, NotesStore, and notes tool wrappers."""

from __future__ import annotations

import json

from src.memory.sqlite_store import DEFAULT_SESSION_TITLE, NotesStore, SQLiteMemory
from src.tools.notes_tools import register_notes_tools
from src.tools.registry import ToolRegistry


class TestSQLiteMemory:
    """Verify persistent SQLite conversation memory behavior."""

    def test_persists_messages_across_instances(self, tmp_path) -> None:
        db_path = str(tmp_path / "agent.db")

        mem1 = SQLiteMemory(db_path=db_path, session_id="s1")
        mem1.add_message("user", "Hello SQLite")
        mem1.add_message("assistant", "Hi! Persisted.", model="mock-model")

        mem2 = SQLiteMemory(db_path=db_path, session_id="s1")
        assert mem2.get_messages() == [
            {"role": "user", "content": "Hello SQLite"},
            {"role": "assistant", "content": "Hi! Persisted.", "model": "mock-model"},
        ]

    def test_auto_title_from_first_user_message(self, tmp_path) -> None:
        db_path = str(tmp_path / "agent.db")

        mem = SQLiteMemory(db_path=db_path, session_id="titled")
        mem.add_message("assistant", "Welcome!")
        sessions = SQLiteMemory.list_sessions(db_path=db_path)
        assert sessions[0]["title"] == DEFAULT_SESSION_TITLE

        long_question = "   How does retrieval   augmented generation work in practice?   " + (
            "x" * 40
        )
        mem.add_message("user", long_question)
        sessions = SQLiteMemory.list_sessions(db_path=db_path)
        assert len(sessions) == 1
        assert sessions[0]["id"] == "titled"
        assert sessions[0]["title"].startswith("How does retrieval augmented generation")
        assert len(sessions[0]["title"]) <= 60

        # Subsequent user messages should not overwrite the established title.
        first_title = sessions[0]["title"]
        mem.add_message("user", "A completely different follow-up question")
        assert SQLiteMemory.list_sessions(db_path=db_path)[0]["title"] == first_title

    def test_max_messages_trimming(self, tmp_path) -> None:
        db_path = str(tmp_path / "agent.db")

        mem = SQLiteMemory(db_path=db_path, session_id="trim", max_messages=3)
        for i in range(6):
            mem.add_message("user", f"msg-{i}")

        assert [m["content"] for m in mem.get_messages()] == ["msg-3", "msg-4", "msg-5"]

        mem_zero = SQLiteMemory(db_path=db_path, session_id="trim", max_messages=0)
        assert mem_zero.get_messages() == []

        mem_all = SQLiteMemory(db_path=db_path, session_id="trim", max_messages=None)
        assert len(mem_all.get_messages()) == 6

    def test_clear_removes_only_target_session_messages(self, tmp_path) -> None:
        db_path = str(tmp_path / "agent.db")

        mem_a = SQLiteMemory(db_path=db_path, session_id="a")
        mem_b = SQLiteMemory(db_path=db_path, session_id="b")
        mem_a.add_message("user", "Alpha")
        mem_b.add_message("user", "Beta")

        mem_a.clear()
        assert mem_a.get_messages() == []
        assert [m["content"] for m in mem_b.get_messages()] == ["Beta"]

    def test_list_and_delete_sessions(self, tmp_path) -> None:
        db_path = str(tmp_path / "missing.db")
        assert SQLiteMemory.list_sessions(db_path=db_path) == []
        assert SQLiteMemory.delete_session("nope", db_path=db_path) is False

        db_path = str(tmp_path / "agent.db")
        mem_1 = SQLiteMemory(db_path=db_path, session_id="s1")
        mem_1.add_message("user", "First session")
        mem_1.add_message("assistant", "Reply 1")

        mem_2 = SQLiteMemory(db_path=db_path, session_id="s2")
        mem_2.add_message("user", "Second session")

        sessions = SQLiteMemory.list_sessions(db_path=db_path)
        assert len(sessions) == 2
        by_id = {s["id"]: s for s in sessions}
        assert by_id["s1"]["message_count"] == 2
        assert by_id["s2"]["message_count"] == 1
        assert sessions[0]["id"] == "s2"

        assert SQLiteMemory.delete_session("s1", db_path=db_path) is True
        assert SQLiteMemory.delete_session("s1", db_path=db_path) is False
        remaining = SQLiteMemory.list_sessions(db_path=db_path)
        assert [s["id"] for s in remaining] == ["s2"]


class TestNotesStore:
    """Verify CRUD and search operations for persistent SQLite notes."""

    def test_save_get_list_search_delete_note(self, tmp_path) -> None:
        db_path = str(tmp_path / "notes.db")
        store = NotesStore(db_path=db_path)

        note_1 = store.save_note(
            title="  RAG Design  ",
            content="  Use chunk overlap for context continuity.  ",
            tags=["rag", "  architecture ", ""],
        )
        note_2 = store.save_note(
            title="SQLite Tips",
            content="Enable foreign keys constraint for cascading deletes.",
            tags=["database", "python"],
        )

        assert note_1["title"] == "RAG Design"
        assert note_1["content"] == "Use chunk overlap for context continuity."
        assert note_1["tags"] == ["rag", "architecture"]

        fetched = store.get_note(note_1["id"])
        assert fetched is not None
        assert fetched["title"] == "RAG Design"
        assert store.get_note(9999) is None

        listed = store.list_notes(limit=10)
        assert [n["id"] for n in listed] == [note_2["id"], note_1["id"]]
        assert store.list_notes(limit=0) == []

        # Case-insensitive search across title, content, and tags
        assert [n["id"] for n in store.search_notes("rag")] == [note_1["id"]]
        assert [n["id"] for n in store.search_notes("CONSTRAINT")] == [note_2["id"]]
        assert [n["id"] for n in store.search_notes("architecture")] == [note_1["id"]]
        assert store.search_notes("   ") == []
        assert store.search_notes("nonexistent-term") == []

        assert store.delete_note(note_1["id"]) is True
        assert store.delete_note(note_1["id"]) is False
        assert store.get_note(note_1["id"]) is None
        assert [n["id"] for n in store.list_notes()] == [note_2["id"]]


class TestNotesTools:
    """Verify tool registration and execution via register_notes_tools."""

    async def test_notes_tools_round_trip(self, tmp_path) -> None:
        store = NotesStore(db_path=str(tmp_path / "tools.db"))
        registry = ToolRegistry()
        register_notes_tools(registry, store)

        assert set(registry.list_names()) == {"save_note", "search_notes", "list_notes"}

        saved_raw = await registry.execute(
            "save_note",
            {
                "title": "Eval Checklist",
                "content": "Check keywords, tool hits, and citations.",
                "tags": ["evals", "qa"],
            },
        )
        saved = json.loads(saved_raw)
        assert saved["title"] == "Eval Checklist"
        assert saved["tags"] == ["evals", "qa"]

        searched_raw = await registry.execute(
            "search_notes",
            {"query": "citations", "limit": 5},
        )
        searched = json.loads(searched_raw)
        assert searched["count"] == 1
        assert searched["results"][0]["id"] == saved["id"]

        listed_raw = await registry.execute("list_notes", {"limit": 5})
        listed = json.loads(listed_raw)
        assert listed["count"] == 1
        assert listed["notes"][0]["title"] == "Eval Checklist"
