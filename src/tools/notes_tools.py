"""Tool wrappers exposing persistent SQLite research notes to the agent."""

from __future__ import annotations

from typing import Any

from src.memory.sqlite_store import NotesStore
from src.tools.registry import ToolRegistry


def register_notes_tools(registry: ToolRegistry, store: NotesStore) -> None:
    """Register ``save_note``, ``search_notes``, and ``list_notes`` tools.

    Args:
        registry: Target ``ToolRegistry`` where tools will be exposed.
        store: Backing ``NotesStore`` instance.
    """

    @registry.register(
        name="save_note",
        description=(
            "Save a persistent research note with a title, content, and optional tags "
            "so important findings can be recalled in future sessions."
        ),
    )
    def save_note(
        title: str,
        content: str,
        tags: list[str] | None = None,
    ) -> dict[str, Any]:
        """Save a new note to the persistent SQLite notes store."""
        return store.save_note(title=title, content=content, tags=tags)

    @registry.register(
        name="search_notes",
        description=(
            "Search previously saved research notes using a case-insensitive keyword "
            "query across titles, contents, and tags."
        ),
    )
    def search_notes(query: str, limit: int = 5) -> dict[str, Any]:
        """Search saved notes and return matching entries."""
        results = store.search_notes(query=query, limit=limit)
        return {"query": query, "results": results, "count": len(results)}

    @registry.register(
        name="list_notes",
        description="List the most recently saved research notes.",
    )
    def list_notes(limit: int = 10) -> dict[str, Any]:
        """List recent notes from the persistent store."""
        notes = store.list_notes(limit=limit)
        return {"notes": notes, "count": len(notes)}
