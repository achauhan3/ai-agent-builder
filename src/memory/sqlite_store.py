"""Persistent SQLite conversation memory and research notes store.

Provides two lightweight, zero-dependency persistence helpers built on Python's
standard-library ``sqlite3`` module:

- ``SQLiteMemory``: drop-in replacement for ``InMemoryConversation`` that stores
  sessions and messages on disk so chat history survives server restarts.
- ``NotesStore``: structured note-taking database that lets the agent save,
  list, and search persistent research notes with optional tags.
"""

from __future__ import annotations

import json
import sqlite3
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from src.memory.conversation import BaseMemory

DEFAULT_SESSION_TITLE = "New Session"
MAX_TITLE_LENGTH = 60


def _connect(db_path: str) -> sqlite3.Connection:
    """Open a SQLite connection with row access by column name and foreign keys."""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


@contextmanager
def _db_session(db_path: str) -> Iterator[sqlite3.Connection]:
    """Context manager that commits on success, rolls back on error, and closes."""
    conn = _connect(db_path)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def _init_memory_schema(db_path: str) -> None:
    """Ensure ``sessions`` and ``messages`` tables exist."""
    with _db_session(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS sessions (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                created_at REAL NOT NULL,
                updated_at REAL NOT NULL
            );

            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT,
                extra_json TEXT NOT NULL DEFAULT '{}',
                created_at REAL NOT NULL,
                FOREIGN KEY (session_id) REFERENCES sessions (id) ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_messages_session_id
                ON messages (session_id, id);
            """
        )


def _derive_title(content: str | None) -> str:
    """Build a short session title from a user message."""
    if not content:
        return DEFAULT_SESSION_TITLE
    cleaned = " ".join(content.strip().split())
    if not cleaned:
        return DEFAULT_SESSION_TITLE
    return cleaned[:MAX_TITLE_LENGTH]


class SQLiteMemory(BaseMemory):
    """Persistent sliding-window conversation memory backed by SQLite.

    Stores each chat turn in a ``messages`` table linked to a ``sessions`` row.
    Short-lived connections via a context manager keep concurrent FastAPI
    requests and worker threads safe without holding open global locks.
    """

    def __init__(
        self,
        db_path: str = "data/agent.db",
        session_id: str = "default",
        max_messages: int | None = 40,
    ) -> None:
        self.db_path = db_path
        self.session_id = session_id
        self.max_messages = max_messages
        _init_memory_schema(self.db_path)

    def add_message(self, role: str, content: str | None, **extra: Any) -> None:
        """Persist a message and upsert the parent session metadata."""
        now = time.time()
        extra_json = json.dumps(extra, ensure_ascii=False, default=str)
        candidate_title = _derive_title(content) if role == "user" else DEFAULT_SESSION_TITLE

        with _db_session(self.db_path) as conn:
            row = conn.execute(
                "SELECT title FROM sessions WHERE id = ?",
                (self.session_id,),
            ).fetchone()

            if row is None:
                conn.execute(
                    """
                    INSERT INTO sessions (id, title, created_at, updated_at)
                    VALUES (?, ?, ?, ?)
                    """,
                    (self.session_id, candidate_title, now, now),
                )
            elif (
                role == "user"
                and candidate_title != DEFAULT_SESSION_TITLE
                and row["title"] == DEFAULT_SESSION_TITLE
            ):
                conn.execute(
                    "UPDATE sessions SET title = ?, updated_at = ? WHERE id = ?",
                    (candidate_title, now, self.session_id),
                )
            else:
                conn.execute(
                    "UPDATE sessions SET updated_at = ? WHERE id = ?",
                    (now, self.session_id),
                )

            conn.execute(
                """
                INSERT INTO messages (session_id, role, content, extra_json, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (self.session_id, role, content, extra_json, now),
            )

    def get_messages(self) -> list[dict[str, Any]]:
        """Return messages for this session in chronological order.

        If ``max_messages`` is set, only the most recent ``max_messages`` entries
        are returned while keeping them ordered oldest-to-newest.
        """
        if self.max_messages is not None and self.max_messages <= 0:
            return []

        with _db_session(self.db_path) as conn:
            if self.max_messages is None:
                rows = conn.execute(
                    """
                    SELECT role, content, extra_json
                    FROM messages
                    WHERE session_id = ?
                    ORDER BY id ASC
                    """,
                    (self.session_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT role, content, extra_json
                    FROM (
                        SELECT id, role, content, extra_json
                        FROM messages
                        WHERE session_id = ?
                        ORDER BY id DESC
                        LIMIT ?
                    )
                    ORDER BY id ASC
                    """,
                    (self.session_id, int(self.max_messages)),
                ).fetchall()

        messages: list[dict[str, Any]] = []
        for row in rows:
            extra_data = json.loads(row["extra_json"]) if row["extra_json"] else {}
            message: dict[str, Any] = {
                "role": row["role"],
                "content": row["content"],
                **extra_data,
            }
            messages.append(message)
        return messages

    def clear(self) -> None:
        """Delete all messages belonging to ``self.session_id``."""
        now = time.time()
        with _db_session(self.db_path) as conn:
            conn.execute(
                "DELETE FROM messages WHERE session_id = ?",
                (self.session_id,),
            )
            conn.execute(
                "UPDATE sessions SET updated_at = ? WHERE id = ?",
                (now, self.session_id),
            )

    @classmethod
    def list_sessions(cls, db_path: str = "data/agent.db") -> list[dict[str, Any]]:
        """List all persisted sessions ordered by most recently updated first."""
        if not Path(db_path).exists():
            return []
        _init_memory_schema(db_path)

        with _db_session(db_path) as conn:
            rows = conn.execute(
                """
                SELECT
                    s.id,
                    s.title,
                    COUNT(m.id) AS message_count,
                    s.created_at,
                    s.updated_at
                FROM sessions s
                LEFT JOIN messages m ON m.session_id = s.id
                GROUP BY s.id
                ORDER BY s.updated_at DESC
                """
            ).fetchall()

        return [
            {
                "id": row["id"],
                "title": row["title"],
                "message_count": int(row["message_count"]),
                "created_at": float(row["created_at"]),
                "updated_at": float(row["updated_at"]),
            }
            for row in rows
        ]

    @classmethod
    def delete_session(cls, session_id: str, db_path: str = "data/agent.db") -> bool:
        """Delete a session and all of its messages.

        Returns:
            ``True`` if a session with ``session_id`` existed and was deleted,
            otherwise ``False``.
        """
        if not Path(db_path).exists():
            return False
        _init_memory_schema(db_path)

        with _db_session(db_path) as conn:
            conn.execute("DELETE FROM messages WHERE session_id = ?", (session_id,))
            cursor = conn.execute("DELETE FROM sessions WHERE id = ?", (session_id,))
            return cursor.rowcount > 0


class NotesStore:
    """Persistent research notes store backed by SQLite."""

    def __init__(self, db_path: str = "data/agent.db") -> None:
        self.db_path = db_path
        self._init_schema()

    def _init_schema(self) -> None:
        """Create the ``notes`` table if it does not already exist."""
        with _db_session(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS notes (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    title TEXT NOT NULL,
                    content TEXT NOT NULL,
                    tags_json TEXT NOT NULL DEFAULT '[]',
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                )
                """
            )

    @staticmethod
    def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
        """Convert a database row into a JSON-serializable note dictionary."""
        raw_tags = json.loads(row["tags_json"]) if row["tags_json"] else []
        return {
            "id": int(row["id"]),
            "title": row["title"],
            "content": row["content"],
            "tags": raw_tags if isinstance(raw_tags, list) else [],
            "created_at": float(row["created_at"]),
            "updated_at": float(row["updated_at"]),
        }

    def save_note(
        self,
        title: str,
        content: str,
        tags: list[str] | None = None,
    ) -> dict[str, Any]:
        """Save a new research note and return its stored representation."""
        cleaned_title = title.strip()
        cleaned_content = content.strip()
        cleaned_tags = [str(tag).strip() for tag in (tags or []) if str(tag).strip()]
        tags_json = json.dumps(cleaned_tags, ensure_ascii=False)
        now = time.time()

        with _db_session(self.db_path) as conn:
            cursor = conn.execute(
                """
                INSERT INTO notes (title, content, tags_json, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (cleaned_title, cleaned_content, tags_json, now, now),
            )
            note_id = int(cursor.lastrowid)

        return {
            "id": note_id,
            "title": cleaned_title,
            "content": cleaned_content,
            "tags": cleaned_tags,
            "created_at": now,
            "updated_at": now,
        }

    def list_notes(self, limit: int = 50) -> list[dict[str, Any]]:
        """Return the most recently updated notes up to ``limit``."""
        safe_limit = max(0, int(limit))
        if safe_limit == 0:
            return []

        with _db_session(self.db_path) as conn:
            rows = conn.execute(
                """
                SELECT id, title, content, tags_json, created_at, updated_at
                FROM notes
                ORDER BY updated_at DESC, id DESC
                LIMIT ?
                """,
                (safe_limit,),
            ).fetchall()

        return [self._row_to_dict(row) for row in rows]

    def search_notes(self, query: str, limit: int = 10) -> list[dict[str, Any]]:
        """Case-insensitive substring search across note title, content, and tags."""
        cleaned_query = query.strip() if isinstance(query, str) else ""
        safe_limit = max(0, int(limit))
        if not cleaned_query or safe_limit == 0:
            return []

        pattern = f"%{cleaned_query.lower()}%"
        with _db_session(self.db_path) as conn:
            rows = conn.execute(
                """
                SELECT id, title, content, tags_json, created_at, updated_at
                FROM notes
                WHERE LOWER(title) LIKE ?
                   OR LOWER(content) LIKE ?
                   OR LOWER(tags_json) LIKE ?
                ORDER BY updated_at DESC, id DESC
                LIMIT ?
                """,
                (pattern, pattern, pattern, safe_limit),
            ).fetchall()

        return [self._row_to_dict(row) for row in rows]

    def get_note(self, note_id: int) -> dict[str, Any] | None:
        """Return a single note by ID, or ``None`` if it does not exist."""
        with _db_session(self.db_path) as conn:
            row = conn.execute(
                """
                SELECT id, title, content, tags_json, created_at, updated_at
                FROM notes
                WHERE id = ?
                """,
                (int(note_id),),
            ).fetchone()

        return self._row_to_dict(row) if row is not None else None

    def delete_note(self, note_id: int) -> bool:
        """Delete a note by ID.

        Returns:
            ``True`` if the note existed and was removed, otherwise ``False``.
        """
        with _db_session(self.db_path) as conn:
            cursor = conn.execute("DELETE FROM notes WHERE id = ?", (int(note_id),))
            return cursor.rowcount > 0
