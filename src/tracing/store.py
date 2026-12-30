"""SQLite-backed tracing store for observability across agent runs.

Why trace every run?
When an agent executes multiple reasoning steps and tool calls, debugging
failures or comparing different engines (scratch vs. multi-agent vs.
LangGraph vs. PydanticAI) requires a structured audit trail:

- ``traces`` stores one summary row per run (prompt, answer, latency,
  token usage, tool call count, and any error).
- ``trace_events`` stores every granular :class:`AgentEvent` in sequence
  so the UI or CLI can replay the exact execution timeline.

The :meth:`TraceStore.trace_stream` helper wraps any async event stream
transparently, recording telemetry as events flow through to the caller.
"""

from __future__ import annotations

import json
import sqlite3
import time
import uuid
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

from src.agent.events import AgentEvent


class TraceStore:
    """Persistent SQLite store for agent execution traces and event logs."""

    def __init__(self, db_path: str = "data/agent.db") -> None:
        self.db_path = db_path
        self._memory_conn: sqlite3.Connection | None = None

        if db_path == ":memory:":
            self._memory_conn = sqlite3.connect(":memory:")
            self._memory_conn.row_factory = sqlite3.Row
        else:
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)

        self._init_schema()

    def _connect(self) -> tuple[sqlite3.Connection, bool]:
        """Return a ``(connection, should_close)`` pair.

        In-memory databases reuse a single connection so tables and rows
        persist across method calls; file-backed databases open a fresh
        connection per operation for safe cross-call usage.
        """
        if self._memory_conn is not None:
            return self._memory_conn, False
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn, True

    def _init_schema(self) -> None:
        """Create the ``traces`` and ``trace_events`` tables if missing."""
        conn, should_close = self._connect()
        try:
            with conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS traces (
                        trace_id TEXT PRIMARY KEY,
                        session_id TEXT,
                        engine TEXT,
                        model TEXT,
                        prompt TEXT,
                        answer TEXT,
                        steps_used INTEGER,
                        latency_ms REAL,
                        prompt_tokens INTEGER,
                        completion_tokens INTEGER,
                        total_tokens INTEGER,
                        tool_calls_count INTEGER,
                        error TEXT,
                        created_at REAL
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS trace_events (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        trace_id TEXT,
                        seq INTEGER,
                        event_type TEXT,
                        step INTEGER,
                        timestamp REAL,
                        data_json TEXT
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_trace_events_trace_seq
                    ON trace_events (trace_id, seq)
                    """
                )
                conn.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_traces_created_at
                    ON traces (created_at DESC)
                    """
                )
        finally:
            if should_close:
                conn.close()

    def start_trace(
        self,
        session_id: str,
        engine: str,
        model: str,
        prompt: str,
    ) -> str:
        """Insert a new trace row and return its generated hex ``trace_id``."""
        trace_id = uuid.uuid4().hex
        created_at = time.time()
        conn, should_close = self._connect()
        try:
            with conn:
                conn.execute(
                    """
                    INSERT INTO traces (
                        trace_id, session_id, engine, model, prompt, answer,
                        steps_used, latency_ms, prompt_tokens, completion_tokens,
                        total_tokens, tool_calls_count, error, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        trace_id,
                        session_id,
                        engine,
                        model,
                        prompt,
                        "",
                        0,
                        0.0,
                        0,
                        0,
                        0,
                        0,
                        None,
                        created_at,
                    ),
                )
        finally:
            if should_close:
                conn.close()
        return trace_id

    def log_event(self, trace_id: str, seq: int, event: AgentEvent) -> None:
        """Persist a single :class:`AgentEvent` linked to ``trace_id``."""
        data_json = json.dumps(event.data, ensure_ascii=False, default=str)
        conn, should_close = self._connect()
        try:
            with conn:
                conn.execute(
                    """
                    INSERT INTO trace_events (
                        trace_id, seq, event_type, step, timestamp, data_json
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (trace_id, seq, event.type, event.step, event.timestamp, data_json),
                )
        finally:
            if should_close:
                conn.close()

    def finish_trace(
        self,
        trace_id: str,
        *,
        answer: str = "",
        steps_used: int = 0,
        latency_ms: float = 0.0,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        total_tokens: int = 0,
        tool_calls_count: int = 0,
        error: str | None = None,
    ) -> None:
        """Update a trace row with final outcome metrics once a run ends."""
        conn, should_close = self._connect()
        try:
            with conn:
                conn.execute(
                    """
                    UPDATE traces
                    SET answer = ?,
                        steps_used = ?,
                        latency_ms = ?,
                        prompt_tokens = ?,
                        completion_tokens = ?,
                        total_tokens = ?,
                        tool_calls_count = ?,
                        error = ?
                    WHERE trace_id = ?
                    """,
                    (
                        answer,
                        steps_used,
                        latency_ms,
                        prompt_tokens,
                        completion_tokens,
                        total_tokens,
                        tool_calls_count,
                        error,
                        trace_id,
                    ),
                )
        finally:
            if should_close:
                conn.close()

    def list_traces(
        self,
        limit: int = 50,
        engine: str | None = None,
    ) -> list[dict[str, Any]]:
        """Return recent traces ordered by ``created_at DESC``."""
        conn, should_close = self._connect()
        try:
            if engine is not None:
                rows = conn.execute(
                    """
                    SELECT * FROM traces
                    WHERE engine = ?
                    ORDER BY created_at DESC
                    LIMIT ?
                    """,
                    (engine, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT * FROM traces
                    ORDER BY created_at DESC
                    LIMIT ?
                    """,
                    (limit,),
                ).fetchall()
            return [dict(row) for row in rows]
        finally:
            if should_close:
                conn.close()

    def get_trace(self, trace_id: str) -> dict[str, Any] | None:
        """Fetch a single trace and its ordered ``events`` list, or ``None``."""
        conn, should_close = self._connect()
        try:
            row = conn.execute(
                "SELECT * FROM traces WHERE trace_id = ?",
                (trace_id,),
            ).fetchone()
            if row is None:
                return None

            event_rows = conn.execute(
                """
                SELECT * FROM trace_events
                WHERE trace_id = ?
                ORDER BY seq ASC, id ASC
                """,
                (trace_id,),
            ).fetchall()

            events: list[dict[str, Any]] = []
            for ev in event_rows:
                item = dict(ev)
                try:
                    item["data"] = json.loads(item["data_json"])
                except (TypeError, json.JSONDecodeError):
                    item["data"] = {}
                events.append(item)

            trace = dict(row)
            trace["events"] = events
            return trace
        finally:
            if should_close:
                conn.close()

    def get_summary_stats(self) -> dict[str, Any]:
        """Compute aggregate observability metrics overall and per engine."""
        conn, should_close = self._connect()
        try:
            overall = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_runs,
                    COALESCE(AVG(latency_ms), 0.0) AS avg_latency_ms,
                    COALESCE(SUM(total_tokens), 0) AS total_tokens,
                    COALESCE(AVG(steps_used), 0.0) AS avg_steps,
                    COALESCE(SUM(CASE WHEN error IS NOT NULL AND error != '' THEN 1 ELSE 0 END), 0)
                        AS error_count
                FROM traces
                """
            ).fetchone()

            by_engine_rows = conn.execute(
                """
                SELECT
                    engine,
                    COUNT(*) AS total_runs,
                    COALESCE(AVG(latency_ms), 0.0) AS avg_latency_ms,
                    COALESCE(SUM(total_tokens), 0) AS total_tokens,
                    COALESCE(AVG(steps_used), 0.0) AS avg_steps,
                    COALESCE(SUM(CASE WHEN error IS NOT NULL AND error != '' THEN 1 ELSE 0 END), 0)
                        AS error_count
                FROM traces
                GROUP BY engine
                ORDER BY engine ASC
                """
            ).fetchall()

            by_engine: dict[str, dict[str, Any]] = {}
            for row in by_engine_rows:
                engine_name = row["engine"] or "unknown"
                by_engine[engine_name] = {
                    "total_runs": int(row["total_runs"]),
                    "avg_latency_ms": round(float(row["avg_latency_ms"]), 2),
                    "total_tokens": int(row["total_tokens"]),
                    "avg_steps": round(float(row["avg_steps"]), 2),
                    "error_count": int(row["error_count"]),
                }

            return {
                "total_runs": int(overall["total_runs"]),
                "avg_latency_ms": round(float(overall["avg_latency_ms"]), 2),
                "total_tokens": int(overall["total_tokens"]),
                "avg_steps": round(float(overall["avg_steps"]), 2),
                "error_count": int(overall["error_count"]),
                "by_engine": by_engine,
            }
        finally:
            if should_close:
                conn.close()

    async def trace_stream(
        self,
        stream: AsyncIterator[AgentEvent],
        *,
        session_id: str,
        engine: str,
        model: str,
        prompt: str,
    ) -> AsyncIterator[AgentEvent]:
        """Transparently yield events from ``stream`` while persisting a trace.

        Records every emitted :class:`AgentEvent`, total elapsed latency, token
        usage (from ``final_answer.data["usage"]``), tool call count, step count,
        final answer text, and any error raised or emitted.
        """
        trace_id = self.start_trace(
            session_id=session_id,
            engine=engine,
            model=model,
            prompt=prompt,
        )
        t0 = time.perf_counter()
        seq = 0
        answer = ""
        steps_used = 0
        prompt_tokens = 0
        completion_tokens = 0
        total_tokens = 0
        tool_calls_count = 0
        error: str | None = None

        try:
            async for event in stream:
                self.log_event(trace_id, seq, event)
                seq += 1

                if event.step > steps_used:
                    steps_used = event.step

                if event.type == "tool_call":
                    tool_calls_count += 1
                elif event.type == "final_answer":
                    answer = str(event.data.get("content", ""))
                    if isinstance(event.data.get("steps_used"), int):
                        steps_used = max(steps_used, event.data["steps_used"])
                    usage = event.data.get("usage")
                    if isinstance(usage, dict):
                        prompt_tokens = int(usage.get("prompt_tokens") or 0)
                        completion_tokens = int(usage.get("completion_tokens") or 0)
                        total_tokens = int(
                            usage.get("total_tokens") or (prompt_tokens + completion_tokens)
                        )
                elif event.type == "error":
                    error = str(
                        event.data.get("error") or event.data.get("message") or "Unknown error"
                    )

                yield event
        except Exception as exc:
            error = str(exc)
            raise
        finally:
            latency_ms = round((time.perf_counter() - t0) * 1000, 2)
            self.finish_trace(
                trace_id,
                answer=answer,
                steps_used=steps_used,
                latency_ms=latency_ms,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=total_tokens,
                tool_calls_count=tool_calls_count,
                error=error,
            )
