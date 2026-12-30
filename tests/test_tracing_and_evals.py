"""Offline unit tests for TraceStore observability and deterministic evals."""

from __future__ import annotations

from collections.abc import AsyncIterator
from pathlib import Path

from src.agent.events import AgentEvent
from src.evals.evaluator import EvalCase, load_eval_cases, run_evals, score_response
from src.tracing.store import TraceStore

DATASET_PATH = Path(__file__).resolve().parent.parent / "src" / "evals" / "dataset.json"


class TestTraceStore:
    """Verify trace CRUD, event logging, summary stats, and stream wrapping."""

    def test_manual_trace_lifecycle_and_stats(self, tmp_path) -> None:
        store = TraceStore(db_path=str(tmp_path / "traces.db"))

        t1 = store.start_trace("s1", "scratch", "mock-a", "What is RAG?")
        store.log_event(t1, 0, AgentEvent(type="thinking", step=1, data={"message": "ok"}))
        store.log_event(
            t1,
            1,
            AgentEvent(type="tool_call", step=1, data={"name": "web_search"}),
        )
        store.finish_trace(
            t1,
            answer="RAG is retrieval-augmented generation.",
            steps_used=2,
            latency_ms=120.5,
            prompt_tokens=30,
            completion_tokens=20,
            total_tokens=50,
            tool_calls_count=1,
        )

        t2 = store.start_trace("s2", "multi_agent", "mock-b", "Fail case")
        store.finish_trace(t2, error="LLM timeout", latency_ms=80.0, steps_used=1)

        assert store.get_trace("nonexistent") is None

        trace_1 = store.get_trace(t1)
        assert trace_1 is not None
        assert trace_1["answer"] == "RAG is retrieval-augmented generation."
        assert trace_1["total_tokens"] == 50
        assert trace_1["tool_calls_count"] == 1
        assert [e["event_type"] for e in trace_1["events"]] == ["thinking", "tool_call"]
        assert trace_1["events"][1]["data"] == {"name": "web_search"}

        all_traces = store.list_traces()
        assert len(all_traces) == 2
        assert len(store.list_traces(engine="scratch")) == 1

        stats = store.get_summary_stats()
        assert stats["total_runs"] == 2
        assert stats["total_tokens"] == 50
        assert stats["error_count"] == 1
        assert stats["by_engine"]["scratch"]["total_runs"] == 1
        assert stats["by_engine"]["multi_agent"]["error_count"] == 1

    async def test_trace_stream_records_tokens_latency_and_tool_calls(self, tmp_path) -> None:
        store = TraceStore(db_path=str(tmp_path / "stream.db"))

        async def fake_stream() -> AsyncIterator[AgentEvent]:
            yield AgentEvent(type="thinking", step=1, data={"message": "planning"})
            yield AgentEvent(type="tool_call", step=1, data={"name": "search_documents"})
            yield AgentEvent(type="tool_result", step=1, data={"name": "search_documents"})
            yield AgentEvent(
                type="final_answer",
                step=2,
                data={
                    "content": "Traced final answer.",
                    "steps_used": 2,
                    "usage": {"prompt_tokens": 40, "completion_tokens": 15, "total_tokens": 55},
                },
            )
            yield AgentEvent(type="done", step=2, data={"status": "completed"})

        collected = [
            event
            async for event in store.trace_stream(
                fake_stream(),
                session_id="sess-stream",
                engine="scratch",
                model="mock-model",
                prompt="Run traced prompt",
            )
        ]

        assert len(collected) == 5
        traces = store.list_traces()
        assert len(traces) == 1
        detail = store.get_trace(traces[0]["trace_id"])
        assert detail is not None
        assert detail["answer"] == "Traced final answer."
        assert detail["steps_used"] == 2
        assert detail["prompt_tokens"] == 40
        assert detail["completion_tokens"] == 15
        assert detail["total_tokens"] == 55
        assert detail["tool_calls_count"] == 1
        assert detail["latency_ms"] >= 0.0
        assert detail["error"] is None
        assert len(detail["events"]) == 5


class TestEvaluator:
    """Verify dataset loading, deterministic scoring, and run_evals aggregation."""

    def test_load_eval_cases_from_dataset(self) -> None:
        cases = load_eval_cases(DATASET_PATH)
        assert len(cases) >= 4
        assert all(isinstance(c, EvalCase) for c in cases)
        assert all(c.id and c.prompt for c in cases)

    def test_score_response_checks(self) -> None:
        case = EvalCase(
            id="case-1",
            prompt="Compare FastAPI and Flask",
            expected_keywords=["FastAPI", "Flask", "async"],
            expected_tools=["web_search"],
            require_citations=True,
            max_steps=3,
        )

        passing = score_response(
            case=case,
            answer="FastAPI supports async while Flask is minimal. See [Docs](https://fastapi.tiangolo.com).",
            tools_called=["web_search", "web_fetch"],
            steps_used=2,
            latency_ms=42.0,
            total_tokens=100,
        )
        assert passing.passed is True
        assert passing.score == 1.0
        assert passing.keyword_hits == ["FastAPI", "Flask", "async"]
        assert passing.keyword_misses == []
        assert passing.tool_hits == ["web_search"]
        assert passing.has_citations is True

        failing = score_response(
            case=case,
            answer="FastAPI is fast but I forgot the rest.",
            tools_called=[],
            steps_used=5,
            latency_ms=99.0,
        )
        assert failing.passed is False
        assert failing.keyword_hits == ["FastAPI"]
        assert failing.keyword_misses == ["Flask", "async"]
        assert failing.tool_hits == []
        assert failing.has_citations is False
        assert failing.score < 1.0

    async def test_run_evals_aggregates_suite_result(self) -> None:
        cases = [
            EvalCase(
                id="pass_case",
                prompt="Explain RAG",
                expected_keywords=["retrieval", "generation"],
                expected_tools=["web_search"],
                require_citations=True,
                max_steps=3,
            ),
            EvalCase(
                id="miss_case",
                prompt="Explain SQLite",
                expected_keywords=["sqlite", "acid"],
                expected_tools=[],
                max_steps=2,
            ),
        ]

        class FakeEngine:
            async def run(self, user_message: str, model: str | None = None):
                if "RAG" in user_message:
                    yield AgentEvent(type="tool_call", step=1, data={"name": "web_search"})
                    yield AgentEvent(
                        type="final_answer",
                        step=2,
                        data={
                            "content": (
                                "Retrieval-augmented generation: [Docs](https://example.com/rag)."
                            ),
                            "steps_used": 2,
                            "usage": {"total_tokens": 60},
                        },
                    )
                else:
                    yield AgentEvent(
                        type="final_answer",
                        step=1,
                        data={
                            "content": "SQLite is an embedded database.",
                            "steps_used": 1,
                            "usage": {"total_tokens": 40},
                        },
                    )

        suite = await run_evals(FakeEngine(), cases, engine_name="scratch", model="mock-model")

        assert suite.engine == "scratch"
        assert suite.model == "mock-model"
        assert suite.total_cases == 2
        assert suite.passed_cases == 1
        assert suite.pass_rate == 0.5
        assert suite.total_tokens == 100
        assert len(suite.results) == 2
        assert suite.results[0].passed is True
        assert suite.results[1].passed is False
