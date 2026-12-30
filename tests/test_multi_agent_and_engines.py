"""Offline unit tests for MultiAgentOrchestrator, LangGraph, PydanticAI, and engine factory."""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from src.agent.events import AgentEvent
from src.agent.multi_agent import (
    MultiAgentOrchestrator,
    _compact_tool_result,
    _optimize_findings_for_writer,
    _optimize_plan,
)
from src.config import Settings
from src.engines.base import ScratchEngine
from src.engines.factory import create_engine, list_available_engines
from src.engines.langgraph_engine import LangGraphEngine
from src.engines.pydantic_ai_engine import PydanticAIEngine
from src.llm.provider import LLMResponse, ToolCall
from src.memory.conversation import InMemoryConversation
from src.tools.registry import ToolRegistry


def _make_settings(**overrides) -> Settings:
    defaults = {
        "max_steps": 4,
        "tool_timeout_seconds": 5.0,
        "llm_temperature": 0.0,
        "llm_max_tokens": 512,
    }
    defaults.update(overrides)
    return Settings(_env_file=None, **defaults)


def _make_provider(responses: list[LLMResponse] | None = None, side_effect=None) -> SimpleNamespace:
    chat = AsyncMock(side_effect=side_effect or responses)
    return SimpleNamespace(default_model="mock-model", chat=chat)


async def _collect_events(engine, message: str, memory=None) -> list[AgentEvent]:
    return [event async for event in engine.run(message, memory=memory)]


class TestMultiAgentOrchestrator:
    """Verify Planner -> Researcher (tool call) -> Writer pipeline and role tagging."""

    async def test_planner_researcher_writer_pipeline(self) -> None:
        registry = ToolRegistry()

        @registry.register
        def web_search(query: str) -> dict[str, str]:
            return {"result": f"Found info for {query}", "url": "https://example.com/rag"}

        tc = ToolCall(id="call_1", name="web_search", arguments={"query": "RAG basics"})
        raw_tc = {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "web_search", "arguments": '{"query": "RAG basics"}'},
                }
            ],
        }
        provider = _make_provider(
            responses=[
                # 1. Planner
                LLMResponse(content="1. Search RAG basics\n2. Summarize", model="mock-model"),
                # 2. Researcher step 1 (tool call)
                LLMResponse(
                    content=None,
                    tool_calls=[tc],
                    model="mock-model",
                    raw_message=raw_tc,
                ),
                # 3. Researcher step 2 (done gathering)
                LLMResponse(
                    content="- RAG combines retrieval and generation (https://example.com/rag).",
                    model="mock-model",
                ),
                # 4. Writer
                LLMResponse(
                    content="## RAG Summary\n\nSee [RAG Guide](https://example.com/rag).",
                    model="mock-model",
                    usage={"prompt_tokens": 50, "completion_tokens": 25, "total_tokens": 75},
                ),
            ]
        )
        memory = InMemoryConversation()
        orchestrator = MultiAgentOrchestrator(
            provider=provider,
            registry=registry,
            settings=_make_settings(),
        )

        events = await _collect_events(orchestrator, "Explain RAG", memory=memory)

        assert [e.type for e in events] == [
            "thinking",  # planner
            "thinking",  # researcher step 1
            "tool_call",  # researcher
            "tool_result",  # researcher
            "thinking",  # researcher step 2
            "thinking",  # writer
            "final_answer",  # writer
            "done",
        ]
        assert events[0].data["agent"] == "planner"
        assert "1. Search RAG basics" in events[0].data["plan"]
        assert events[1].data["agent"] == "researcher"
        assert events[2].data["agent"] == "researcher"
        assert events[2].data["name"] == "web_search"
        assert events[3].data["agent"] == "researcher"
        assert json.loads(events[3].data["result"])["url"] == "https://example.com/rag"
        assert events[5].data["agent"] == "writer"
        assert events[6].data["agent"] == "writer"
        assert "[RAG Guide](https://example.com/rag)" in events[6].data["content"]
        assert events[7].data["status"] == "completed"
        assert memory.get_messages() == [
            {"role": "user", "content": "Explain RAG"},
            {
                "role": "assistant",
                "content": "## RAG Summary\n\nSee [RAG Guide](https://example.com/rag).",
            },
        ]

    async def test_planner_retries_and_succeeds_emitting_thinking(self) -> None:
        provider = _make_provider(
            side_effect=[
                RuntimeError("LM Studio temporary error"),
                LLMResponse(content="1. Search topic", model="mock-model"),
                LLMResponse(content="- Key finding", model="mock-model"),
                LLMResponse(content="Final answer", model="mock-model"),
            ]
        )
        orchestrator = MultiAgentOrchestrator(
            provider=provider,
            registry=ToolRegistry(),
            settings=_make_settings(),
            max_stage_retries=2,
            retry_delay_seconds=0.0,
        )

        events = await _collect_events(orchestrator, "What is LangGraph?")

        assert all(e.type != "error" for e in events)
        retry_events = [e for e in events if e.type == "thinking" and e.data.get("retry")]
        assert len(retry_events) == 1
        assert retry_events[0].data["agent"] == "planner"
        assert retry_events[0].data["retry"] == 1
        assert retry_events[0].data["max_retries"] == 2
        assert events[-2].type == "final_answer"
        assert events[-2].data["content"] == "Final answer"
        assert events[-1].data["status"] == "completed"

    async def test_stage_error_after_two_retries_max(self) -> None:
        provider = _make_provider(
            side_effect=[
                RuntimeError("fail 1"),
                RuntimeError("fail 2"),
                RuntimeError("fail 3"),
            ]
        )
        orchestrator = MultiAgentOrchestrator(
            provider=provider,
            registry=ToolRegistry(),
            settings=_make_settings(),
            max_stage_retries=2,
            retry_delay_seconds=0.0,
        )

        events = await _collect_events(orchestrator, "Trigger error")

        assert provider.chat.await_count == 3
        retry_events = [e for e in events if e.type == "thinking" and e.data.get("retry")]
        assert [e.data["retry"] for e in retry_events] == [1, 2]
        assert events[-2].type == "error"
        assert "after 2 retries" in events[-2].data["message"]
        assert events[-1].type == "done"
        assert events[-1].data["status"] == "error"

    def test_handoff_optimization_helpers(self) -> None:
        plan = _optimize_plan("```markdown\n1. First step\n\n\n2.   Second step\n```")
        assert plan == "1. First step\n2. Second step"

        search_json = json.dumps(
            {
                "query": "ai agents",
                "results": [
                    {
                        "title": "Guide",
                        "url": "https://example.com/guide",
                        "snippet": "Clear intro to AI agents.",
                    }
                ],
            }
        )
        compacted = _compact_tool_result("web_search", search_json)
        assert "- Guide (https://example.com/guide): Clear intro to AI agents." in compacted

        findings = _optimize_findings_for_writer(
            "Concise summary bullet.",
            ["[web_search]\n" + compacted, "[web_search]\n" + compacted, "X" * 500],
            max_chars=250,
        )
        assert findings.startswith("Researcher summary:\nConcise summary bullet.")
        assert len(findings) <= 250


class TestLangGraphEngine:
    """Verify LangGraphEngine direct answer, tool loop, and max_steps fallback."""

    async def test_direct_answer(self) -> None:
        pytest.importorskip("langgraph")
        provider = _make_provider(
            responses=[LLMResponse(content="LangGraph says 42.", model="mock-model")]
        )
        memory = InMemoryConversation()
        engine = LangGraphEngine(
            provider=provider,
            registry=ToolRegistry(),
            settings=_make_settings(),
        )

        events = await _collect_events(engine, "What is the answer?", memory=memory)

        assert [e.type for e in events] == ["thinking", "final_answer", "done"]
        assert events[1].data["content"] == "LangGraph says 42."
        assert events[1].data["engine"] == "langgraph"
        assert events[2].data["status"] == "completed"
        assert memory.get_messages()[-1]["content"] == "LangGraph says 42."

    async def test_tool_call_loop(self) -> None:
        pytest.importorskip("langgraph")
        registry = ToolRegistry()

        @registry.register
        def lookup(topic: str) -> dict[str, str]:
            return {"summary": f"Details on {topic}"}

        tc = ToolCall(id="lg_1", name="lookup", arguments={"topic": "graphs"})
        provider = _make_provider(
            responses=[
                LLMResponse(
                    content=None,
                    tool_calls=[tc],
                    model="mock-model",
                    raw_message={
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "lg_1",
                                "type": "function",
                                "function": {"name": "lookup", "arguments": '{"topic": "graphs"}'},
                            }
                        ],
                    },
                ),
                LLMResponse(content="Synthesized graph answer.", model="mock-model"),
            ]
        )
        engine = LangGraphEngine(
            provider=provider,
            registry=registry,
            settings=_make_settings(),
        )

        events = await _collect_events(engine, "Tell me about graphs")

        assert [e.type for e in events] == [
            "thinking",
            "tool_call",
            "tool_result",
            "thinking",
            "final_answer",
            "done",
        ]
        assert json.loads(events[2].data["result"]) == {"summary": "Details on graphs"}
        assert events[4].data["content"] == "Synthesized graph answer."
        assert events[5].data["status"] == "completed"

    async def test_max_steps_fallback(self) -> None:
        pytest.importorskip("langgraph")
        registry = ToolRegistry()

        @registry.register
        def ping() -> str:
            return "pong"

        tc_response = LLMResponse(
            content=None,
            tool_calls=[ToolCall(id="c1", name="ping", arguments={})],
            model="mock-model",
            raw_message={
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "c1",
                        "type": "function",
                        "function": {"name": "ping", "arguments": "{}"},
                    }
                ],
            },
        )
        fallback = LLMResponse(content="LangGraph fallback summary.", model="mock-model")
        provider = _make_provider(responses=[tc_response, tc_response, fallback])
        engine = LangGraphEngine(
            provider=provider,
            registry=registry,
            settings=_make_settings(max_steps=2),
        )

        events = await _collect_events(engine, "Loop forever")

        assert provider.chat.await_count == 3
        assert provider.chat.await_args_list[-1].kwargs["tools"] is None
        assert events[-2].type == "final_answer"
        assert events[-2].data["content"] == "LangGraph fallback summary."
        assert events[-2].data["limit_reached"] is True
        assert events[-1].data["status"] == "limit_reached"


class TestPydanticAIEngine:
    """Verify PydanticAIEngine normalizes agent output and tool parts into AgentEvents."""

    async def test_override_agent_emits_tool_and_final_events(self) -> None:
        tool_call_part = SimpleNamespace(
            part_kind="tool-call",
            tool_call_id="pa_1",
            tool_name="web_search",
            args={"query": "pydantic"},
        )
        tool_return_part = SimpleNamespace(
            part_kind="tool-return",
            tool_call_id="pa_1",
            tool_name="web_search",
            content="Found PydanticAI docs.",
        )
        fake_result = SimpleNamespace(
            output="Final answer from PydanticAI.",
            all_messages=lambda: [SimpleNamespace(parts=[tool_call_part, tool_return_part])],
        )
        fake_override = SimpleNamespace(run=AsyncMock(return_value=fake_result))
        provider = _make_provider()
        memory = InMemoryConversation()

        engine = PydanticAIEngine(
            provider=provider,
            registry=ToolRegistry(),
            settings=_make_settings(),
            agent_override=fake_override,
        )

        events = await _collect_events(engine, "Explain PydanticAI", memory=memory)

        assert [e.type for e in events] == [
            "thinking",
            "tool_call",
            "tool_result",
            "final_answer",
            "done",
        ]
        assert events[1].data["name"] == "web_search"
        assert events[2].data["result"] == "Found PydanticAI docs."
        assert events[3].data["content"] == "Final answer from PydanticAI."
        assert events[3].data["engine"] == "pydantic_ai"
        assert events[4].data["status"] == "completed"
        assert memory.get_messages()[-1]["content"] == "Final answer from PydanticAI."


class TestEngineFactory:
    """Verify engine discovery and instantiation."""

    def test_list_available_engines_and_create_engine(self) -> None:
        engines = list_available_engines()
        ids = [e["id"] for e in engines]
        assert ids == ["scratch", "multi_agent", "langgraph", "pydantic_ai"]
        assert all(isinstance(e["available"], bool) for e in engines)

        provider = _make_provider()
        registry = ToolRegistry()
        settings = _make_settings()

        assert isinstance(create_engine("scratch", provider, registry, settings), ScratchEngine)
        assert isinstance(
            create_engine("multi_agent", provider, registry, settings),
            MultiAgentOrchestrator,
        )
        assert isinstance(
            create_engine("langgraph", provider, registry, settings),
            LangGraphEngine,
        )
        assert isinstance(
            create_engine("pydantic_ai", provider, registry, settings),
            PydanticAIEngine,
        )

    def test_create_engine_unknown_raises_value_error(self) -> None:
        with pytest.raises(ValueError, match="Unknown engine"):
            create_engine("does_not_exist", _make_provider(), ToolRegistry(), _make_settings())
