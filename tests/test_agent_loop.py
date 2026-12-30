"""Offline unit tests for AgentEvent SSE formatting and ResearchAgent.run()."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

from src.agent.events import AgentEvent, to_sse
from src.agent.loop import ResearchAgent
from src.config import Settings
from src.llm.provider import LLMResponse, ToolCall
from src.memory.conversation import InMemoryConversation
from src.tools.registry import ToolRegistry


def _make_settings(**overrides) -> Settings:
    defaults = {
        "max_steps": 6,
        "tool_timeout_seconds": 5.0,
        "llm_temperature": 0.0,
        "llm_max_tokens": 512,
    }
    defaults.update(overrides)
    return Settings(_env_file=None, **defaults)


def _make_provider(responses: list[LLMResponse] | None = None, side_effect=None) -> SimpleNamespace:
    chat = AsyncMock(side_effect=side_effect or responses)
    return SimpleNamespace(default_model="mock-model", chat=chat)


async def _collect_events(agent: ResearchAgent, message: str, memory=None) -> list[AgentEvent]:
    return [event async for event in agent.run(message, memory=memory)]


class TestToSse:
    """Verify SSE frame serialization."""

    def test_sse_formatting(self) -> None:
        event = AgentEvent(type="thinking", step=1, timestamp=123.45, data={"message": "ok"})
        frame = to_sse(event)

        assert frame.startswith("event: thinking\ndata: ")
        assert frame.endswith("\n\n")
        payload_str = frame.split("data: ", 1)[1].strip()
        payload = json.loads(payload_str)
        assert payload["type"] == "thinking"
        assert payload["step"] == 1
        assert payload["timestamp"] == 123.45
        assert payload["data"] == {"message": "ok"}


class TestResearchAgent:
    """Verify ResearchAgent loop control flow, tool execution, and error recovery."""

    async def test_direct_answer_in_one_step(self) -> None:
        provider = _make_provider(
            responses=[
                LLMResponse(content="42 is the answer.", model="mock-model"),
            ]
        )
        registry = ToolRegistry()
        memory = InMemoryConversation()
        agent = ResearchAgent(provider=provider, registry=registry, settings=_make_settings())

        events = await _collect_events(agent, "What is the answer?", memory=memory)

        assert [e.type for e in events] == ["thinking", "final_answer", "done"]
        assert events[1].data["content"] == "42 is the answer."
        assert events[1].data["steps_used"] == 1
        assert events[2].data["status"] == "completed"
        assert memory.get_messages() == [
            {"role": "user", "content": "What is the answer?"},
            {"role": "assistant", "content": "42 is the answer."},
        ]

    async def test_multi_step_tool_call_to_final_answer(self) -> None:
        registry = ToolRegistry()

        @registry.register
        def lookup(topic: str) -> dict[str, str]:
            return {"summary": f"Facts about {topic}"}

        tool_call = ToolCall(id="call_1", name="lookup", arguments={"topic": "RAG"})
        raw_tc_msg = {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "lookup", "arguments": '{"topic": "RAG"}'},
                }
            ],
        }
        provider = _make_provider(
            responses=[
                LLMResponse(
                    content=None,
                    tool_calls=[tool_call],
                    model="mock-model",
                    raw_message=raw_tc_msg,
                ),
                LLMResponse(
                    content="Here is what I found about RAG.",
                    model="mock-model",
                ),
            ]
        )
        memory = InMemoryConversation()
        agent = ResearchAgent(provider=provider, registry=registry, settings=_make_settings())

        events = await _collect_events(agent, "Explain RAG", memory=memory)

        assert [e.type for e in events] == [
            "thinking",
            "tool_call",
            "tool_result",
            "thinking",
            "final_answer",
            "done",
        ]
        assert events[1].data == {
            "id": "call_1",
            "name": "lookup",
            "arguments": {"topic": "RAG"},
        }
        assert json.loads(events[2].data["result"]) == {"summary": "Facts about RAG"}
        assert events[2].data["is_error"] is False
        assert events[4].data["content"] == "Here is what I found about RAG."
        assert events[4].data["steps_used"] == 2
        assert memory.get_messages() == [
            {"role": "user", "content": "Explain RAG"},
            {"role": "assistant", "content": "Here is what I found about RAG."},
        ]

    async def test_max_steps_triggers_fallback_summary_without_tools(self) -> None:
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
        fallback_response = LLMResponse(content="Fallback summary.", model="mock-model")
        provider = _make_provider(responses=[tc_response, tc_response, fallback_response])
        settings = _make_settings(max_steps=2)
        agent = ResearchAgent(provider=provider, registry=registry, settings=settings)

        events = await _collect_events(agent, "Loop forever")

        assert provider.chat.await_count == 3
        assert provider.chat.await_args_list[-1].kwargs["tools"] is None
        assert events[-2].type == "final_answer"
        assert events[-2].data["content"] == "Fallback summary."
        assert events[-2].data["limit_reached"] is True
        assert events[-1].type == "done"
        assert events[-1].data["status"] == "limit_reached"

    async def test_tool_timeout_recovery(self) -> None:
        registry = ToolRegistry()

        @registry.register
        async def slow_tool() -> str:
            await asyncio.sleep(0.5)
            return "too late"

        tc_response = LLMResponse(
            content=None,
            tool_calls=[ToolCall(id="c_slow", name="slow_tool", arguments={})],
            model="mock-model",
            raw_message={
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "c_slow",
                        "type": "function",
                        "function": {"name": "slow_tool", "arguments": "{}"},
                    }
                ],
            },
        )
        final_response = LLMResponse(content="Recovered after timeout.", model="mock-model")
        provider = _make_provider(responses=[tc_response, final_response])
        settings = _make_settings(tool_timeout_seconds=0.05)
        agent = ResearchAgent(provider=provider, registry=registry, settings=settings)

        events = await _collect_events(agent, "Run slow tool")

        tool_result_event = next(e for e in events if e.type == "tool_result")
        assert tool_result_event.data["is_error"] is True
        result_payload = json.loads(tool_result_event.data["result"])
        assert result_payload["error"] == "timeout"
        assert events[-2].data["content"] == "Recovered after timeout."
        assert events[-1].data["status"] == "completed"

    async def test_tool_exception_recovery(self) -> None:
        fake_registry = SimpleNamespace(
            to_openai_tools=lambda: [
                {"type": "function", "function": {"name": "boom", "parameters": {}}}
            ],
            execute=AsyncMock(side_effect=RuntimeError("boom failed")),
        )
        tc_response = LLMResponse(
            content=None,
            tool_calls=[ToolCall(id="c_boom", name="boom", arguments={})],
            model="mock-model",
            raw_message={
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "c_boom",
                        "type": "function",
                        "function": {"name": "boom", "arguments": "{}"},
                    }
                ],
            },
        )
        final_response = LLMResponse(content="Recovered from error.", model="mock-model")
        provider = _make_provider(responses=[tc_response, final_response])
        agent = ResearchAgent(provider=provider, registry=fake_registry, settings=_make_settings())

        events = await _collect_events(agent, "Trigger tool error")

        tool_result_event = next(e for e in events if e.type == "tool_result")
        assert tool_result_event.data["is_error"] is True
        result_payload = json.loads(tool_result_event.data["result"])
        assert result_payload["error"] == "RuntimeError"
        assert "boom failed" in result_payload["message"]
        assert events[-2].data["content"] == "Recovered from error."
        assert events[-1].data["status"] == "completed"

    async def test_llm_exception_emits_error_and_done(self) -> None:
        provider = _make_provider(side_effect=ConnectionError("LLM offline"))
        agent = ResearchAgent(provider=provider, registry=ToolRegistry(), settings=_make_settings())

        events = await _collect_events(agent, "Hello?")

        assert [e.type for e in events] == ["thinking", "error", "done"]
        assert "LLM offline" in events[1].data["error"]
        assert events[2].data["status"] == "error"
