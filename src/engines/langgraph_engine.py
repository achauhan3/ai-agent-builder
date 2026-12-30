"""LangGraph-powered ReAct agent engine.

Expresses the same ``agent <-> tools`` loop as :class:`ResearchAgent` using a
LangGraph ``StateGraph`` with two nodes (``"agent"`` and ``"tools"``) and a
conditional edge that loops while the model requests tool calls and
``step < max_steps``.

Because the graph nodes call our own :class:`LLMProvider` and tool ``registry``,
this engine works identically against LM Studio and offline mocked providers in
unit tests.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator
from typing import Any, TypedDict

from src.agent.events import AgentEvent
from src.agent.loop import _FALLBACK_SUMMARY_INSTRUCTION, SYSTEM_PROMPT
from src.config import Settings, get_settings
from src.engines.base import AgentEngine
from src.llm.provider import LLMProvider, ToolCall
from src.memory.conversation import BaseMemory, InMemoryConversation


class _GraphState(TypedDict):
    """State passed between the LangGraph ``agent`` and ``tools`` nodes."""

    messages: list[dict[str, Any]]
    step: int
    pending_tool_calls: list[ToolCall]
    final_content: str | None
    model: str
    usage: dict[str, int] | None
    error: str | None
    events: list[AgentEvent]


class LangGraphEngine(AgentEngine):
    """Agent engine implemented with ``langgraph.graph.StateGraph``."""

    name = "langgraph"
    description = "StateGraph-based ReAct loop powered by LangGraph (agent <-> tools edges)."

    def __init__(
        self,
        provider: LLMProvider,
        registry: Any,
        settings: Settings | None = None,
        system_prompt: str | None = None,
    ) -> None:
        self.provider = provider
        self.registry = registry
        self.settings = settings or get_settings()
        self.system_prompt = system_prompt or SYSTEM_PROMPT

    def _build_graph(
        self,
        active_model: str,
        tools: list[dict[str, Any]],
    ) -> Any:
        """Construct and compile the LangGraph ``StateGraph``."""
        from langgraph.graph import END, StateGraph

        max_steps = self.settings.max_steps
        provider = self.provider
        registry = self.registry
        settings = self.settings
        engine_name = self.name

        async def agent_node(state: _GraphState) -> dict[str, Any]:
            step = state["step"] + 1
            node_events = [
                AgentEvent(
                    type="thinking",
                    step=step,
                    data={
                        "engine": engine_name,
                        "message": f"Step {step}: reasoning with {active_model}...",
                    },
                )
            ]

            try:
                response = await provider.chat(
                    messages=state["messages"],
                    tools=tools or None,
                    model=active_model,
                    temperature=settings.llm_temperature,
                    max_tokens=settings.llm_max_tokens,
                )
            except Exception as exc:
                node_events.append(
                    AgentEvent(
                        type="error",
                        step=step,
                        data={
                            "engine": engine_name,
                            "message": f"LLM request failed: {exc}",
                            "error": str(exc),
                        },
                    )
                )
                return {
                    "step": step,
                    "pending_tool_calls": [],
                    "final_content": None,
                    "error": str(exc),
                    "events": node_events,
                }

            if not response.tool_calls:
                return {
                    "step": step,
                    "pending_tool_calls": [],
                    "final_content": response.content or "",
                    "model": response.model,
                    "usage": response.usage,
                    "error": None,
                    "events": node_events,
                }

            updated_messages = [*state["messages"], response.raw_message]
            return {
                "messages": updated_messages,
                "step": step,
                "pending_tool_calls": list(response.tool_calls),
                "final_content": None,
                "model": response.model,
                "usage": response.usage,
                "error": None,
                "events": node_events,
            }

        async def tools_node(state: _GraphState) -> dict[str, Any]:
            step = state["step"]
            updated_messages = list(state["messages"])
            node_events: list[AgentEvent] = []

            for tc in state["pending_tool_calls"]:
                node_events.append(
                    AgentEvent(
                        type="tool_call",
                        step=step,
                        data={
                            "engine": engine_name,
                            "id": tc.id,
                            "name": tc.name,
                            "arguments": tc.arguments,
                        },
                    )
                )

                t0 = time.perf_counter()
                is_error = False
                try:
                    result_raw = await asyncio.wait_for(
                        registry.execute(tc.name, tc.arguments),
                        timeout=settings.tool_timeout_seconds,
                    )
                    result_str = (
                        result_raw if isinstance(result_raw, str) else json.dumps(result_raw)
                    )
                except TimeoutError:
                    is_error = True
                    result_str = json.dumps(
                        {
                            "error": "timeout",
                            "tool": tc.name,
                            "message": (
                                f"Tool '{tc.name}' timed out after "
                                f"{settings.tool_timeout_seconds}s."
                            ),
                        }
                    )
                except Exception as exc:
                    is_error = True
                    result_str = json.dumps(
                        {
                            "error": type(exc).__name__,
                            "tool": tc.name,
                            "message": str(exc),
                        }
                    )

                duration_ms = round((time.perf_counter() - t0) * 1000, 1)
                node_events.append(
                    AgentEvent(
                        type="tool_result",
                        step=step,
                        data={
                            "engine": engine_name,
                            "id": tc.id,
                            "name": tc.name,
                            "result": result_str,
                            "preview": result_str[:300],
                            "duration_ms": duration_ms,
                            "is_error": is_error,
                        },
                    )
                )
                updated_messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "name": tc.name,
                        "content": result_str,
                    }
                )

            return {
                "messages": updated_messages,
                "pending_tool_calls": [],
                "events": node_events,
            }

        def should_continue(state: _GraphState) -> str:
            if state["error"] is not None:
                return END
            if state["pending_tool_calls"] and state["step"] < max_steps:
                return "tools"
            return END

        graph = StateGraph(_GraphState)
        graph.add_node("agent", agent_node)
        graph.add_node("tools", tools_node)
        graph.set_entry_point("agent")
        graph.add_conditional_edges("agent", should_continue, {"tools": "tools", END: END})
        graph.add_edge("tools", "agent")
        return graph.compile()

    async def run(
        self,
        user_message: str,
        memory: BaseMemory | None = None,
        model: str | None = None,
    ) -> AsyncIterator[AgentEvent]:
        """Run the compiled LangGraph workflow and stream :class:`AgentEvent` items."""
        conversation = memory if memory is not None else InMemoryConversation()
        conversation.add_message("user", user_message)

        active_model = model or self.provider.default_model
        tools = self.registry.to_openai_tools() if self.registry is not None else []

        try:
            compiled = self._build_graph(active_model=active_model, tools=tools)
        except Exception as exc:
            yield AgentEvent(
                type="error",
                step=0,
                data={
                    "engine": self.name,
                    "message": f"LangGraph is unavailable: {exc}",
                    "error": str(exc),
                },
            )
            yield AgentEvent(
                type="done",
                step=0,
                data={"status": "error", "engine": self.name},
            )
            return

        initial_state: _GraphState = {
            "messages": [
                {"role": "system", "content": self.system_prompt},
                *conversation.get_messages(),
            ],
            "step": 0,
            "pending_tool_calls": [],
            "final_content": None,
            "model": active_model,
            "usage": None,
            "error": None,
            "events": [],
        }

        final_state: _GraphState = initial_state
        try:
            async for chunk in compiled.astream(initial_state):
                for node_output in chunk.values():
                    if not isinstance(node_output, dict):
                        continue
                    for event in node_output.get("events", []):
                        yield event
                    final_state = {**final_state, **node_output}  # type: ignore[assignment]
        except Exception as exc:
            yield AgentEvent(
                type="error",
                step=final_state["step"],
                data={
                    "engine": self.name,
                    "message": f"LangGraph execution failed: {exc}",
                    "error": str(exc),
                },
            )
            yield AgentEvent(
                type="done",
                step=final_state["step"],
                data={"status": "error", "engine": self.name},
            )
            return

        if final_state["error"] is not None:
            yield AgentEvent(
                type="done",
                step=final_state["step"],
                data={"status": "error", "engine": self.name},
            )
            return

        # Completed cleanly with a final text response.
        if final_state["final_content"] is not None:
            answer = final_state["final_content"]
            conversation.add_message("assistant", answer)
            yield AgentEvent(
                type="final_answer",
                step=final_state["step"],
                data={
                    "content": answer,
                    "model": final_state["model"],
                    "usage": final_state["usage"],
                    "steps_used": final_state["step"],
                    "engine": self.name,
                },
            )
            yield AgentEvent(
                type="done",
                step=final_state["step"],
                data={"status": "completed", "engine": self.name},
            )
            return

        # Hit max_steps with pending tool calls and no final answer: run no-tools fallback.
        fallback_messages = [
            *final_state["messages"],
            {"role": "user", "content": _FALLBACK_SUMMARY_INSTRUCTION},
        ]
        final_model = final_state["model"]
        try:
            fallback_response = await self.provider.chat(
                messages=fallback_messages,
                tools=None,
                model=active_model,
                temperature=self.settings.llm_temperature,
                max_tokens=self.settings.llm_max_tokens,
            )
            summary = fallback_response.content or ""
            final_model = fallback_response.model
        except Exception as exc:
            summary = (
                "### Summary Unavailable\n\n"
                f"Reached the maximum of {self.settings.max_steps} reasoning steps, and the final "
                f"synthesis request failed: {exc}"
            )

        conversation.add_message("assistant", summary)
        yield AgentEvent(
            type="final_answer",
            step=final_state["step"],
            data={
                "content": summary,
                "model": final_model,
                "steps_used": final_state["step"],
                "engine": self.name,
                "limit_reached": True,
            },
        )
        yield AgentEvent(
            type="done",
            step=final_state["step"],
            data={"status": "limit_reached", "engine": self.name},
        )
