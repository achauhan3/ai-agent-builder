"""3-stage Multi-Agent Orchestrator: Planner -> Researcher -> Writer.

Separating planning, tool-using research, and final writing into distinct LLM
roles keeps prompts focused and makes the reasoning pipeline easier to inspect:

1. **Planner**: Decomposes the user's question into a concise 3–4 step plan.
2. **Researcher**: Runs a bounded tool-calling loop guided by the plan to
   collect real evidence from web/RAG/note tools.
3. **Writer**: Synthesizes the gathered findings into a polished Markdown
   summary with clickable source citations.

Every emitted :class:`AgentEvent` sets ``data["agent"]`` to ``"planner"``,
``"researcher"``, or ``"writer"`` so streaming UIs can highlight the active role.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator
from typing import Any

from src.agent.events import AgentEvent
from src.config import Settings, get_settings
from src.engines.base import AgentEngine
from src.llm.provider import LLMProvider
from src.memory.conversation import BaseMemory, InMemoryConversation

PLANNER_SYSTEM_PROMPT = (
    "You are a research planning specialist. Given a user question, produce a concise "
    "numbered research plan with 3 to 4 actionable steps or sub-queries. "
    "Do not answer the question yet and do not call tools. Output only the numbered plan."
)

RESEARCHER_SYSTEM_PROMPT = (
    "You are a thorough research assistant executing a research plan. "
    "Use the available tools (such as web_search, web_fetch, search_documents, or notes) "
    "to gather accurate facts and real URLs/sources for each step of the plan. "
    "Never fabricate URLs, facts, or quotes. Once you have gathered sufficient evidence, "
    "reply with a concise bullet list of key findings and their exact source URLs."
)

WRITER_SYSTEM_PROMPT = (
    "You are a technical writer producing the final answer for the user. "
    "Using ONLY the original question, the research plan, and the gathered findings below, "
    "write a polished, structured Markdown summary with clear headings and concise bullet "
    "points. Include clickable source citations formatted as `[Title](URL)` for every URL "
    "actually present in the findings. Do not invent citations or facts."
)


class MultiAgentOrchestrator(AgentEngine):
    """Runs a sequential Planner -> Researcher -> Writer agent pipeline."""

    name = "multi_agent"
    description = "3-stage Planner -> Researcher -> Writer pipeline with role-attributed events."

    def __init__(
        self,
        provider: LLMProvider,
        registry: Any,
        settings: Settings | None = None,
    ) -> None:
        self.provider = provider
        self.registry = registry
        self.settings = settings or get_settings()

    async def run(
        self,
        user_message: str,
        memory: BaseMemory | None = None,
        model: str | None = None,
    ) -> AsyncIterator[AgentEvent]:
        """Execute Planner, Researcher, and Writer stages, streaming events."""
        conversation = memory if memory is not None else InMemoryConversation()
        conversation.add_message("user", user_message)

        active_model = model or self.provider.default_model
        tools = self.registry.to_openai_tools() if self.registry is not None else []
        history = conversation.get_messages()

        # --- Stage 1: Planner ---
        planner_messages: list[dict[str, Any]] = [
            {"role": "system", "content": PLANNER_SYSTEM_PROMPT},
            *history,
        ]
        try:
            plan_response = await self.provider.chat(
                messages=planner_messages,
                tools=None,
                model=active_model,
                temperature=self.settings.llm_temperature,
                max_tokens=self.settings.llm_max_tokens,
            )
            plan_text = (plan_response.content or "").strip()
        except Exception as exc:
            yield AgentEvent(
                type="error",
                step=0,
                data={
                    "agent": "planner",
                    "engine": self.name,
                    "message": f"Planner request failed: {exc}",
                    "error": str(exc),
                },
            )
            yield AgentEvent(
                type="done",
                step=0,
                data={"status": "error", "engine": self.name},
            )
            return

        yield AgentEvent(
            type="thinking",
            step=0,
            data={
                "agent": "planner",
                "engine": self.name,
                "message": plan_text or "Research plan created.",
                "plan": plan_text,
            },
        )

        # --- Stage 2: Researcher ---
        research_prompt = (
            f"User question:\n{user_message}\n\n"
            f"Research plan:\n{plan_text or '(No plan provided; research directly.)'}\n\n"
            "Execute the plan using available tools and collect verified findings and sources."
        )
        research_messages: list[dict[str, Any]] = [
            {"role": "system", "content": RESEARCHER_SYSTEM_PROMPT},
            {"role": "user", "content": research_prompt},
        ]

        findings: list[str] = []
        steps_used = 0
        for step in range(1, self.settings.max_steps + 1):
            steps_used = step
            yield AgentEvent(
                type="thinking",
                step=step,
                data={
                    "agent": "researcher",
                    "engine": self.name,
                    "message": f"Step {step}: researching with {active_model}...",
                },
            )

            try:
                response = await self.provider.chat(
                    messages=research_messages,
                    tools=tools or None,
                    model=active_model,
                    temperature=self.settings.llm_temperature,
                    max_tokens=self.settings.llm_max_tokens,
                )
            except Exception as exc:
                yield AgentEvent(
                    type="error",
                    step=step,
                    data={
                        "agent": "researcher",
                        "engine": self.name,
                        "message": f"Researcher LLM request failed: {exc}",
                        "error": str(exc),
                    },
                )
                yield AgentEvent(
                    type="done",
                    step=step,
                    data={"status": "error", "engine": self.name},
                )
                return

            if not response.tool_calls:
                if response.content and response.content.strip():
                    findings.append(response.content.strip())
                break

            research_messages.append(response.raw_message)

            for tc in response.tool_calls:
                yield AgentEvent(
                    type="tool_call",
                    step=step,
                    data={
                        "agent": "researcher",
                        "engine": self.name,
                        "id": tc.id,
                        "name": tc.name,
                        "arguments": tc.arguments,
                    },
                )

                t0 = time.perf_counter()
                is_error = False
                try:
                    result_raw = await asyncio.wait_for(
                        self.registry.execute(tc.name, tc.arguments),
                        timeout=self.settings.tool_timeout_seconds,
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
                                f"{self.settings.tool_timeout_seconds}s."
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

                yield AgentEvent(
                    type="tool_result",
                    step=step,
                    data={
                        "agent": "researcher",
                        "engine": self.name,
                        "id": tc.id,
                        "name": tc.name,
                        "result": result_str,
                        "preview": result_str[:300],
                        "duration_ms": duration_ms,
                        "is_error": is_error,
                    },
                )

                findings.append(
                    f"[Tool: {tc.name} | Args: {json.dumps(tc.arguments)}]\n{result_str}"
                )
                research_messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "name": tc.name,
                        "content": result_str,
                    }
                )

        # --- Stage 3: Writer ---
        writer_step = steps_used + 1
        yield AgentEvent(
            type="thinking",
            step=writer_step,
            data={
                "agent": "writer",
                "engine": self.name,
                "message": f"Synthesizing final answer with {active_model}...",
            },
        )

        gathered_text = "\n\n".join(findings) if findings else "(No external findings gathered.)"
        writer_messages: list[dict[str, Any]] = [
            {"role": "system", "content": WRITER_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"Original question:\n{user_message}\n\n"
                    f"Research plan:\n{plan_text or '(None)'}\n\n"
                    f"Gathered findings:\n{gathered_text}\n\n"
                    "Write the final structured Markdown summary with clickable source citations."
                ),
            },
        ]

        try:
            writer_response = await self.provider.chat(
                messages=writer_messages,
                tools=None,
                model=active_model,
                temperature=self.settings.llm_temperature,
                max_tokens=self.settings.llm_max_tokens,
            )
        except Exception as exc:
            yield AgentEvent(
                type="error",
                step=writer_step,
                data={
                    "agent": "writer",
                    "engine": self.name,
                    "message": f"Writer request failed: {exc}",
                    "error": str(exc),
                },
            )
            yield AgentEvent(
                type="done",
                step=writer_step,
                data={"status": "error", "engine": self.name},
            )
            return

        answer = writer_response.content or ""
        conversation.add_message("assistant", answer)

        yield AgentEvent(
            type="final_answer",
            step=writer_step,
            data={
                "content": answer,
                "model": writer_response.model,
                "usage": writer_response.usage,
                "steps_used": steps_used,
                "engine": self.name,
                "plan": plan_text,
                "agent": "writer",
            },
        )
        yield AgentEvent(
            type="done",
            step=writer_step,
            data={"status": "completed", "engine": self.name},
        )
