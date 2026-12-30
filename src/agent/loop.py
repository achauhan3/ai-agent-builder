"""The core ReAct-style agent loop.

An AI agent differs from a single LLM prompt because it runs inside a loop:

1. Send the conversation + available tool definitions to the LLM.
2. If the LLM replies with text only, we are done—return the final answer.
3. If the LLM asks to call one or more tools, execute them safely with
   timeouts, append their results back into the working message list, and repeat.
4. Enforce a ``max_steps`` ceiling so the agent can never loop forever; if the
   ceiling is reached, ask the model for one final summary *without* tools.

Every transition yields an :class:`AgentEvent` so callers can stream progress
live to a web UI, CLI, or test harness.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator
from typing import Any

from src.agent.events import AgentEvent
from src.config import Settings, get_settings
from src.llm.provider import LLMProvider
from src.memory.conversation import BaseMemory, InMemoryConversation

SYSTEM_PROMPT = """You are a helpful, accurate research and productivity AI assistant.

Guidelines:
- Use the `web_search` tool to discover up-to-date facts, documentation, news, or sources
  whenever a question requires current or factual information.
- Use the `web_fetch` tool to read promising URLs returned by `web_search` when you need deeper
  details before answering.
- Do not fabricate URLs, facts, or quotes. Only cite sources you actually retrieved in this session.
- Always produce a **structured Markdown summary** (with clear headings and concise bullet points
  where helpful) that includes **clickable source URLs/citations** formatted as `[Title](URL)`.
- If tools return errors or insufficient data, explain what happened clearly and give the best
  honest answer possible.
"""

_FALLBACK_SUMMARY_INSTRUCTION = (
    "You have reached the maximum number of research steps. "
    "Using ONLY the information already gathered above, write the best possible "
    "structured Markdown summary with clickable source citations formatted as `[Title](URL)`. "
    "Do not attempt to call any more tools."
)


class ResearchAgent:
    """Orchestrates multi-step reasoning and tool execution over an LLM."""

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

    async def run(
        self,
        user_message: str,
        memory: BaseMemory | None = None,
        model: str | None = None,
    ) -> AsyncIterator[AgentEvent]:
        """Run the agent loop for ``user_message`` and stream :class:`AgentEvent` items.

        The persistent ``memory`` stores only the conversational turns (user
        questions and final assistant answers). Intermediate tool calls and
        tool outputs stay in a per-run ``working_messages`` scratchpad so future
        turns remain compact and clean.
        """
        conversation = memory if memory is not None else InMemoryConversation()
        conversation.add_message("user", user_message)

        active_model = model or self.provider.default_model
        tools = self.registry.to_openai_tools() if self.registry is not None else []
        working_messages: list[dict[str, Any]] = [
            {"role": "system", "content": self.system_prompt},
            *conversation.get_messages(),
        ]

        for step in range(1, self.settings.max_steps + 1):
            yield AgentEvent(
                type="thinking",
                step=step,
                data={"message": f"Step {step}: reasoning with {active_model}..."},
            )

            try:
                response = await self.provider.chat(
                    messages=working_messages,
                    tools=tools or None,
                    model=active_model,
                    temperature=self.settings.llm_temperature,
                    max_tokens=self.settings.llm_max_tokens,
                )
            except Exception as exc:
                err_text = str(exc)
                if "timed out" in err_text.lower() or "timeout" in type(exc).__name__.lower():
                    msg = (
                        f"LLM request timed out after {self.settings.llm_timeout_seconds:g}s. "
                        "Increase LLM_TIMEOUT_SECONDS in .env or try a smaller/faster model "
                        "in LM Studio."
                    )
                else:
                    msg = f"LLM request failed: {exc}"
                yield AgentEvent(
                    type="error",
                    step=step,
                    data={"message": msg, "error": err_text},
                )
                yield AgentEvent(type="done", step=step, data={"status": "error"})
                return

            if not response.tool_calls:
                answer = response.content or ""
                conversation.add_message("assistant", answer)
                yield AgentEvent(
                    type="final_answer",
                    step=step,
                    data={
                        "content": answer,
                        "model": response.model,
                        "usage": response.usage,
                        "steps_used": step,
                    },
                )
                yield AgentEvent(type="done", step=step, data={"status": "completed"})
                return

            # Append the assistant's tool-call turn before attaching tool outputs.
            working_messages.append(response.raw_message)

            for tc in response.tool_calls:
                yield AgentEvent(
                    type="tool_call",
                    step=step,
                    data={"id": tc.id, "name": tc.name, "arguments": tc.arguments},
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
                        "id": tc.id,
                        "name": tc.name,
                        "result": result_str,
                        "preview": result_str[:300],
                        "duration_ms": duration_ms,
                        "is_error": is_error,
                    },
                )

                working_messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "name": tc.name,
                        "content": result_str,
                    }
                )

        # Max steps exhausted: run one final synthesis pass without tools.
        working_messages.append({"role": "user", "content": _FALLBACK_SUMMARY_INSTRUCTION})
        final_model = active_model
        try:
            fallback_response = await self.provider.chat(
                messages=working_messages,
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
            step=self.settings.max_steps,
            data={
                "content": summary,
                "model": final_model,
                "steps_used": self.settings.max_steps,
                "limit_reached": True,
            },
        )
        yield AgentEvent(
            type="done",
            step=self.settings.max_steps,
            data={"status": "limit_reached"},
        )
