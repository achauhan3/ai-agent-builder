"""PydanticAI-powered agent engine for framework comparison.

Demonstrates how the same research assistant and tool registry plug into
PydanticAI's typed ``Agent`` runtime. Because PydanticAI's model class names
have evolved across releases (``OpenAIModel`` vs ``OpenAIChatModel``), model
construction is isolated in a small helper that handles those API differences
gracefully.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

from src.agent.events import AgentEvent
from src.agent.loop import SYSTEM_PROMPT
from src.config import Settings, get_settings
from src.engines.base import AgentEngine
from src.llm.provider import LLMProvider
from src.memory.conversation import BaseMemory, InMemoryConversation


def _build_openai_model(model_name: str, base_url: str, api_key: str) -> Any:
    """Create a PydanticAI OpenAI-compatible model across library versions."""
    # PydanticAI >= 0.0.49+ / 1.x uses OpenAIChatModel + OpenAIProvider.
    try:
        from pydantic_ai.models.openai import OpenAIChatModel
        from pydantic_ai.providers.openai import OpenAIProvider

        provider = OpenAIProvider(base_url=base_url, api_key=api_key)
        return OpenAIChatModel(model_name, provider=provider)
    except ImportError:
        pass

    # Earlier PydanticAI releases exposed OpenAIModel with OpenAIProvider.
    try:
        from pydantic_ai.models.openai import OpenAIModel
        from pydantic_ai.providers.openai import OpenAIProvider

        provider = OpenAIProvider(base_url=base_url, api_key=api_key)
        return OpenAIModel(model_name, provider=provider)
    except (ImportError, TypeError):
        pass

    # Legacy PydanticAI releases accepted base_url/api_key directly on OpenAIModel.
    from pydantic_ai.models.openai import OpenAIModel

    return OpenAIModel(model_name, base_url=base_url, api_key=api_key)


def _extract_tool_events(result: Any, engine_name: str) -> list[AgentEvent]:
    """Best-effort extraction of ``tool_call`` / ``tool_result`` events from a run."""
    events: list[AgentEvent] = []
    all_messages_fn = getattr(result, "all_messages", None)
    if not callable(all_messages_fn):
        return events

    try:
        messages = all_messages_fn()
    except Exception:
        return events

    step = 0
    for msg in messages:
        parts = getattr(msg, "parts", None) or []
        for part in parts:
            part_kind = getattr(part, "part_kind", "")
            if part_kind == "tool-call":
                step += 1
                args = getattr(part, "args", {})
                if hasattr(part, "args_as_dict"):
                    try:
                        args = part.args_as_dict()
                    except Exception:
                        pass
                events.append(
                    AgentEvent(
                        type="tool_call",
                        step=step,
                        data={
                            "engine": engine_name,
                            "id": getattr(part, "tool_call_id", f"call_{step}"),
                            "name": getattr(part, "tool_name", "unknown"),
                            "arguments": args if isinstance(args, dict) else {"_raw": str(args)},
                        },
                    )
                )
            elif part_kind == "tool-return":
                content = getattr(part, "content", "")
                result_str = content if isinstance(content, str) else str(content)
                events.append(
                    AgentEvent(
                        type="tool_result",
                        step=max(step, 1),
                        data={
                            "engine": engine_name,
                            "id": getattr(part, "tool_call_id", f"call_{max(step, 1)}"),
                            "name": getattr(part, "tool_name", "unknown"),
                            "result": result_str,
                            "preview": result_str[:300],
                            "is_error": False,
                        },
                    )
                )
    return events


class PydanticAIEngine(AgentEngine):
    """Agent engine backed by ``pydantic_ai.Agent``."""

    name = "pydantic_ai"
    description = "Typed agent runtime powered by PydanticAI (OpenAI-compatible endpoint)."

    def __init__(
        self,
        provider: LLMProvider,
        registry: Any,
        settings: Settings | None = None,
        system_prompt: str | None = None,
        agent_override: Any | None = None,
    ) -> None:
        self.provider = provider
        self.registry = registry
        self.settings = settings or get_settings()
        self.system_prompt = system_prompt or SYSTEM_PROMPT
        self._agent_override = agent_override

    def _create_agent(self, active_model: str) -> Any:
        """Instantiate a PydanticAI ``Agent`` and register tools from ``self.registry``."""
        from pydantic_ai import Agent

        model = _build_openai_model(
            model_name=active_model,
            base_url=self.settings.llm_base_url,
            api_key=self.settings.llm_api_key,
        )
        agent = Agent(model=model, system_prompt=self.system_prompt)

        if self.registry is not None:
            for tool_name in self.registry.list_names():
                spec = self.registry.get(tool_name)
                if spec is None:
                    continue
                try:
                    agent.tool_plain(
                        spec.fn,
                        name=spec.name,
                        description=spec.description,
                    )
                except TypeError:
                    agent.tool_plain(spec.fn)

        return agent

    async def run(
        self,
        user_message: str,
        memory: BaseMemory | None = None,
        model: str | None = None,
    ) -> AsyncIterator[AgentEvent]:
        """Run the PydanticAI agent and emit normalized :class:`AgentEvent` items."""
        conversation = memory if memory is not None else InMemoryConversation()
        conversation.add_message("user", user_message)
        active_model = model or self.provider.default_model

        yield AgentEvent(
            type="thinking",
            step=1,
            data={
                "engine": self.name,
                "message": f"Running PydanticAI agent with {active_model}...",
            },
        )

        try:
            agent = (
                self._agent_override
                if self._agent_override is not None
                else self._create_agent(active_model)
            )
            result = await agent.run(user_message)
        except Exception as exc:
            yield AgentEvent(
                type="error",
                step=1,
                data={
                    "engine": self.name,
                    "message": f"PydanticAI run failed: {exc}",
                    "error": str(exc),
                },
            )
            yield AgentEvent(
                type="done",
                step=1,
                data={"status": "error", "engine": self.name},
            )
            return

        tool_events = _extract_tool_events(result, engine_name=self.name)
        for event in tool_events:
            yield event

        steps_used = max(
            1,
            sum(1 for e in tool_events if e.type == "tool_call"),
        )

        raw_output = getattr(result, "output", None)
        if raw_output is None:
            raw_output = getattr(result, "data", "")
        answer = raw_output if isinstance(raw_output, str) else str(raw_output)

        conversation.add_message("assistant", answer)

        yield AgentEvent(
            type="final_answer",
            step=steps_used,
            data={
                "content": answer,
                "model": active_model,
                "steps_used": steps_used,
                "engine": self.name,
            },
        )
        yield AgentEvent(
            type="done",
            step=steps_used,
            data={"status": "completed", "engine": self.name},
        )
