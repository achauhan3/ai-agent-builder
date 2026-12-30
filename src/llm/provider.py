"""OpenAI-compatible LLM provider wrapper.

Why wrap the OpenAI SDK instead of calling it directly inside the agent loop?
1. **Swappability**: The agent loop only depends on our small ``LLMResponse``
   and ``ToolCall`` models, so swapping between LM Studio, Ollama, vLLM, or a
   hosted OpenAI-compatible API only requires changing ``base_url`` and ``model``.
2. **Resilience with local models**: Smaller local models occasionally emit
   malformed JSON for tool arguments. Parsing defensively keeps the loop alive
   so the agent can observe the error and recover.
3. **Testability**: Passing a fake ``client`` makes unit tests fast, offline,
   and deterministic.
"""

from __future__ import annotations

import json
from typing import Any

from openai import AsyncOpenAI
from pydantic import BaseModel, Field


class ToolCall(BaseModel):
    """A single structured tool invocation requested by the LLM."""

    id: str
    name: str
    arguments: dict[str, Any]


class LLMResponse(BaseModel):
    """Normalized response returned by :class:`LLMProvider.chat`."""

    content: str | None = None
    tool_calls: list[ToolCall] = Field(default_factory=list)
    model: str
    raw_message: dict[str, Any] = Field(default_factory=dict)
    usage: dict[str, int] | None = None


def _parse_tool_arguments(raw_args: str | dict[str, Any] | None) -> tuple[dict[str, Any], str]:
    """Safely parse tool call arguments into a dictionary.

    Returns a tuple of ``(parsed_arguments, raw_json_string)``. If a model
    produces invalid JSON or a non-object JSON value, we preserve the raw text
    along with ``_parse_error`` rather than raising an unhandled exception.
    """
    if isinstance(raw_args, dict):
        return raw_args, json.dumps(raw_args)

    raw_str = "" if raw_args is None else str(raw_args)
    if not raw_str.strip():
        return {}, "{}"

    try:
        parsed = json.loads(raw_str)
    except json.JSONDecodeError as exc:
        return {"_raw": raw_str, "_parse_error": str(exc)}, raw_str

    if not isinstance(parsed, dict):
        return {
            "_raw": raw_str,
            "_parse_error": f"Expected JSON object for tool arguments, got {type(parsed).__name__}",
        }, raw_str

    return parsed, raw_str


class LLMProvider:
    """Async client for any OpenAI-compatible chat completions endpoint."""

    def __init__(
        self,
        base_url: str,
        api_key: str = "lm-studio",
        default_model: str = "local-model",
        timeout: float = 180.0,
        max_retries: int = 1,
        client: Any | None = None,
    ) -> None:
        self.base_url = base_url
        self.api_key = api_key
        self.default_model = default_model
        self.timeout = timeout
        self.max_retries = max_retries
        self.client: Any = (
            client
            if client is not None
            else AsyncOpenAI(
                base_url=base_url,
                api_key=api_key,
                timeout=timeout,
                max_retries=max_retries,
            )
        )

    async def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        model: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        """Send a chat completion request and normalize the first choice.

        ``messages`` follows the standard OpenAI role/content format. When
        ``tools`` is provided, the model may choose to return one or more
        ``tool_calls`` instead of (or in addition to) a text reply.
        """
        active_model = model or self.default_model
        request_kwargs: dict[str, Any] = {
            "model": active_model,
            "messages": messages,
        }
        if tools:
            request_kwargs["tools"] = tools
        if temperature is not None:
            request_kwargs["temperature"] = temperature
        if max_tokens is not None:
            request_kwargs["max_tokens"] = max_tokens

        completion = await self.client.chat.completions.create(**request_kwargs)
        choice = completion.choices[0]
        message = choice.message

        content: str | None = getattr(message, "content", None)
        raw_tool_calls = getattr(message, "tool_calls", None) or []

        parsed_tool_calls: list[ToolCall] = []
        serialized_tool_calls: list[dict[str, Any]] = []
        for idx, tc in enumerate(raw_tool_calls):
            tc_id = getattr(tc, "id", None) or f"call_{idx}"
            function_obj = getattr(tc, "function", None)
            name = getattr(function_obj, "name", "") if function_obj is not None else ""
            raw_args = (
                getattr(function_obj, "arguments", "{}") if function_obj is not None else "{}"
            )
            args_dict, raw_args_str = _parse_tool_arguments(raw_args)

            parsed_tool_calls.append(ToolCall(id=tc_id, name=name, arguments=args_dict))
            serialized_tool_calls.append(
                {
                    "id": tc_id,
                    "type": "function",
                    "function": {
                        "name": name,
                        "arguments": raw_args_str,
                    },
                }
            )

        raw_message: dict[str, Any] = {
            "role": "assistant",
            "content": content,
        }
        if serialized_tool_calls:
            raw_message["tool_calls"] = serialized_tool_calls

        usage_obj = getattr(completion, "usage", None)
        usage: dict[str, int] | None = None
        if usage_obj is not None:
            usage = {
                "prompt_tokens": int(getattr(usage_obj, "prompt_tokens", 0) or 0),
                "completion_tokens": int(getattr(usage_obj, "completion_tokens", 0) or 0),
                "total_tokens": int(getattr(usage_obj, "total_tokens", 0) or 0),
            }

        response_model = getattr(completion, "model", None) or active_model
        return LLMResponse(
            content=content,
            tool_calls=parsed_tool_calls,
            model=response_model,
            raw_message=raw_message,
            usage=usage,
        )

    async def list_models(self) -> list[str]:
        """Query the endpoint for available model IDs and return them sorted.

        Exceptions are intentionally propagated so callers can distinguish
        between an unreachable server and a server with zero loaded models.
        """
        response = await self.client.models.list()
        data = getattr(response, "data", None) or []
        return sorted(model.id for model in data if getattr(model, "id", None))

    async def health_check(self) -> dict[str, Any]:
        """Check endpoint reachability without raising exceptions."""
        try:
            models = await self.list_models()
            return {
                "ok": True,
                "base_url": self.base_url,
                "models": models,
                "error": None,
            }
        except Exception as exc:
            return {
                "ok": False,
                "base_url": self.base_url,
                "models": [],
                "error": str(exc),
            }
