"""Offline unit tests for the OpenAI-compatible LLMProvider wrapper."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock

from src.llm.provider import LLMProvider


def _make_completion(
    content: str | None = None,
    tool_calls: list[SimpleNamespace] | None = None,
    model: str = "test-model",
    usage: SimpleNamespace | None = None,
) -> SimpleNamespace:
    message = SimpleNamespace(content=content, tool_calls=tool_calls or [])
    choice = SimpleNamespace(message=message)
    return SimpleNamespace(choices=[choice], model=model, usage=usage)


def _make_mock_client(
    create_side_effect=None,
    create_return_value=None,
    list_side_effect=None,
    list_return_value=None,
) -> SimpleNamespace:
    create = AsyncMock(side_effect=create_side_effect, return_value=create_return_value)
    list_fn = AsyncMock(side_effect=list_side_effect, return_value=list_return_value)
    return SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create)),
        models=SimpleNamespace(list=list_fn),
    )


class TestLLMProviderChat:
    """Verify chat completion normalization across text, tool calls, and errors."""

    async def test_plain_text_response(self) -> None:
        completion = _make_completion(
            content="Hello from mock LLM.",
            model="qwen2.5-7b-instruct",
            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15),
        )
        client = _make_mock_client(create_return_value=completion)
        provider = LLMProvider(
            base_url="http://localhost:1234/v1",
            default_model="local-model",
            client=client,
        )

        response = await provider.chat(
            messages=[{"role": "user", "content": "Hi"}],
            temperature=0.3,
            max_tokens=128,
        )

        assert response.content == "Hello from mock LLM."
        assert response.tool_calls == []
        assert response.model == "qwen2.5-7b-instruct"
        assert response.usage == {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
        assert response.raw_message == {"role": "assistant", "content": "Hello from mock LLM."}
        client.chat.completions.create.assert_awaited_once_with(
            model="local-model",
            messages=[{"role": "user", "content": "Hi"}],
            temperature=0.3,
            max_tokens=128,
        )

    async def test_valid_json_tool_calls(self) -> None:
        tc = SimpleNamespace(
            id="call_abc",
            function=SimpleNamespace(
                name="web_search",
                arguments='{"query": "python asyncio", "max_results": 3}',
            ),
        )
        completion = _make_completion(content=None, tool_calls=[tc], model="local-model")
        client = _make_mock_client(create_return_value=completion)
        provider = LLMProvider(base_url="http://localhost:1234/v1", client=client)

        tools = [{"type": "function", "function": {"name": "web_search", "parameters": {}}}]
        response = await provider.chat(
            messages=[{"role": "user", "content": "Search python asyncio"}],
            tools=tools,
        )

        assert response.content is None
        assert len(response.tool_calls) == 1
        assert response.tool_calls[0].id == "call_abc"
        assert response.tool_calls[0].name == "web_search"
        assert response.tool_calls[0].arguments == {"query": "python asyncio", "max_results": 3}
        assert response.raw_message["tool_calls"][0]["function"]["name"] == "web_search"
        assert client.chat.completions.create.await_args.kwargs["tools"] == tools

    async def test_malformed_json_tool_arguments_records_parse_error(self) -> None:
        tc_bad_json = SimpleNamespace(
            id="call_bad",
            function=SimpleNamespace(name="web_search", arguments="{not valid json"),
        )
        tc_non_object = SimpleNamespace(
            id="call_list",
            function=SimpleNamespace(name="web_search", arguments='["a", "b"]'),
        )
        completion = _make_completion(content=None, tool_calls=[tc_bad_json, tc_non_object])
        client = _make_mock_client(create_return_value=completion)
        provider = LLMProvider(base_url="http://localhost:1234/v1", client=client)

        response = await provider.chat(messages=[{"role": "user", "content": "test"}])

        assert len(response.tool_calls) == 2

        bad_args = response.tool_calls[0].arguments
        assert "_parse_error" in bad_args
        assert bad_args["_raw"] == "{not valid json"

        list_args = response.tool_calls[1].arguments
        assert "_parse_error" in list_args
        assert "JSON object" in list_args["_parse_error"]
        assert list_args["_raw"] == '["a", "b"]'


class TestLLMProviderHealthCheck:
    """Verify health_check reports reachability and errors cleanly."""

    async def test_health_check_ok(self) -> None:
        models_payload = SimpleNamespace(
            data=[
                SimpleNamespace(id="z-model"),
                SimpleNamespace(id="a-model"),
            ]
        )
        client = _make_mock_client(list_return_value=models_payload)
        provider = LLMProvider(base_url="http://localhost:1234/v1", client=client)

        status = await provider.health_check()

        assert status["ok"] is True
        assert status["base_url"] == "http://localhost:1234/v1"
        assert status["models"] == ["a-model", "z-model"]
        assert status["error"] is None

    async def test_health_check_unreachable(self) -> None:
        client = _make_mock_client(list_side_effect=ConnectionError("Connection refused"))
        provider = LLMProvider(base_url="http://localhost:1234/v1", client=client)

        status = await provider.health_check()

        assert status["ok"] is False
        assert status["base_url"] == "http://localhost:1234/v1"
        assert status["models"] == []
        assert "Connection refused" in status["error"]
