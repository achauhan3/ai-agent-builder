"""Offline unit tests for ToolRegistry, web_search, and web_fetch."""

from __future__ import annotations

import json
from unittest.mock import patch

import httpx
import pytest

from src.tools.registry import ToolRegistry
from src.tools.web_fetch import fetch_web_page, validate_url
from src.tools.web_search import search_web


class TestToolRegistry:
    """Verify registration, schema generation, execution, and error handling."""

    def test_register_without_and_with_args(self) -> None:
        registry = ToolRegistry()

        @registry.register
        def greet(name: str, excited: bool = False) -> str:
            """Greet a user."""
            return f"Hello {name}{'!' if excited else '.'}"

        @registry.register(name="add_numbers", description="Add two numbers.")
        def add(a: int, b: float = 1.5, tags: list[str] | None = None) -> dict:
            return {"sum": a + b, "tags": tags or []}

        assert registry.list_names() == ["greet", "add_numbers"]

        schemas = {item["function"]["name"]: item for item in registry.to_openai_tools()}

        greet_fn = schemas["greet"]["function"]
        assert greet_fn["description"] == "Greet a user."
        assert greet_fn["parameters"]["properties"]["name"] == {"type": "string"}
        assert greet_fn["parameters"]["properties"]["excited"] == {
            "type": "boolean",
            "default": False,
        }
        assert greet_fn["parameters"]["required"] == ["name"]

        add_fn = schemas["add_numbers"]["function"]
        assert add_fn["description"] == "Add two numbers."
        assert add_fn["parameters"]["properties"]["a"] == {"type": "integer"}
        assert add_fn["parameters"]["properties"]["b"] == {"type": "number", "default": 1.5}
        assert add_fn["parameters"]["properties"]["tags"]["type"] == "array"
        assert add_fn["parameters"]["properties"]["tags"]["items"] == {"type": "string"}
        assert add_fn["parameters"]["required"] == ["a"]

    async def test_execute_sync_and_async_tools(self) -> None:
        registry = ToolRegistry()

        @registry.register
        def sync_echo(text: str) -> dict[str, str]:
            return {"echo": text}

        @registry.register
        async def async_upper(text: str) -> str:
            return text.upper()

        sync_out = await registry.execute("sync_echo", {"text": "hello"})
        assert json.loads(sync_out) == {"echo": "hello"}

        async_out = await registry.execute("async_upper", {"text": "hello"})
        assert async_out == "HELLO"

    async def test_execute_unknown_tool_error(self) -> None:
        registry = ToolRegistry()
        raw = await registry.execute("does_not_exist", {})
        payload = json.loads(raw)
        assert "Unknown tool" in payload["error"]
        assert payload["available_tools"] == []

    async def test_execute_parse_error_handling(self) -> None:
        registry = ToolRegistry()

        @registry.register
        def dummy(x: int) -> int:
            return x

        raw = await registry.execute(
            "dummy",
            {"_raw": "{bad", "_parse_error": "Expecting property name"},
        )
        payload = json.loads(raw)
        assert "Failed to parse arguments" in payload["error"]
        assert "Expecting property name" in payload["error"]


class TestValidateUrl:
    """Verify strict http/https URL validation."""

    @pytest.mark.parametrize(
        "url",
        [
            "http://example.com",
            "https://example.com/path?q=1#top",
        ],
    )
    def test_accepts_http_and_https(self, url: str) -> None:
        valid, reason = validate_url(url)
        assert valid is True
        assert reason is None

    @pytest.mark.parametrize(
        "url",
        [
            "file:///etc/passwd",
            "ftp://example.com/file.txt",
            "javascript:alert(1)",
            "",
            "   ",
        ],
    )
    def test_rejects_disallowed_or_empty_urls(self, url: str) -> None:
        valid, reason = validate_url(url)
        assert valid is False
        assert isinstance(reason, str) and reason


class TestSearchWeb:
    """Verify DuckDuckGo wrapper behavior without network access."""

    def test_blank_query_returns_error(self) -> None:
        result = search_web("   ")
        assert result["results"] == []
        assert result["count"] == 0
        assert "empty" in result["error"].lower()

    def test_mocked_ddgs_returns_normalized_results(self) -> None:
        fake_rows = [
            {
                "title": " Example Title ",
                "href": "https://example.com/page",
                "body": "Snippet text here.",
            },
            {
                "title": "Second",
                "url": "https://example.org/2",
                "snippet": "Fallback keys work too.",
            },
        ]

        class FakeDDGS:
            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

            def text(self, query: str, max_results: int = 5):
                assert query == "agent loop"
                assert max_results == 2
                return fake_rows

        with patch("src.tools.web_search.DDGS", FakeDDGS):
            result = search_web(" agent loop ", max_results=2)

        assert result["query"] == "agent loop"
        assert result["count"] == 2
        assert result["results"] == [
            {
                "title": "Example Title",
                "url": "https://example.com/page",
                "snippet": "Snippet text here.",
            },
            {
                "title": "Second",
                "url": "https://example.org/2",
                "snippet": "Fallback keys work too.",
            },
        ]
        assert "error" not in result

    def test_ddgs_exception_recovery(self) -> None:
        class FailingDDGS:
            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

            def text(self, query: str, max_results: int = 5):
                raise RuntimeError("Rate limited")

        with patch("src.tools.web_search.DDGS", FailingDDGS):
            result = search_web("python")

        assert result["results"] == []
        assert result["count"] == 0
        assert "Rate limited" in result["error"]


class TestFetchWebPage:
    """Verify web page fetching using httpx.MockTransport."""

    async def test_invalid_url_rejected(self) -> None:
        result = await fetch_web_page("file:///etc/hosts")
        assert result["url"] == "file:///etc/hosts"
        assert "error" in result

    async def test_html_extraction_with_bs4_fallback_and_truncation(self) -> None:
        html = (
            "<html><head><title>Sample Page</title></head>"
            "<body><script>ignore()</script>"
            "<article><h1>Heading</h1><p>This is clean extracted body text.</p></article>"
            "</body></html>"
        )

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                headers={"content-type": "text/html; charset=utf-8"},
                text=html,
            )

        real_async_client = httpx.AsyncClient

        def mock_client_factory(**kwargs):
            kwargs["transport"] = httpx.MockTransport(handler)
            return real_async_client(**kwargs)

        with (
            patch("src.tools.web_fetch.httpx.AsyncClient", side_effect=mock_client_factory),
            patch("src.tools.web_fetch.trafilatura.extract", return_value=None),
        ):
            result = await fetch_web_page("https://example.com/article", max_chars=20)

        assert "error" not in result
        assert result["url"] == "https://example.com/article"
        assert result["title"] == "Sample Page"
        assert result["truncated"] is True
        assert result["chars"] == 20
        assert len(result["content"]) == 20
        assert "ignore()" not in result["content"]

    async def test_binary_content_type_rejected(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                headers={"content-type": "application/octet-stream"},
                content=b"\x89PNG\r\n\x1a\n",
            )

        real_async_client = httpx.AsyncClient

        def mock_client_factory(**kwargs):
            kwargs["transport"] = httpx.MockTransport(handler)
            return real_async_client(**kwargs)

        with patch("src.tools.web_fetch.httpx.AsyncClient", side_effect=mock_client_factory):
            result = await fetch_web_page("https://example.com/image.bin")

        assert "error" in result
        assert "application/octet-stream" in result["error"]
