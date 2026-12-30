"""Tests for application configuration and in-memory conversation storage."""

from __future__ import annotations

from src.config import Settings, get_settings
from src.memory.conversation import InMemoryConversation


class TestSettings:
    """Verify default configuration values and environment overrides."""

    def test_defaults(self, monkeypatch) -> None:
        env_keys = [
            "LLM_BASE_URL",
            "LLM_API_KEY",
            "LLM_MODEL",
            "LLM_TIMEOUT_SECONDS",
            "LLM_MAX_RETRIES",
            "MAX_STEPS",
            "TOOL_TIMEOUT_SECONDS",
            "MAX_FETCH_CHARS",
            "MAX_SEARCH_RESULTS",
            "LLM_TEMPERATURE",
            "LLM_MAX_TOKENS",
            "HOST",
            "PORT",
        ]
        for key in env_keys:
            monkeypatch.delenv(key, raising=False)

        settings = Settings(_env_file=None)

        assert settings.llm_base_url == "http://localhost:1234/v1"
        assert settings.llm_api_key == "lm-studio"
        assert settings.llm_model == "local-model"
        assert settings.llm_timeout_seconds == 180.0
        assert settings.llm_max_retries == 1
        assert settings.max_steps == 6
        assert settings.tool_timeout_seconds == 30.0
        assert settings.max_fetch_chars == 8000
        assert settings.max_search_results == 5
        assert settings.llm_temperature == 0.2
        assert settings.llm_max_tokens == 2048
        assert settings.host == "127.0.0.1"
        assert settings.port == 8000

    def test_env_overrides(self, monkeypatch) -> None:
        monkeypatch.setenv("LLM_BASE_URL", "http://localhost:11434/v1")
        monkeypatch.setenv("LLM_API_KEY", "test-key")
        monkeypatch.setenv("LLM_MODEL", "qwen2.5:7b")
        monkeypatch.setenv("MAX_STEPS", "10")
        monkeypatch.setenv("TOOL_TIMEOUT_SECONDS", "30.5")
        monkeypatch.setenv("MAX_FETCH_CHARS", "4000")
        monkeypatch.setenv("MAX_SEARCH_RESULTS", "8")
        monkeypatch.setenv("LLM_TEMPERATURE", "0.7")
        monkeypatch.setenv("LLM_MAX_TOKENS", "1024")
        monkeypatch.setenv("HOST", "0.0.0.0")
        monkeypatch.setenv("PORT", "9000")

        settings = Settings(_env_file=None)

        assert settings.llm_base_url == "http://localhost:11434/v1"
        assert settings.llm_api_key == "test-key"
        assert settings.llm_model == "qwen2.5:7b"
        assert settings.max_steps == 10
        assert settings.tool_timeout_seconds == 30.5
        assert settings.max_fetch_chars == 4000
        assert settings.max_search_results == 8
        assert settings.llm_temperature == 0.7
        assert settings.llm_max_tokens == 1024
        assert settings.host == "0.0.0.0"
        assert settings.port == 9000

    def test_get_settings_cache_clear(self, monkeypatch) -> None:
        get_settings.cache_clear()
        try:
            monkeypatch.setenv("LLM_MODEL", "model-a")
            assert get_settings().llm_model == "model-a"

            monkeypatch.setenv("LLM_MODEL", "model-b")
            # Still cached until cleared
            assert get_settings().llm_model == "model-a"

            get_settings.cache_clear()
            assert get_settings().llm_model == "model-b"
        finally:
            get_settings.cache_clear()


class TestInMemoryConversation:
    """Verify message storage, isolation, clearing, and sliding-window trimming."""

    def test_add_and_get_messages(self) -> None:
        memory = InMemoryConversation()
        memory.add_message("user", "Hello")
        memory.add_message("assistant", "Hi there!", name="helper")

        messages = memory.get_messages()
        assert messages == [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi there!", "name": "helper"},
        ]

    def test_shallow_copy_isolation(self) -> None:
        memory = InMemoryConversation()
        memory.add_message("user", "Original")

        returned = memory.get_messages()
        returned[0]["content"] = "Mutated"
        returned.append({"role": "assistant", "content": "Injected"})

        assert memory.get_messages() == [{"role": "user", "content": "Original"}]

    def test_clear(self) -> None:
        memory = InMemoryConversation()
        memory.add_message("user", "First")
        memory.add_message("assistant", "Second")
        memory.clear()

        assert memory.get_messages() == []

    def test_max_messages_trimming(self) -> None:
        memory = InMemoryConversation(max_messages=3)
        for i in range(5):
            memory.add_message("user", f"msg-{i}")

        assert [m["content"] for m in memory.get_messages()] == ["msg-2", "msg-3", "msg-4"]

    def test_max_messages_zero_keeps_empty(self) -> None:
        memory = InMemoryConversation(max_messages=0)
        memory.add_message("user", "ignored")

        assert memory.get_messages() == []

    def test_max_messages_none_unbounded(self) -> None:
        memory = InMemoryConversation(max_messages=None)
        for i in range(50):
            memory.add_message("user", f"msg-{i}")

        assert len(memory.get_messages()) == 50
