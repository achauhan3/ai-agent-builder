"""Application configuration powered by Pydantic Settings.

AI agents rely on several runtime knobs—where the LLM server lives, which model
to call, how many reasoning steps are allowed before stopping, and how long a
tool may run before timing out. Centralizing those knobs in a single typed
settings object makes the agent easy to configure via environment variables or a
local ``.env`` file while keeping sensible defaults for local-first models
(such as LM Studio, Ollama, or vLLM).
"""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed runtime configuration loaded from environment variables and ``.env``."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # OpenAI-compatible LLM endpoint (defaults match a local LM Studio server).
    llm_base_url: str = "http://localhost:1234/v1"
    llm_api_key: str = "lm-studio"
    llm_model: str = "local-model"

    # Agent loop safety and execution guardrails.
    max_steps: int = 6
    tool_timeout_seconds: float = 15.0

    # Tool-specific limits to keep prompts compact and responses fast.
    max_fetch_chars: int = 8000
    max_search_results: int = 5

    # Default model sampling parameters.
    llm_temperature: float = 0.2
    llm_max_tokens: int = 2048

    # Web server binding defaults.
    host: str = "127.0.0.1"
    port: int = 8000


@lru_cache
def get_settings() -> Settings:
    """Return a cached singleton ``Settings`` instance.

    Caching avoids re-reading and re-validating ``.env`` on every request.
    In tests you can call ``get_settings.cache_clear()`` after changing env vars.
    """
    return Settings()
