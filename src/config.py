"""Application configuration loaded from environment variables and `.env`.

Uses `pydantic-settings` so every setting is type-checked, has a sensible
local-first default (configured for LM Studio), and can be overridden via
environment variables without editing code.
"""

from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed runtime settings for the research assistant agent."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Multi-model, local-first LLM settings (defaults to LM Studio)
    llm_base_url: str = "http://localhost:1234/v1"
    llm_api_key: str = "lm-studio"
    llm_model: str = "local-model"
    llm_timeout_seconds: float = 180.0
    llm_max_retries: int = 1

    # Agent loop & tool guardrails
    max_steps: int = 6
    tool_timeout_seconds: float = 30.0
    max_fetch_chars: int = 8000
    max_search_results: int = 5
    llm_temperature: float = 0.2
    llm_max_tokens: int = 2048

    # v2: Persistent storage, RAG, engine selection & tracing
    data_dir: str = "data"
    sqlite_db_path: str = "data/agent.db"
    chroma_dir: str = "data/chroma"
    knowledge_dir: str = "data/knowledge"
    embedding_model: str = "all-MiniLM-L6-v2"
    rag_chunk_size: int = 800
    rag_chunk_overlap: int = 120
    rag_top_k: int = 4
    memory_backend: Literal["in_memory", "sqlite"] = "sqlite"
    agent_engine: Literal["scratch", "multi_agent", "langgraph", "pydantic_ai"] = "scratch"
    enable_tracing: bool = True

    # Web server binding
    host: str = "127.0.0.1"
    port: int = 8000


@lru_cache
def get_settings() -> Settings:
    """Return a cached singleton `Settings` instance.

    Call `get_settings.cache_clear()` in tests after changing env vars.
    """
    return Settings()
