"""Tool wrapper exposing local ChromaDB document retrieval to the agent."""

from __future__ import annotations

from typing import Any

from src.rag.vector_store import VectorRAGStore
from src.tools.registry import ToolRegistry


def register_rag_tools(
    registry: ToolRegistry,
    store: VectorRAGStore,
    default_top_k: int = 4,
) -> None:
    """Register the ``search_documents`` tool backed by ``VectorRAGStore``.

    Args:
        registry: Target ``ToolRegistry`` where the tool will be exposed.
        store: Backing ``VectorRAGStore`` instance.
        default_top_k: Default number of matching chunks to return per query.
    """

    @registry.register(
        name="search_documents",
        description=(
            "Search locally indexed PDF, Markdown, and text documents using semantic "
            "vector similarity and return the most relevant chunks with source metadata."
        ),
    )
    def search_documents(query: str, top_k: int = default_top_k) -> dict[str, Any]:
        """Search indexed local documents for chunks relevant to ``query``."""
        try:
            results = store.search(query=query, top_k=top_k)
            return {
                "query": query,
                "results": results,
                "count": len(results),
            }
        except Exception as exc:
            return {
                "query": query,
                "results": [],
                "count": 0,
                "error": str(exc),
            }
