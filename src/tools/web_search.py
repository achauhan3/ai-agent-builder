"""Free DuckDuckGo web search tool (no API key required).

Wraps the ``ddgs`` client with input validation, result clamping, and
structured error handling so the agent always receives predictable JSON.
"""

from __future__ import annotations

from typing import Any

try:
    from ddgs import DDGS
except ImportError:  # pragma: no cover - fallback for older package name
    from duckduckgo_search import DDGS


def search_web(query: str, max_results: int = 5) -> dict[str, Any]:
    """Search the web and return normalized result dictionaries.

    Args:
        query: Non-empty search query string.
        max_results: Desired number of results, clamped between 1 and 10.

    Returns:
        Dictionary containing ``query``, ``results`` (list of dicts with
        ``title``, ``url``, ``snippet``), ``count``, and optionally ``error``.
    """
    cleaned_query = query.strip() if isinstance(query, str) else ""
    if not cleaned_query:
        return {
            "query": query,
            "results": [],
            "count": 0,
            "error": "Search query must not be empty.",
        }

    clamped_max = max(1, min(int(max_results), 10))

    try:
        with DDGS() as ddgs:
            raw_results = list(ddgs.text(cleaned_query, max_results=clamped_max))
    except Exception as exc:
        return {
            "query": cleaned_query,
            "results": [],
            "count": 0,
            "error": str(exc),
        }

    results: list[dict[str, str]] = []
    for item in raw_results:
        if not isinstance(item, dict):
            continue
        results.append(
            {
                "title": str(item.get("title", "")).strip(),
                "url": str(item.get("href") or item.get("url") or "").strip(),
                "snippet": str(item.get("body") or item.get("snippet") or "").strip(),
            }
        )

    return {
        "query": cleaned_query,
        "results": results,
        "count": len(results),
    }
