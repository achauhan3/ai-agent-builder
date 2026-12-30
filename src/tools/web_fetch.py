"""Async web page fetching and readable-text extraction tool.

Validates URLs strictly to ``http``/``https``, rejects binary responses,
extracts main readable content with ``trafilatura`` (falling back to
``BeautifulSoup``), and truncates output to keep LLM context bounded.
"""

from __future__ import annotations

import re
from typing import Any
from urllib.parse import urlparse

import httpx
import trafilatura
from bs4 import BeautifulSoup

USER_AGENT = "AI-Agent-Builder/0.1 (Local Research Assistant)"
ALLOWED_SCHEMES = {"http", "https"}
ALLOWED_CONTENT_TYPES = {
    "text/html",
    "text/plain",
    "application/xhtml+xml",
    "application/json",
}
_HTML_CONTENT_TYPES = {"text/html", "application/xhtml+xml"}
_REMOVED_TAGS = ("script", "style", "nav", "footer", "header")


def validate_url(url: str) -> tuple[bool, str | None]:
    """Validate that a URL uses http/https and includes a hostname.

    Args:
        url: Candidate URL string.

    Returns:
        ``(True, None)`` if valid, otherwise ``(False, error_message)``.
    """
    if not isinstance(url, str) or not url.strip():
        return False, "URL must be a non-empty string."

    cleaned = url.strip()
    if any(ch.isspace() for ch in cleaned):
        return False, "URL must not contain whitespace."

    parsed = urlparse(cleaned)
    scheme = parsed.scheme.lower()
    if scheme not in ALLOWED_SCHEMES:
        return (
            False,
            f"Unsupported URL scheme '{parsed.scheme or 'none'}'. Only http and https are allowed.",
        )

    if not parsed.hostname:
        return False, "URL must include a valid hostname."

    return True, None


def _extract_title(html: str) -> str:
    """Return the document ``<title>`` text if present."""
    soup = BeautifulSoup(html, "html.parser")
    if soup.title and soup.title.string:
        return soup.title.string.strip()
    return ""


def _fallback_extract_text(html: str) -> str:
    """Extract visible text from HTML after stripping boilerplate tags."""
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup.find_all(_REMOVED_TAGS):
        tag.decompose()
    raw_text = soup.get_text(separator="\n", strip=True)
    return re.sub(r"\n{3,}", "\n\n", raw_text).strip()


def _extract_readable_text(html: str) -> tuple[str, str]:
    """Extract ``(title, content)`` from an HTML document."""
    title = _extract_title(html)
    extracted = trafilatura.extract(html, include_links=False, include_tables=True)
    if extracted and extracted.strip():
        text = re.sub(r"\n{3,}", "\n\n", extracted).strip()
    else:
        text = _fallback_extract_text(html)
    return title, text


async def fetch_web_page(
    url: str,
    max_chars: int = 8000,
    timeout: float = 15.0,
) -> dict[str, Any]:
    """Fetch a web page and return extracted readable text.

    Args:
        url: Full ``http`` or ``https`` URL to retrieve.
        max_chars: Maximum number of characters returned in ``content``.
        timeout: Request timeout in seconds.

    Returns:
        On success: ``{"url", "title", "content", "chars", "truncated"}``.
        On failure: ``{"url", "error"}``.
    """
    is_valid, reason = validate_url(url)
    if not is_valid:
        return {"url": url, "error": reason or "Invalid URL."}

    cleaned_url = url.strip()
    headers = {"User-Agent": USER_AGENT}

    try:
        async with httpx.AsyncClient(
            follow_redirects=True,
            timeout=timeout,
            headers=headers,
        ) as client:
            response = await client.get(cleaned_url)
            response.raise_for_status()
    except httpx.TimeoutException:
        return {"url": cleaned_url, "error": f"Request timed out after {timeout}s."}
    except httpx.HTTPStatusError as exc:
        return {
            "url": str(exc.request.url),
            "error": f"HTTP {exc.response.status_code}: {exc.response.reason_phrase}",
        }
    except httpx.RequestError as exc:
        return {"url": cleaned_url, "error": f"Request failed: {exc}"}
    except Exception as exc:
        return {"url": cleaned_url, "error": str(exc)}

    final_url = str(response.url)
    content_type_header = response.headers.get("content-type", "")
    media_type = content_type_header.split(";", 1)[0].strip().lower()

    if media_type and media_type not in ALLOWED_CONTENT_TYPES:
        return {
            "url": final_url,
            "error": f"Unsupported content type: {media_type}. Only text responses are allowed.",
        }

    if media_type in _HTML_CONTENT_TYPES or not media_type:
        title, text = _extract_readable_text(response.text)
    else:
        title = ""
        text = response.text.strip()

    limit = max(0, int(max_chars))
    truncated = len(text) > limit
    if truncated:
        text = text[:limit]

    return {
        "url": final_url,
        "title": title,
        "content": text,
        "chars": len(text),
        "truncated": truncated,
    }
