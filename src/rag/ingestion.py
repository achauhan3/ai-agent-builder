"""Document loading and text chunking utilities for local RAG ingestion.

Supports plain text (``.txt``), Markdown (``.md``), and PDF (``.pdf``) files.
Text is split along natural boundaries (paragraphs, newlines, sentences, and
whitespace) with configurable overlap so retrieval keeps surrounding context.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

SUPPORTED_EXTENSIONS = {".pdf", ".md", ".txt"}


class DocumentChunk(BaseModel):
    """A single chunk extracted from an ingested document."""

    id: str
    text: str
    source: str
    chunk_index: int
    metadata: dict[str, Any] = Field(default_factory=dict)


def load_text_from_file(path: Path) -> str:
    """Read raw text from a supported document file.

    Args:
        path: Path to a ``.pdf``, ``.md``, or ``.txt`` file.

    Returns:
        Extracted text content.

    Raises:
        ValueError: If the file extension is not in ``SUPPORTED_EXTENSIONS``.
    """
    extension = path.suffix.lower()
    if extension not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise ValueError(
            f"Unsupported file extension '{extension or 'none'}'. Supported types: {supported}."
        )

    if extension == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n\n".join(text.strip() for text in pages if text.strip())

    return path.read_text(encoding="utf-8", errors="replace")


def _find_split_point(text: str, start: int, end: int) -> int:
    """Choose the cleanest boundary before ``end`` within ``text[start:end]``."""
    window = text[start:end]
    # Prefer paragraph, then line, then sentence, then whitespace boundaries
    # located in the latter half of the window so chunks stay well-sized.
    min_offset = len(window) // 2
    for separator in ("\n\n", "\n", ". ", "! ", "? ", "; ", " "):
        idx = window.rfind(separator, min_offset)
        if idx != -1:
            return start + idx + len(separator)
    return end


def chunk_text(
    text: str,
    chunk_size: int = 800,
    chunk_overlap: int = 120,
) -> list[str]:
    """Split text into overlapping chunks along natural boundaries.

    Args:
        text: Input document text.
        chunk_size: Target maximum character length per chunk.
        chunk_overlap: Number of overlapping characters between adjacent chunks.

    Returns:
        List of non-empty, whitespace-trimmed text chunks.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer.")

    cleaned = text.strip()
    if not cleaned:
        return []

    overlap = max(0, min(chunk_overlap, chunk_size - 1))
    chunks: list[str] = []
    start = 0
    length = len(cleaned)

    while start < length:
        end = min(start + chunk_size, length)
        if end < length:
            split_at = _find_split_point(cleaned, start, end)
        else:
            split_at = length

        chunk = cleaned[start:split_at].strip()
        if chunk:
            chunks.append(chunk)

        if split_at >= length:
            break

        next_start = max(split_at - overlap, start + 1)
        # Advance past leading whitespace so the next chunk starts cleanly.
        while next_start < length and cleaned[next_start].isspace():
            next_start += 1
        start = next_start

    return chunks


def ingest_file(
    path: Path,
    chunk_size: int = 800,
    chunk_overlap: int = 120,
    source_name: str | None = None,
) -> list[DocumentChunk]:
    """Load, hash, and chunk a document into ``DocumentChunk`` records.

    Args:
        path: Path to the document to ingest.
        chunk_size: Maximum characters per chunk.
        chunk_overlap: Character overlap between consecutive chunks.
        source_name: Optional logical source label (defaults to ``path.name``).

    Returns:
        Ordered list of ``DocumentChunk`` models with stable IDs and metadata.
    """
    file_path = Path(path)
    raw_text = load_text_from_file(file_path)
    file_hash = hashlib.sha256(file_path.read_bytes()).hexdigest()
    source = source_name or file_path.name
    extension = file_path.suffix.lower()

    texts = chunk_text(raw_text, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    return [
        DocumentChunk(
            id=f"{source}:{file_hash[:8]}:{idx}",
            text=chunk_str,
            source=source,
            chunk_index=idx,
            metadata={
                "source": source,
                "chunk_index": idx,
                "file_hash": file_hash,
                "extension": extension,
            },
        )
        for idx, chunk_str in enumerate(texts)
    ]
