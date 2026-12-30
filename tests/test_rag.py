"""Offline unit tests for RAG ingestion, ChromaDB VectorRAGStore, and RAG tools."""

from __future__ import annotations

import json

import pytest

from src.rag.ingestion import chunk_text, ingest_file
from src.rag.vector_store import VectorRAGStore
from src.tools.rag_tools import register_rag_tools
from src.tools.registry import ToolRegistry

_VOCAB = ["rag", "vector", "chroma", "sqlite", "memory", "python", "fastapi", "agent"]


def _fake_embed(texts: list[str]) -> list[list[float]]:
    """Deterministic bag-of-keywords embedding function (zero network/model downloads)."""
    vectors: list[list[float]] = []
    for text in texts:
        lower = text.lower()
        vec = [float(lower.count(word)) for word in _VOCAB]
        vec.append(0.001)  # Avoid zero vectors for cosine similarity.
        vectors.append(vec)
    return vectors


class TestIngestion:
    """Verify chunking overlap and file ingestion across supported extensions."""

    def test_chunk_text_overlap_and_non_empty(self) -> None:
        paragraph = " ".join(f"sentence-{i} about agents." for i in range(40))
        chunks = chunk_text(paragraph, chunk_size=120, chunk_overlap=30)

        assert len(chunks) > 2
        assert all(chunk.strip() for chunk in chunks)
        assert all(len(chunk) <= 120 for chunk in chunks)

        # Adjacent chunks should share overlapping text.
        overlap_found = False
        for first, second in zip(chunks, chunks[1:], strict=False):
            tail_words = first.split()[-2:]
            if any(word in second for word in tail_words):
                overlap_found = True
                break
        assert overlap_found is True

    def test_chunk_text_blank_and_invalid_size(self) -> None:
        assert chunk_text("   \n\t  ") == []
        with pytest.raises(ValueError):
            chunk_text("hello", chunk_size=0)

    def test_ingest_file_md_and_txt(self, tmp_path) -> None:
        md_file = tmp_path / "guide.md"
        md_file.write_text(
            "# RAG Guide\n\nVector search retrieves relevant chunks.",
            encoding="utf-8",
        )
        txt_file = tmp_path / "notes.txt"
        txt_file.write_text("SQLite provides lightweight local persistence.", encoding="utf-8")

        md_chunks = ingest_file(md_file, chunk_size=200, chunk_overlap=20)
        txt_chunks = ingest_file(txt_file, chunk_size=200, chunk_overlap=20)

        assert len(md_chunks) == 1
        assert md_chunks[0].source == "guide.md"
        assert md_chunks[0].metadata["extension"] == ".md"
        assert md_chunks[0].chunk_index == 0
        assert "file_hash" in md_chunks[0].metadata

        assert len(txt_chunks) == 1
        assert txt_chunks[0].source == "notes.txt"
        assert txt_chunks[0].metadata["extension"] == ".txt"

    def test_ingest_file_unsupported_extension_raises(self, tmp_path) -> None:
        bad_file = tmp_path / "malware.exe"
        bad_file.write_bytes(b"binary-data")

        with pytest.raises(ValueError, match="Unsupported file extension"):
            ingest_file(bad_file)


class TestVectorRAGStore:
    """Verify ChromaDB-backed VectorRAGStore with a deterministic fake embedder."""

    def _make_store(self, tmp_path) -> VectorRAGStore:
        return VectorRAGStore(
            persist_dir=str(tmp_path / "chroma"),
            collection_name="test_docs",
            embedding_model="fake-offline",
            chunk_size=120,
            chunk_overlap=20,
            embed_fn=_fake_embed,
        )

    def test_empty_collection_search_and_stats(self, tmp_path) -> None:
        store = self._make_store(tmp_path)

        assert store.search("rag") == []
        assert store.list_sources() == []
        assert store.stats() == {
            "total_chunks": 0,
            "sources": 0,
            "embedding_model": "fake-offline",
            "persist_dir": str(tmp_path / "chroma"),
        }

    def test_index_search_reindex_and_delete(self, tmp_path) -> None:
        store = self._make_store(tmp_path)

        rag_doc = tmp_path / "rag.md"
        rag_doc.write_text(
            "RAG uses vector embeddings in Chroma to power agent retrieval.",
            encoding="utf-8",
        )
        sql_doc = tmp_path / "sqlite.txt"
        sql_doc.write_text(
            "SQLite memory stores persistent Python chat sessions in SQLite.",
            encoding="utf-8",
        )

        res_1 = store.index_file(rag_doc)
        res_2 = store.index_file(sql_doc)
        assert res_1 == {"source": "rag.md", "chunks_indexed": 1}
        assert res_2 == {"source": "sqlite.txt", "chunks_indexed": 1}

        sources = store.list_sources()
        assert sources == [
            {"source": "rag.md", "chunk_count": 1},
            {"source": "sqlite.txt", "chunk_count": 1},
        ]

        rag_hits = store.search("rag vector chroma", top_k=2)
        assert len(rag_hits) == 2
        assert rag_hits[0]["source"] == "rag.md"
        assert rag_hits[0]["score"] > rag_hits[1]["score"]

        # Re-indexing the same source replaces old chunks cleanly.
        rag_doc.write_text(
            "Updated RAG content about FastAPI and agent workflows.",
            encoding="utf-8",
        )
        store.index_file(rag_doc)
        assert store.stats()["total_chunks"] == 2
        assert store.stats()["sources"] == 2
        updated_hits = store.search("fastapi", top_k=1)
        assert updated_hits[0]["source"] == "rag.md"
        assert "Updated RAG content" in updated_hits[0]["text"]

        deleted = store.delete_source("rag.md")
        assert deleted == 1
        assert store.delete_source("rag.md") == 0
        assert store.list_sources() == [{"source": "sqlite.txt", "chunk_count": 1}]
        assert store.stats()["total_chunks"] == 1


class TestRAGTools:
    """Verify search_documents registration and execution."""

    async def test_search_documents_tool(self, tmp_path) -> None:
        store = VectorRAGStore(
            persist_dir=str(tmp_path / "chroma_tools"),
            collection_name="tool_docs",
            embedding_model="fake-offline",
            embed_fn=_fake_embed,
        )
        doc = tmp_path / "agent.txt"
        doc.write_text("FastAPI serves streaming agent events with Python.", encoding="utf-8")
        store.index_file(doc)

        registry = ToolRegistry()
        register_rag_tools(registry, store, default_top_k=3)

        assert registry.list_names() == ["search_documents"]
        raw = await registry.execute("search_documents", {"query": "fastapi agent"})
        payload = json.loads(raw)

        assert payload["query"] == "fastapi agent"
        assert payload["count"] == 1
        assert payload["results"][0]["source"] == "agent.txt"
