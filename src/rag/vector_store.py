"""Local ChromaDB vector store with lazy sentence-transformers embeddings.

Both ``sentence_transformers`` and ``chromadb`` are imported lazily so module
import is instant and offline unit tests can inject a lightweight ``embed_fn``.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

from src.rag.ingestion import SUPPORTED_EXTENSIONS, ingest_file


class SentenceTransformerEmbedder:
    """Callable wrapper that lazily loads a ``SentenceTransformer`` model."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        self.model_name = model_name
        self._model: Any = None

    def _load(self) -> Any:
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
        return self._model

    def __call__(self, texts: list[str]) -> list[list[float]]:
        """Encode a batch of strings into embedding vectors."""
        if not texts:
            return []
        model = self._load()
        embeddings = model.encode(texts, show_progress_bar=False)
        if hasattr(embeddings, "tolist"):
            return embeddings.tolist()
        return [list(map(float, vec)) for vec in embeddings]


class VectorRAGStore:
    """Persistent cosine-similarity vector store backed by ChromaDB."""

    def __init__(
        self,
        persist_dir: str = "data/chroma",
        collection_name: str = "research_docs",
        embedding_model: str = "all-MiniLM-L6-v2",
        chunk_size: int = 800,
        chunk_overlap: int = 120,
        embed_fn: Callable[[list[str]], list[list[float]]] | None = None,
    ) -> None:
        self.persist_dir = persist_dir
        self.collection_name = collection_name
        self.embedding_model = embedding_model
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self._embed_fn: Callable[[list[str]], list[list[float]]] = (
            embed_fn if embed_fn is not None else SentenceTransformerEmbedder(embedding_model)
        )
        self._client: Any = None
        self._collection: Any = None

    def _get_collection(self) -> Any:
        """Lazily initialize the persistent ChromaDB client and collection."""
        if self._collection is None:
            import chromadb

            Path(self.persist_dir).mkdir(parents=True, exist_ok=True)
            self._client = chromadb.PersistentClient(path=self.persist_dir)
            self._collection = self._client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"},
            )
        return self._collection

    def index_file(
        self,
        path: str | Path,
        source_name: str | None = None,
    ) -> dict[str, Any]:
        """Ingest, embed, and upsert a single document into the vector store.

        Any existing chunks with the same ``source`` are deleted first so
        re-indexing an updated file replaces stale chunks cleanly.
        """
        file_path = Path(path)
        source = source_name or file_path.name
        chunks = ingest_file(
            file_path,
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            source_name=source,
        )

        self.delete_source(source)
        if not chunks:
            return {"source": source, "chunks_indexed": 0}

        collection = self._get_collection()
        texts = [chunk.text for chunk in chunks]
        embeddings = self._embed_fn(texts)
        collection.upsert(
            ids=[chunk.id for chunk in chunks],
            documents=texts,
            embeddings=embeddings,
            metadatas=[chunk.metadata for chunk in chunks],
        )
        return {"source": source, "chunks_indexed": len(chunks)}

    def index_directory(self, directory: str | Path) -> list[dict[str, Any]]:
        """Index all supported files directly inside ``directory``."""
        dir_path = Path(directory)
        if not dir_path.is_dir():
            raise ValueError(f"Directory does not exist: {dir_path}")

        results: list[dict[str, Any]] = []
        for entry in sorted(dir_path.iterdir()):
            if entry.is_file() and entry.suffix.lower() in SUPPORTED_EXTENSIONS:
                results.append(self.index_file(entry))
        return results

    def search(self, query: str, top_k: int = 4) -> list[dict[str, Any]]:
        """Perform semantic similarity search against indexed document chunks."""
        cleaned_query = query.strip() if isinstance(query, str) else ""
        if not cleaned_query or top_k <= 0:
            return []

        collection = self._get_collection()
        total = collection.count()
        if total == 0:
            return []

        n_results = min(int(top_k), total)
        query_embedding = self._embed_fn([cleaned_query])[0]
        raw = collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            include=["documents", "metadatas", "distances"],
        )

        documents = (raw.get("documents") or [[]])[0]
        metadatas = (raw.get("metadatas") or [[]])[0]
        distances = (raw.get("distances") or [[]])[0]

        results: list[dict[str, Any]] = []
        for doc, meta, dist in zip(documents, metadatas, distances, strict=False):
            metadata = dict(meta) if isinstance(meta, dict) else {}
            score = round(1.0 - float(dist), 6) if dist is not None else 0.0
            results.append(
                {
                    "source": metadata.get("source", ""),
                    "chunk_index": metadata.get("chunk_index", 0),
                    "text": doc,
                    "score": score,
                    "metadata": metadata,
                }
            )
        return results

    def list_sources(self) -> list[dict[str, Any]]:
        """Return indexed source names and their chunk counts sorted by name."""
        collection = self._get_collection()
        if collection.count() == 0:
            return []

        data = collection.get(include=["metadatas"])
        counts: Counter[str] = Counter()
        for meta in data.get("metadatas") or []:
            if isinstance(meta, dict) and meta.get("source") is not None:
                counts[str(meta["source"])] += 1

        return [{"source": source, "chunk_count": counts[source]} for source in sorted(counts)]

    def delete_source(self, source_name: str) -> int:
        """Delete all indexed chunks belonging to ``source_name``."""
        collection = self._get_collection()
        existing = collection.get(where={"source": source_name}, include=[])
        ids = existing.get("ids") or []
        if not ids:
            return 0
        collection.delete(ids=ids)
        return len(ids)

    def stats(self) -> dict[str, Any]:
        """Return summary statistics for the vector store."""
        collection = self._get_collection()
        total_chunks = int(collection.count())
        sources_count = len(self.list_sources()) if total_chunks > 0 else 0
        return {
            "total_chunks": total_chunks,
            "sources": sources_count,
            "embedding_model": self.embedding_model,
            "persist_dir": self.persist_dir,
        }
