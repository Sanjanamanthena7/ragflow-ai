"""Stage 6 - vector database (ChromaDB).

ChromaDB stores each chunk's text, metadata and embedding on disk and finds the nearest
vectors quickly. We always supply our own embeddings (``embedding_function=None``), which
keeps ChromaDB independent from the embedding model choice.
"""

from __future__ import annotations

import logging
import os
import re
import threading
from pathlib import Path
from typing import Any

os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")  # must be set before chromadb is imported

import chromadb  # noqa: E402

from app.models.domain import Chunk  # noqa: E402

logger = logging.getLogger(__name__)

_WRITE_BATCH = 500


def collection_name_for(embedder_name: str) -> str:
    """One collection per embedding model: vectors from different models must never be mixed."""
    slug = re.sub(r"[^A-Za-z0-9]+", "_", embedder_name).strip("_")[:80]
    return f"ragflow_{slug}"


def build_where(
    owner_id: int | None = None,
    document_ids: list[str] | None = None,
    file_types: list[str] | None = None,
) -> dict[str, Any] | None:
    """Build a ChromaDB metadata filter. ``owner_id`` is how users are kept apart."""
    conditions: list[dict[str, Any]] = []
    if owner_id is not None:
        conditions.append({"owner_id": {"$eq": owner_id}})
    if document_ids:
        conditions.append({"document_id": {"$in": list(document_ids)}})
    if file_types:
        conditions.append({"file_type": {"$in": [t.lower() for t in file_types]}})
    if not conditions:
        return None
    return conditions[0] if len(conditions) == 1 else {"$and": conditions}


class VectorStore:
    """Persistent vector store for chunks."""

    def __init__(self, persist_dir: Path, collection_name: str) -> None:
        persist_dir.mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(path=str(persist_dir))
        self._collection = self._client.get_or_create_collection(
            name=collection_name, embedding_function=None, configuration={"hnsw": {"space": "cosine"}}
        )
        self._lock = threading.RLock()
        self.collection_name = collection_name

    # ----------------------------------------------------------------- writing
    def upsert(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must have the same length")
        with self._lock:
            for start in range(0, len(chunks), _WRITE_BATCH):
                part = slice(start, start + _WRITE_BATCH)
                self._collection.upsert(
                    ids=[c.id for c in chunks[part]],
                    documents=[c.text for c in chunks[part]],
                    metadatas=[c.to_metadata() for c in chunks[part]],
                    embeddings=embeddings[part],
                )

    def delete_document(self, document_id: str) -> None:
        with self._lock:
            self._collection.delete(where={"document_id": document_id})

    # ----------------------------------------------------------------- reading
    def query(self, embedding: list[float], n_results: int, where: dict[str, Any] | None) -> list[tuple[Chunk, float]]:
        """Nearest chunks as ``(chunk, cosine_similarity)`` pairs, best first."""
        with self._lock:
            total = self._count(where)
            if total == 0:
                return []
            result = self._collection.query(
                query_embeddings=[embedding],
                n_results=min(n_results, total),
                where=where,
                include=["documents", "metadatas", "distances"],
            )
        ids, docs = result["ids"][0], result["documents"][0]
        metas, dists = result["metadatas"][0], result["distances"][0]
        return [
            (Chunk.from_store(cid, doc, meta), max(0.0, min(1.0, 1.0 - float(dist))))
            for cid, doc, meta, dist in zip(ids, docs, metas, dists)
        ]

    def get_embeddings(self, ids: list[str]) -> dict[str, list[float]]:
        """Stored vectors for specific chunk ids."""
        if not ids:
            return {}
        with self._lock:
            result = self._collection.get(ids=ids, include=["embeddings"])
        return {cid: [float(x) for x in emb] for cid, emb in zip(result["ids"], result["embeddings"])}

    def fetch_chunks(self, where: dict[str, Any] | None = None) -> list[Chunk]:
        """Every chunk matching a filter (used to build the keyword index)."""
        chunks: list[Chunk] = []
        offset, page = 0, 1000
        with self._lock:
            while True:
                result = self._collection.get(where=where, include=["documents", "metadatas"], limit=page, offset=offset)
                ids = result["ids"]
                chunks.extend(Chunk.from_store(i, d, m) for i, d, m in zip(ids, result["documents"], result["metadatas"]))
                if len(ids) < page:
                    return chunks
                offset += page

    def count(self, where: dict[str, Any] | None = None) -> int:
        with self._lock:
            return self._count(where)

    def _count(self, where: dict[str, Any] | None) -> int:
        if where is None:
            return int(self._collection.count())
        return len(self._collection.get(where=where, include=[])["ids"])
