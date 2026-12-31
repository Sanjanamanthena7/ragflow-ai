"""Embeddings and the ChromaDB vector store."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from app.core.exceptions import EmbeddingError
from app.models.domain import Chunk
from app.rag.embeddings import HashEmbedder, SentenceTransformerEmbedder
from app.rag.vector_store import VectorStore, build_where, collection_name_for


def _norm(vector: list[float]) -> float:
    return math.sqrt(sum(x * x for x in vector))


def _dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


# ------------------------------------------------------------------ hash embedder
def test_hash_embedder_is_deterministic_and_normalised():
    embedder = HashEmbedder()
    first, second = embedder.embed_query("annual leave policy"), embedder.embed_query("annual leave policy")
    assert first == second
    assert len(first) == 384
    assert _norm(first) == pytest.approx(1.0, abs=1e-6)


def test_hash_embedder_places_related_text_closer():
    embedder = HashEmbedder()
    query = embedder.embed_query("how many days of annual leave")
    related = embedder.embed_documents(["Employees get 24 days of annual leave each year."])[0]
    unrelated = embedder.embed_documents(["The API gateway terminates TLS and applies rate limits."])[0]
    assert _dot(query, related) > _dot(query, unrelated)


def test_hash_embedder_handles_empty_text():
    vector = HashEmbedder().embed_query("")
    assert len(vector) == 384 and _norm(vector) == pytest.approx(1.0)  # a fixed unit vector keeps cosine maths valid


def test_embedding_batches_keep_order():
    embedder = HashEmbedder()
    texts = ["alpha policy", "beta process", "gamma handbook"]
    batch = embedder.embed_documents(texts)
    assert batch == [embedder.embed_query(t) for t in texts]


def test_sentence_transformer_reports_a_clear_error_for_unknown_model():
    embedder = SentenceTransformerEmbedder("this/model-does-not-exist-12345")
    with pytest.raises(EmbeddingError):
        embedder.embed_query("hello")


@pytest.mark.slow
def test_real_model_ranks_paraphrases_by_meaning():
    """Needs the all-MiniLM-L6-v2 model (downloaded once, ~90 MB). Skipped if unavailable."""
    embedder = SentenceTransformerEmbedder("sentence-transformers/all-MiniLM-L6-v2")
    try:
        query = embedder.embed_query("How many vacation days do staff get?")
    except EmbeddingError:
        pytest.skip("embedding model not available offline")
    related = embedder.embed_documents(["Every full-time employee is entitled to 24 days of paid annual leave."])[0]
    unrelated = embedder.embed_documents(["Webhooks are retried five times with increasing delays."])[0]
    assert len(query) == 384
    assert _dot(query, related) > _dot(query, unrelated) + 0.2


# ------------------------------------------------------------------- vector store
def _chunk(doc: str, index: int, text: str, owner: int = 1, file_type: str = "md", page: int | None = None) -> Chunk:
    return Chunk(
        id=f"{doc}-{index:05d}", document_id=doc, owner_id=owner, filename=f"{doc}.{file_type}",
        file_type=file_type, index=index, text=text, page=page, section="Intro",
    )


@pytest.fixture
def store(tmp_path: Path) -> VectorStore:
    return VectorStore(tmp_path / "chroma", collection_name_for("hash-test"))


def _add(store: VectorStore, chunks: list[Chunk]) -> None:
    embedder = HashEmbedder()
    store.upsert(chunks, embedder.embed_documents([c.embedding_text for c in chunks]))


def test_store_returns_the_most_similar_chunk_first(store: VectorStore):
    _add(store, [
        _chunk("hr", 0, "Annual leave is 24 days per year for full-time employees."),
        _chunk("hr", 1, "The notice period after confirmation is 30 days."),
        _chunk("tech", 0, "API rate limits are 600 requests per minute on the Standard plan."),
    ])
    hits = store.query(HashEmbedder().embed_query("how many days of annual leave"), 3, None)
    assert hits[0][0].text.startswith("Annual leave")
    assert hits[0][1] >= hits[-1][1]
    assert all(0.0 <= similarity <= 1.0 for _, similarity in hits)


def test_store_round_trips_chunk_metadata(store: VectorStore):
    _add(store, [_chunk("hr", 0, "Leave policy text for the metadata test.", page=4)])
    chunk = store.query(HashEmbedder().embed_query("leave policy"), 1, None)[0][0]
    assert (chunk.document_id, chunk.page, chunk.section, chunk.filename) == ("hr", 4, "Intro", "hr.md")


def test_store_filters_by_owner_document_and_file_type(store: VectorStore):
    _add(store, [
        _chunk("a", 0, "Leave policy for owner one in markdown.", owner=1, file_type="md"),
        _chunk("b", 0, "Leave policy for owner one in pdf format.", owner=1, file_type="pdf"),
        _chunk("c", 0, "Leave policy for owner two in markdown.", owner=2, file_type="md"),
    ])
    query = HashEmbedder().embed_query("leave policy")
    assert {c.document_id for c, _ in store.query(query, 10, build_where(1))} == {"a", "b"}
    assert {c.document_id for c, _ in store.query(query, 10, build_where(2))} == {"c"}
    assert {c.document_id for c, _ in store.query(query, 10, build_where(1, document_ids=["b"]))} == {"b"}
    assert {c.document_id for c, _ in store.query(query, 10, build_where(1, file_types=["md"]))} == {"a"}


def test_store_delete_removes_only_that_document(store: VectorStore):
    _add(store, [_chunk("a", 0, "First document text about leave."), _chunk("b", 0, "Second document text about leave.")])
    store.delete_document("a")
    assert store.count() == 1
    assert store.query(HashEmbedder().embed_query("leave"), 5, None)[0][0].document_id == "b"


def test_store_upsert_is_idempotent(store: VectorStore):
    chunk = _chunk("a", 0, "The same chunk is stored twice.")
    _add(store, [chunk])
    _add(store, [chunk])
    assert store.count() == 1


def test_store_query_on_empty_collection_returns_nothing(store: VectorStore):
    assert store.query(HashEmbedder().embed_query("anything"), 5, None) == []
    assert store.query(HashEmbedder().embed_query("anything"), 5, build_where(1)) == []


def test_store_survives_reopen(tmp_path: Path):
    path, name = tmp_path / "persist", collection_name_for("hash-test")
    first = VectorStore(path, name)
    _add(first, [_chunk("a", 0, "Persistent chunk about leave policy.")])
    del first
    assert VectorStore(path, name).count() == 1


def test_fetch_chunks_and_embeddings(store: VectorStore):
    chunks = [_chunk("a", i, f"Chunk number {i} about the leave policy details.") for i in range(3)]
    _add(store, chunks)
    assert {c.id for c in store.fetch_chunks(build_where(1))} == {c.id for c in chunks}
    vectors = store.get_embeddings([chunks[0].id])
    assert len(vectors[chunks[0].id]) == 384


def test_collection_name_is_safe_for_chromadb():
    name = collection_name_for("sentence-transformers/all-MiniLM-L6-v2")
    assert 3 <= len(name) <= 63 and name.replace("_", "").replace("-", "").isalnum()
