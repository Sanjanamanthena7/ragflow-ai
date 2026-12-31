"""Stages 7-10 - query processing, similarity search, hybrid retrieval and reranking.

For every question the retriever:

1. embeds the question and asks ChromaDB for the most similar chunks (*semantic*),
2. runs BM25 over the same user's chunks (*keyword*),
3. merges both ranked lists with **Reciprocal Rank Fusion** (RRF): a chunk's score is
   ``sum(1 / (60 + rank))`` over the lists it appears in, so chunks found by both
   methods rise to the top without having to compare incompatible score scales,
4. optionally reorders the best candidates with a cross-encoder reranker,
5. attaches a 0..1 *relevance* and a High / Medium / Low *confidence* label.
"""

from __future__ import annotations

import logging

from app.config import Settings
from app.models.domain import (
    Chunk,
    ConfidenceLabel,
    QueryOptions,
    RetrievalResult,
    RetrievedChunk,
)
from app.rag.embeddings import Embedder
from app.rag.keyword import KeywordIndex
from app.rag.reranker import Reranker
from app.rag.vector_store import VectorStore, build_where
from app.utils.timing import Timer

logger = logging.getLogger(__name__)

_RRF_K = 60
_SEMANTIC_WEIGHT = 0.7  # in hybrid mode: relevance = 0.7 * semantic + 0.3 * keyword coverage


class HybridRetriever:
    def __init__(
        self,
        settings: Settings,
        embedder: Embedder,
        store: VectorStore,
        keyword_index: KeywordIndex,
        reranker: Reranker,
    ) -> None:
        self.settings = settings
        self.embedder = embedder
        self.store = store
        self.keyword_index = keyword_index
        self.reranker = reranker

    def retrieve(self, query: str, owner_id: int, options: QueryOptions) -> RetrievalResult:
        """Find the chunks of ``owner_id`` that best match ``query``."""
        with Timer() as timer:
            result = self._retrieve(query, owner_id, options)
        result.latency_ms = timer.ms
        return result

    def _retrieve(self, query: str, owner_id: int, options: QueryOptions) -> RetrievalResult:
        top_k = options.top_k
        fetch_k = max(top_k * self.settings.candidate_multiplier, top_k)
        merged: dict[str, RetrievedChunk] = {}

        semantic_hits: list[tuple[Chunk, float]] = []
        query_vector: list[float] | None = None
        if options.mode in ("hybrid", "semantic"):
            query_vector = self.embedder.embed_query(query)
            where = build_where(owner_id, options.document_ids, options.file_types)
            semantic_hits = self.store.query(query_vector, fetch_k, where)
            for rank, (chunk, similarity) in enumerate(semantic_hits):
                item = merged.setdefault(chunk.id, RetrievedChunk(chunk=chunk))
                item.semantic = similarity
                item.fused += 1.0 / (_RRF_K + rank + 1)
                item.found_by.append("semantic")

        keyword_hits = []
        if options.mode in ("hybrid", "keyword"):
            keyword_hits = self.keyword_index.search(query, owner_id, fetch_k, allowed=self._predicate(options))
            for rank, hit in enumerate(keyword_hits):
                item = merged.setdefault(hit.chunk.id, RetrievedChunk(chunk=hit.chunk))
                item.bm25 = hit.bm25
                item.keyword = hit.coverage
                item.fused += 1.0 / (_RRF_K + rank + 1)
                item.found_by.append("keyword")

        # Chunks found only by keyword search still need a semantic score for the relevance blend.
        if query_vector is not None:
            missing = [cid for cid, item in merged.items() if "semantic" not in item.found_by]
            for cid, vector in self.store.get_embeddings(missing).items():
                merged[cid].semantic = max(0.0, sum(a * b for a, b in zip(query_vector, vector)))

        for item in merged.values():
            item.relevance = self._relevance(options.mode, item)

        ranked = sorted(merged.values(), key=lambda c: (c.fused, c.relevance), reverse=True)
        reranked = False
        if options.use_reranker and len(ranked) > 1:
            pool = ranked[: max(top_k * 2, top_k)]
            scores = self.reranker.score(query, [c.chunk.text for c in pool])
            for item, score in zip(pool, scores):
                item.rerank = score
            pool.sort(key=lambda c: (c.rerank or 0.0, c.fused), reverse=True)
            ranked = pool
            reranked = True

        final = ranked[:top_k]
        for position, item in enumerate(final, start=1):
            item.rank = position

        best = max((c.relevance for c in final), default=0.0)
        return RetrievalResult(
            query=query,
            mode=options.mode,
            chunks=final,
            confidence=self._label(best, bool(final)),
            confidence_score=best,
            reranked=reranked,
            semantic_candidates=len(semantic_hits),
            keyword_candidates=len(keyword_hits),
        )

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _predicate(options: QueryOptions):
        document_ids = set(options.document_ids or [])
        file_types = {t.lower() for t in options.file_types or []}
        if not document_ids and not file_types:
            return None

        def allowed(chunk: Chunk) -> bool:
            return (not document_ids or chunk.document_id in document_ids) and (
                not file_types or chunk.file_type in file_types
            )

        return allowed

    @staticmethod
    def _relevance(mode: str, item: RetrievedChunk) -> float:
        if mode == "semantic":
            return item.semantic
        if mode == "keyword":
            return item.keyword
        return _SEMANTIC_WEIGHT * item.semantic + (1.0 - _SEMANTIC_WEIGHT) * item.keyword

    def _label(self, best: float, has_chunks: bool) -> ConfidenceLabel:
        if not has_chunks:
            return "none"
        if best >= self.settings.confidence_high:
            return "high"
        if best >= self.settings.confidence_medium:
            return "medium"
        return "low"
