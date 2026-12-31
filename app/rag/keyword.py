"""Keyword retrieval with BM25.

Embeddings are great at meaning but can miss exact terms (names, codes, numbers such as
"INC-4021" or "Form 16"). BM25 is the classic keyword ranking function and complements
them. The index lives in memory, is built per user from the chunks stored in ChromaDB, and
is rebuilt automatically after documents are added or removed.
"""

from __future__ import annotations

import math
import threading
from collections.abc import Callable
from dataclasses import dataclass

from rank_bm25 import BM25Okapi

from app.models.domain import Chunk
from app.utils.text import tokenize


class _PositiveIdfBM25(BM25Okapi):
    """BM25 whose IDF can never be negative.

    The textbook Okapi formula gives a *negative* weight to words that appear in more than
    half of the chunks, so with one small document every query word would score <= 0 and
    nothing would be found. The Lucene/Elasticsearch variant ``log(1 + (N - n + 0.5) / (n + 0.5))``
    is always positive and is what most search engines use.
    """

    def _calc_idf(self, nd: dict[str, int]) -> None:
        for word, freq in nd.items():
            self.idf[word] = math.log(1.0 + (self.corpus_size - freq + 0.5) / (freq + 0.5))
        self.average_idf = sum(self.idf.values()) / len(self.idf) if self.idf else 0.0


@dataclass
class KeywordHit:
    chunk: Chunk
    bm25: float
    coverage: float  # share of the (distinct) query words found in the chunk, 0..1


class _OwnerIndex:
    def __init__(self, chunks: list[Chunk]) -> None:
        self.chunks = chunks
        self.token_lists = [tokenize(c.embedding_text) for c in chunks]
        self.token_sets = [set(tokens) for tokens in self.token_lists]
        self.bm25 = _PositiveIdfBM25(self.token_lists) if chunks else None


class KeywordIndex:
    """Per-user BM25 indexes, built lazily from a ``loader(owner_id) -> chunks`` callback."""

    def __init__(self, loader: Callable[[int], list[Chunk]]) -> None:
        self._loader = loader
        self._indexes: dict[int, _OwnerIndex] = {}
        self._lock = threading.RLock()

    def invalidate(self, owner_id: int | None = None) -> None:
        """Forget cached indexes (all of them, or one user's)."""
        with self._lock:
            if owner_id is None:
                self._indexes.clear()
            else:
                self._indexes.pop(owner_id, None)

    def _get(self, owner_id: int) -> _OwnerIndex:
        with self._lock:
            index = self._indexes.get(owner_id)
            if index is None:
                index = _OwnerIndex(self._loader(owner_id))
                self._indexes[owner_id] = index
            return index

    def search(
        self,
        query: str,
        owner_id: int,
        top_k: int,
        allowed: Callable[[Chunk], bool] | None = None,
    ) -> list[KeywordHit]:
        """Best keyword matches for ``query``, best first. Chunks with no matching word are skipped."""
        query_terms = list(dict.fromkeys(tokenize(query)))  # distinct, in order
        if not query_terms:
            return []
        index = self._get(owner_id)
        if index.bm25 is None:
            return []
        scores = index.bm25.get_scores(query_terms)
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        hits: list[KeywordHit] = []
        for i in ranked:
            chunk = index.chunks[i]
            if scores[i] <= 0 or (allowed is not None and not allowed(chunk)):
                continue
            coverage = len(index.token_sets[i].intersection(query_terms)) / len(query_terms)
            hits.append(KeywordHit(chunk, float(scores[i]), coverage))
            if len(hits) >= top_k:
                break
        return hits
