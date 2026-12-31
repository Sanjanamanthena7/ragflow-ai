"""Stage 10 - optional reranking.

The first retrieval step is fast but approximate. A *cross-encoder* reads the question and
a passage **together** and scores how well the passage answers the question, which is
slower but more accurate. We use it only on the handful of candidates that survived fusion.
"""

from __future__ import annotations

import logging
import math
import threading
from abc import ABC, abstractmethod

from app.config import Settings
from app.utils.text import tokenize

logger = logging.getLogger(__name__)


class Reranker(ABC):
    name: str

    @abstractmethod
    def score(self, query: str, passages: list[str]) -> list[float]:
        """Return one probability-like score (0..1) per passage; higher = better match."""


class LexicalReranker(Reranker):
    """Dependency-free fallback: word coverage plus a bonus for matching word pairs."""

    name = "lexical"

    def score(self, query: str, passages: list[str]) -> list[float]:
        terms = list(dict.fromkeys(tokenize(query)))
        if not terms:
            return [0.0 for _ in passages]
        pairs = set(zip(terms, terms[1:]))
        scores: list[float] = []
        for passage in passages:
            tokens = tokenize(passage)
            token_set = set(tokens)
            coverage = sum(1 for t in terms if t in token_set) / len(terms)
            bigram_hits = len(pairs.intersection(zip(tokens, tokens[1:]))) / len(pairs) if pairs else 0.0
            scores.append(min(1.0, 0.8 * coverage + 0.2 * bigram_hits))
        return scores


class CrossEncoderReranker(Reranker):
    """A sentence-transformers cross-encoder. Loaded on first use; falls back to lexical scoring."""

    def __init__(self, model_name: str, device: str = "cpu") -> None:
        self.name = model_name
        self._device = device
        self._model = None
        self._lock = threading.Lock()
        self._fallback = LexicalReranker()
        self._failed = False

    def score(self, query: str, passages: list[str]) -> list[float]:
        if not passages:
            return []
        if self._failed:
            return self._fallback.score(query, passages)
        with self._lock:
            try:
                if self._model is None:
                    from sentence_transformers import CrossEncoder

                    logger.info("Loading reranker %s", self.name)
                    self._model = CrossEncoder(self.name, device=self._device)
                raw = self._model.predict([(query, p) for p in passages], show_progress_bar=False)
            except Exception:
                logger.warning("Reranker %s is unavailable; using lexical reranking instead", self.name, exc_info=True)
                self._failed = True
                self.name = f"{self.name} (unavailable, lexical fallback)"
                return self._fallback.score(query, passages)
        return [1.0 / (1.0 + math.exp(-float(x))) for x in raw]  # logit -> probability


def get_reranker(settings: Settings) -> Reranker:
    if settings.embedding_backend == "hash":
        return LexicalReranker()
    return CrossEncoderReranker(settings.reranker_model, settings.embedding_device)
