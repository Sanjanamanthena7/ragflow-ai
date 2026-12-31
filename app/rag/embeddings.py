"""Stage 5 - embeddings.

An *embedding* turns a piece of text into a list of numbers (a vector) such that texts
with similar meaning get vectors that point in similar directions. Searching by meaning
then becomes "find the stored vectors closest to the question's vector".

Two implementations share one interface:

* :class:`SentenceTransformerEmbedder` - the real model (default ``all-MiniLM-L6-v2``).
* :class:`HashEmbedder` - a tiny, deterministic, dependency-free embedder based on hashed
  word features. It does **not** understand meaning, only shared words, and exists so the
  automated tests and CI can run without downloading a model.
"""

from __future__ import annotations

import hashlib
import logging
import math
import threading
from abc import ABC, abstractmethod
from functools import lru_cache

from app.config import Settings
from app.core.exceptions import EmbeddingError
from app.utils.text import tokenize

logger = logging.getLogger(__name__)


class Embedder(ABC):
    """Common interface for embedding models. All vectors are L2-normalised."""

    name: str

    @abstractmethod
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed many passages."""

    def embed_query(self, text: str) -> list[float]:
        """Embed one question (some models treat queries differently from passages)."""
        return self.embed_documents([text])[0]


class SentenceTransformerEmbedder(Embedder):
    """Embeddings from a Hugging Face sentence-transformers model (loaded on first use)."""

    def __init__(self, model_name: str, device: str = "cpu", batch_size: int = 32) -> None:
        self.name = model_name
        self._device = device
        self._batch_size = batch_size
        self._model = None
        self._lock = threading.Lock()

    def _load(self):
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer

                logger.info("Loading embedding model %s on %s", self.name, self._device)
                self._model = SentenceTransformer(self.name, device=self._device)
            except Exception as exc:
                raise EmbeddingError(
                    f"The embedding model '{self.name}' could not be loaded. Check your internet connection "
                    "for the first download, or the EMBEDDING_MODEL setting."
                ) from exc
        return self._model

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        with self._lock:
            model = self._load()
            try:
                vectors = model.encode(
                    texts,
                    batch_size=self._batch_size,
                    normalize_embeddings=True,
                    show_progress_bar=False,
                    convert_to_numpy=True,
                )
            except Exception as exc:
                raise EmbeddingError("The embedding model failed while processing text.") from exc
        return vectors.tolist()


@lru_cache(maxsize=65536)
def _feature(token: str, dim: int) -> tuple[int, float]:
    """Stable (index, sign) for a token. ``hash()`` is randomised per run, so use blake2b."""
    digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
    value = int.from_bytes(digest, "big")
    return value % dim, 1.0 if (value >> 63) & 1 else -1.0


class HashEmbedder(Embedder):
    """Deterministic "bag of hashed words" embedder for tests and offline use."""

    def __init__(self, dimension: int = 384) -> None:
        self.dimension = dimension
        self.name = f"hash-{dimension}"

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def _embed(self, text: str) -> list[float]:
        vector = [0.0] * self.dimension
        tokens = tokenize(text)
        features = tokens + [f"{a}_{b}" for a, b in zip(tokens, tokens[1:])]  # words + word pairs
        for feature in features:
            index, sign = _feature(feature, self.dimension)
            vector[index] += sign
        norm = math.sqrt(sum(v * v for v in vector))
        if norm == 0.0:
            vector[0] = 1.0  # empty text: any fixed unit vector keeps cosine maths valid
            return vector
        return [v / norm for v in vector]


def get_embedder(settings: Settings) -> Embedder:
    """Create the embedder selected by ``EMBEDDING_BACKEND``."""
    if settings.embedding_backend == "hash":
        return HashEmbedder()
    return SentenceTransformerEmbedder(
        settings.embedding_model, device=settings.embedding_device, batch_size=settings.embedding_batch_size
    )
