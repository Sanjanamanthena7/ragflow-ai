"""Plain data objects passed between the RAG components (no web or database code)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

ConfidenceLabel = Literal["high", "medium", "low", "none"]
AnswerStatus = Literal["answered", "no_answer", "llm_unavailable"]
RetrievalMode = Literal["hybrid", "semantic", "keyword"]


@dataclass(frozen=True)
class Segment:
    """A piece of a document that shares one page and one section heading."""

    text: str
    page: int | None = None
    section: str | None = None


@dataclass
class ParsedDocument:
    """The text extracted from a file, before chunking."""

    segments: list[Segment]
    page_count: int | None = None

    @property
    def char_count(self) -> int:
        return sum(len(s.text) for s in self.segments)


@dataclass(frozen=True)
class Chunk:
    """A searchable piece of a document."""

    id: str
    document_id: str
    owner_id: int
    filename: str
    file_type: str
    index: int
    text: str
    page: int | None = None
    section: str | None = None

    @property
    def embedding_text(self) -> str:
        """Text that is embedded and keyword-indexed: a short header plus the chunk.

        Adding the file name and section heading ("contextual chunk headers") helps the
        retriever when a chunk itself never repeats the topic it belongs to.
        """
        header = self.filename if not self.section else f"{self.filename} - {self.section}"
        return f"{header}\n{self.text}"

    def to_metadata(self) -> dict[str, str | int]:
        """Metadata stored next to the vector (ChromaDB only accepts simple values)."""
        return {
            "owner_id": self.owner_id,
            "document_id": self.document_id,
            "filename": self.filename,
            "file_type": self.file_type,
            "chunk_index": self.index,
            "page": self.page if self.page is not None else -1,
            "section": self.section or "",
        }

    @staticmethod
    def from_store(chunk_id: str, text: str, meta: dict[str, Any]) -> "Chunk":
        page = int(meta.get("page", -1))
        return Chunk(
            id=chunk_id,
            document_id=str(meta["document_id"]),
            owner_id=int(meta["owner_id"]),
            filename=str(meta.get("filename", "")),
            file_type=str(meta.get("file_type", "")),
            index=int(meta.get("chunk_index", 0)),
            text=text,
            page=page if page >= 0 else None,
            section=str(meta.get("section") or "") or None,
        )


@dataclass
class RetrievedChunk:
    """A chunk returned by the retriever together with every score that explains why."""

    chunk: Chunk
    semantic: float = 0.0  # cosine similarity (0..1)
    bm25: float = 0.0  # raw BM25 score
    keyword: float = 0.0  # share of query words found in the chunk (0..1)
    fused: float = 0.0  # reciprocal-rank-fusion score (used for ordering)
    relevance: float = 0.0  # blended 0..1 score used for confidence
    rerank: float | None = None  # cross-encoder probability, when reranking is on
    rank: int = 0
    found_by: list[str] = field(default_factory=list)  # "semantic" and/or "keyword"


@dataclass
class RetrievalResult:
    query: str
    mode: RetrievalMode
    chunks: list[RetrievedChunk]
    confidence: ConfidenceLabel
    confidence_score: float
    reranked: bool = False
    semantic_candidates: int = 0
    keyword_candidates: int = 0
    latency_ms: float = 0.0


@dataclass
class QueryOptions:
    """Per-question retrieval options."""

    top_k: int = 5
    mode: RetrievalMode = "hybrid"
    use_reranker: bool = False
    document_ids: list[str] | None = None
    file_types: list[str] | None = None
    include_prompt: bool = False


@dataclass(frozen=True)
class HistoryTurn:
    role: Literal["user", "assistant"]
    content: str


@dataclass
class Citation:
    """A source shown under an answer."""

    index: int
    document_id: str
    filename: str
    page: int | None
    section: str | None
    snippet: str
    relevance: float
    cited: bool  # True if the model referenced this source with [n]


@dataclass
class AnswerResult:
    answer: str
    status: AnswerStatus
    citations: list[Citation]
    retrieval: RetrievalResult
    standalone_question: str
    confidence: ConfidenceLabel
    confidence_score: float
    model: str
    rewrite_ms: float = 0.0
    retrieval_ms: float = 0.0
    llm_ms: float = 0.0
    total_ms: float = 0.0
    context_chunks: int = 0
    context_truncated: bool = False
    prompt: str | None = None
    notice: str | None = None
