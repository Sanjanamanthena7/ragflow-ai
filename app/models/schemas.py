"""Pydantic models that define the JSON the API accepts and returns."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

RetrievalModeLiteral = Literal["hybrid", "semantic", "keyword"]


# ------------------------------------------------------------------- auth
class RegisterRequest(BaseModel):
    email: str = Field(min_length=3, max_length=254)
    name: str = Field(min_length=1, max_length=80)
    password: str = Field(min_length=1, max_length=200)


class LoginRequest(BaseModel):
    email: str = Field(min_length=1, max_length=254)
    password: str = Field(min_length=1, max_length=200)


class UserOut(BaseModel):
    id: int
    email: str
    name: str
    is_admin: bool
    created_at: str


class AuthResponse(BaseModel):
    token: str
    expires_at: str
    user: UserOut


# -------------------------------------------------------------- documents
class DocumentOut(BaseModel):
    id: str
    filename: str
    file_type: str
    size_bytes: int
    status: Literal["queued", "processing", "ready", "failed"]
    error: str | None = None
    page_count: int | None = None
    chunk_count: int = 0
    chunk_size: int
    chunk_overlap: int
    embedding_model: str | None = None
    processing_ms: int | None = None
    created_at: str
    updated_at: str
    processed_at: str | None = None


class UploadItem(BaseModel):
    filename: str
    outcome: Literal["queued", "duplicate", "rejected"]
    document: DocumentOut | None = None
    error: str | None = None


class UploadResponse(BaseModel):
    results: list[UploadItem]


class ReprocessRequest(BaseModel):
    chunk_size: int | None = Field(default=None, ge=100, le=4000)
    chunk_overlap: int | None = Field(default=None, ge=0, le=2000)


# ------------------------------------------------------------------- chat
class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    conversation_id: str | None = None
    top_k: int | None = Field(default=None, ge=1, le=20)
    retrieval_mode: RetrievalModeLiteral | None = None
    use_reranker: bool | None = None
    document_ids: list[str] | None = None
    file_types: list[Literal["pdf", "docx", "txt", "md"]] | None = None
    debug: bool = False  # also return the full prompt sent to the model

    @model_validator(mode="after")
    def _strip_question(self) -> "ChatRequest":
        self.question = self.question.strip()
        if not self.question:
            raise ValueError("question must not be blank")
        return self


class CitationOut(BaseModel):
    index: int
    document_id: str
    filename: str
    page: int | None = None
    section: str | None = None
    snippet: str
    relevance: float
    cited: bool


class RetrievedChunkOut(BaseModel):
    rank: int
    chunk_id: str
    document_id: str
    filename: str
    page: int | None = None
    section: str | None = None
    text: str
    semantic: float
    keyword: float
    bm25: float
    fused: float
    relevance: float
    rerank: float | None = None
    found_by: list[str]


class LatencyOut(BaseModel):
    rewrite_ms: float = 0.0
    retrieval_ms: float = 0.0
    llm_ms: float = 0.0
    total_ms: float = 0.0


class RetrievalOut(BaseModel):
    query: str
    mode: RetrievalModeLiteral
    reranked: bool
    semantic_candidates: int
    keyword_candidates: int
    chunks: list[RetrievedChunkOut]


class ChatResponse(BaseModel):
    conversation_id: str
    message_id: int
    answer: str
    status: Literal["answered", "no_answer", "llm_unavailable"]
    citations: list[CitationOut]
    confidence: Literal["high", "medium", "low", "none"]
    confidence_score: float
    standalone_question: str
    retrieval: RetrievalOut
    latency: LatencyOut
    model: str
    context_chunks: int
    context_truncated: bool
    notice: str | None = None
    prompt: str | None = None


class RetrievalDebugRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=20)
    retrieval_mode: RetrievalModeLiteral | None = None
    use_reranker: bool | None = None
    document_ids: list[str] | None = None
    file_types: list[Literal["pdf", "docx", "txt", "md"]] | None = None


class RetrievalDebugResponse(BaseModel):
    retrieval: RetrievalOut
    confidence: Literal["high", "medium", "low", "none"]
    confidence_score: float
    latency_ms: float


class ConversationOut(BaseModel):
    id: str
    title: str
    created_at: str
    updated_at: str


class MessageOut(BaseModel):
    id: int
    role: Literal["user", "assistant"]
    content: str
    created_at: str
    extra: dict[str, Any] | None = None


# --------------------------------------------------------------- settings
class UserSettingsModel(BaseModel):
    """RAG parameters a user can tune. Chunk settings apply to documents processed afterwards."""

    chunk_size: int = Field(ge=200, le=4000)
    chunk_overlap: int = Field(ge=0, le=1000)
    top_k: int = Field(ge=1, le=20)
    retrieval_mode: RetrievalModeLiteral
    use_reranker: bool

    @model_validator(mode="after")
    def _check_overlap(self) -> "UserSettingsModel":
        if self.chunk_overlap * 2 > self.chunk_size:
            raise ValueError("chunk_overlap may be at most half of chunk_size")
        return self


# -------------------------------------------------------------- analytics
class AnalyticsOut(BaseModel):
    scope: Literal["all_users", "my_data"]
    documents_total: int
    documents_by_status: dict[str, int]
    chunks_total: int
    storage_bytes: int
    queries_total: int
    queries_by_status: dict[str, int]
    avg_retrieval_ms: float | None
    avg_llm_ms: float | None
    avg_total_ms: float | None
    p95_total_ms: float | None
    queries_per_day: list[dict[str, Any]]
    recent_queries: list[dict[str, Any]]
    recent_documents: list[dict[str, Any]]


class HealthOut(BaseModel):
    status: Literal["ok"]
    version: str
