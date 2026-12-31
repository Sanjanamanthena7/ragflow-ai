"""Application settings.

Every value can be set with an environment variable (or in a ``.env`` file at the
project root). Names are the upper-case version of the field name, for example
``OLLAMA_MODEL`` sets :attr:`Settings.ollama_model`. Secrets are never hard-coded.
"""

from __future__ import annotations

import secrets
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent

#: File types the upload endpoint accepts (lower-case, without the dot).
ALLOWED_EXTENSIONS: tuple[str, ...] = ("pdf", "docx", "txt", "md")


class Settings(BaseSettings):
    """All runtime configuration for the API and the RAG pipeline."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # --- General -----------------------------------------------------------
    app_name: str = "RAGFlow AI"
    environment: Literal["development", "production", "test"] = "development"
    log_level: str = "INFO"
    #: Used to sign (HMAC) stored session tokens. REQUIRED in production.
    secret_key: SecretStr = SecretStr("")

    # --- Server ------------------------------------------------------------
    api_host: str = "127.0.0.1"
    api_port: int = 8000
    #: Where the Streamlit frontend finds the API.
    api_base_url: str = "http://127.0.0.1:8000"
    #: Comma-separated list of allowed browser origins.
    cors_origins: str = "http://localhost:8501,http://127.0.0.1:8501"

    # --- Storage -----------------------------------------------------------
    data_dir: Path = PROJECT_ROOT / "data"

    # --- Authentication ----------------------------------------------------
    allow_registration: bool = True
    session_ttl_hours: int = Field(default=168, ge=1)
    login_max_attempts: int = Field(default=5, ge=1)
    login_lockout_seconds: int = Field(default=300, ge=1)

    # --- Uploads -----------------------------------------------------------
    max_upload_mb: int = Field(default=25, ge=1, le=500)
    max_pdf_pages: int = Field(default=500, ge=1)
    #: True = process uploads inside the request (used by tests). False = background worker.
    ingest_sync: bool = False

    # --- Embeddings and reranking -----------------------------------------
    #: "sentence-transformers" (real model) or "hash" (tiny offline embedder for tests/CI).
    embedding_backend: Literal["sentence-transformers", "hash"] = "sentence-transformers"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_device: str = "cpu"
    embedding_batch_size: int = Field(default=32, ge=1)
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    # --- LLM (Ollama) ------------------------------------------------------
    llm_backend: Literal["ollama", "fake"] = "ollama"
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen3:4b"
    llm_temperature: float = Field(default=0.1, ge=0.0, le=2.0)
    llm_timeout_seconds: int = Field(default=300, ge=5)
    llm_num_ctx: int = Field(default=4096, ge=512)
    llm_max_tokens: int = Field(default=512, ge=32)

    # --- RAG defaults (users can override most of these in the Settings page) -
    chunk_size: int = Field(default=800, ge=200, le=4000)
    chunk_overlap: int = Field(default=120, ge=0, le=1000)
    top_k: int = Field(default=5, ge=1, le=20)
    retrieval_mode: Literal["hybrid", "semantic", "keyword"] = "hybrid"
    use_reranker: bool = False
    #: Candidates fetched per retriever = top_k * candidate_multiplier (before fusion).
    candidate_multiplier: int = Field(default=4, ge=1, le=20)
    #: Approximate token budget for the context given to the LLM.
    context_token_budget: int = Field(default=2000, ge=200)
    history_turns: int = Field(default=4, ge=0, le=20)
    #: Below this retrieval relevance the system answers "not found" without calling the LLM.
    #: 0.30 was chosen from measured scores (see evaluation/results/report.md): clearly
    #: off-topic questions score under 0.2 while the weakest correct match scored 0.40.
    min_relevance: float = Field(default=0.30, ge=0.0, le=1.0)
    confidence_high: float = Field(default=0.55, ge=0.0, le=1.0)
    confidence_medium: float = Field(default=0.38, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _check_consistency(self) -> "Settings":
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE")
        if self.confidence_medium > self.confidence_high:
            raise ValueError("CONFIDENCE_MEDIUM must not be larger than CONFIDENCE_HIGH")
        if self.environment == "production" and len(self.secret_key.get_secret_value()) < 32:
            raise ValueError("SECRET_KEY must be set to at least 32 characters in production")
        return self

    # --- Derived paths -----------------------------------------------------
    @property
    def upload_dir(self) -> Path:
        return self.data_dir / "uploads"

    @property
    def chroma_dir(self) -> Path:
        return self.data_dir / "chroma_db"

    @property
    def database_path(self) -> Path:
        return self.data_dir / "ragflow.db"

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024

    @property
    def cors_origin_list(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    def ensure_directories(self) -> None:
        """Create the data folders if they do not exist yet."""
        for folder in (self.data_dir, self.upload_dir, self.chroma_dir):
            folder.mkdir(parents=True, exist_ok=True)

    def resolve_secret_key(self) -> str:
        """Return the signing key, creating a persistent random one for local development.

        In production the key must come from the environment (enforced by validation).
        In development a random key is generated once and stored in ``data/.secret_key``
        (which is git-ignored) so sessions survive restarts.
        """
        configured = self.secret_key.get_secret_value()
        if configured:
            return configured
        self.ensure_directories()
        key_file = self.data_dir / ".secret_key"
        if key_file.exists():
            return key_file.read_text(encoding="utf-8").strip()
        generated = secrets.token_urlsafe(48)
        key_file.write_text(generated, encoding="utf-8")
        return generated


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the cached settings object (read once per process)."""
    return Settings()
