"""Wires every component together once and hands the result to the API."""

from __future__ import annotations

import logging
from dataclasses import dataclass

from app.config import Settings
from app.database.db import Database
from app.database.repositories import (
    ConversationRepository,
    DocumentRepository,
    MessageRepository,
    QueryLogRepository,
    SessionRepository,
    SettingsRepository,
    UserRepository,
)
from app.rag.embeddings import Embedder, get_embedder
from app.rag.keyword import KeywordIndex
from app.rag.llm import LLMClient, get_llm
from app.rag.pipeline import RAGPipeline
from app.rag.query_rewriter import QueryRewriter
from app.rag.reranker import Reranker, get_reranker
from app.rag.retriever import HybridRetriever
from app.rag.vector_store import VectorStore, build_where, collection_name_for
from app.services.analytics_service import AnalyticsService
from app.services.auth_service import AuthService
from app.services.chat_service import ChatService
from app.services.document_service import DocumentService
from app.services.settings_service import SettingsService

logger = logging.getLogger(__name__)


@dataclass
class ServiceContainer:
    settings: Settings
    db: Database
    embedder: Embedder
    store: VectorStore
    llm: LLMClient
    pipeline: RAGPipeline
    auth: AuthService
    documents: DocumentService
    chat: ChatService
    analytics: AnalyticsService
    user_settings: SettingsService

    def shutdown(self) -> None:
        self.documents.shutdown()
        self.db.close()


def build_container(
    settings: Settings,
    *,
    embedder: Embedder | None = None,
    llm: LLMClient | None = None,
    reranker: Reranker | None = None,
) -> ServiceContainer:
    """Create all services. Tests pass fakes for the embedder, LLM or reranker."""
    settings.ensure_directories()
    db = Database(settings.database_path)
    embedder = embedder or get_embedder(settings)
    llm = llm or get_llm(settings)
    reranker = reranker or get_reranker(settings)

    store = VectorStore(settings.chroma_dir, collection_name_for(embedder.name))
    keyword_index = KeywordIndex(lambda owner_id: store.fetch_chunks(build_where(owner_id)))
    retriever = HybridRetriever(settings, embedder, store, keyword_index, reranker)
    pipeline = RAGPipeline(settings, embedder, store, keyword_index, retriever, llm, QueryRewriter(llm))

    user_settings = SettingsService(settings, SettingsRepository(db))
    return ServiceContainer(
        settings=settings,
        db=db,
        embedder=embedder,
        store=store,
        llm=llm,
        pipeline=pipeline,
        auth=AuthService(settings, UserRepository(db), SessionRepository(db), settings.resolve_secret_key()),
        documents=DocumentService(settings, DocumentRepository(db), pipeline, user_settings),
        chat=ChatService(
            settings, pipeline, ConversationRepository(db), MessageRepository(db), QueryLogRepository(db), user_settings
        ),
        analytics=AnalyticsService(db),
        user_settings=user_settings,
    )
