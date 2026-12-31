"""Chat: conversations, memory, and answering questions."""

from __future__ import annotations

import dataclasses
import logging
from typing import Any

from app.config import Settings
from app.core.exceptions import NotFoundError
from app.database.repositories import ConversationRepository, MessageRepository, QueryLogRepository
from app.models.domain import AnswerResult, HistoryTurn, QueryOptions, RetrievalResult
from app.models.schemas import ChatRequest, RetrievalDebugRequest
from app.rag.pipeline import RAGPipeline
from app.services.settings_service import SettingsService

logger = logging.getLogger(__name__)


def retrieval_to_dict(retrieval: RetrievalResult) -> dict[str, Any]:
    """Serialise a retrieval result for the API (this is what the debugging UI shows)."""
    return {
        "query": retrieval.query,
        "mode": retrieval.mode,
        "reranked": retrieval.reranked,
        "semantic_candidates": retrieval.semantic_candidates,
        "keyword_candidates": retrieval.keyword_candidates,
        "chunks": [
            {
                "rank": item.rank,
                "chunk_id": item.chunk.id,
                "document_id": item.chunk.document_id,
                "filename": item.chunk.filename,
                "page": item.chunk.page,
                "section": item.chunk.section,
                "text": item.chunk.text,
                "semantic": round(item.semantic, 4),
                "keyword": round(item.keyword, 4),
                "bm25": round(item.bm25, 4),
                "fused": round(item.fused, 5),
                "relevance": round(item.relevance, 4),
                "rerank": None if item.rerank is None else round(item.rerank, 4),
                "found_by": item.found_by,
            }
            for item in retrieval.chunks
        ],
    }


class ChatService:
    def __init__(
        self,
        settings: Settings,
        pipeline: RAGPipeline,
        conversations: ConversationRepository,
        messages: MessageRepository,
        query_logs: QueryLogRepository,
        user_settings: SettingsService,
    ) -> None:
        self.settings = settings
        self.pipeline = pipeline
        self.conversations = conversations
        self.messages = messages
        self.query_logs = query_logs
        self.user_settings = user_settings

    # ---------------------------------------------------------------- options
    def _options(self, user_id: int, request: ChatRequest | RetrievalDebugRequest, include_prompt: bool = False) -> QueryOptions:
        prefs = self.user_settings.get(user_id)
        return QueryOptions(
            top_k=request.top_k or prefs.top_k,
            mode=request.retrieval_mode or prefs.retrieval_mode,
            use_reranker=prefs.use_reranker if request.use_reranker is None else request.use_reranker,
            document_ids=request.document_ids or None,
            file_types=request.file_types or None,
            include_prompt=include_prompt,
        )

    # ------------------------------------------------------------------- ask
    def ask(self, user: dict[str, Any], request: ChatRequest) -> dict[str, Any]:
        conversation = None
        history: list[HistoryTurn] = []
        if request.conversation_id:
            conversation = self.conversations.get(request.conversation_id, user["id"])
            if conversation is None:
                raise NotFoundError("Conversation not found.")
            stored = self.messages.list_for_conversation(conversation["id"], limit=self.settings.history_turns * 2)
            history = [HistoryTurn(role=m["role"], content=m["content"]) for m in stored]

        options = self._options(user["id"], request, include_prompt=request.debug)
        result = self.pipeline.answer(request.question, user["id"], history, options)

        if conversation is None:
            conversation = self.conversations.create(user["id"], request.question)
        self.messages.add(conversation["id"], "user", request.question)
        extra = self._assistant_extra(result)
        message_id = self.messages.add(conversation["id"], "assistant", result.answer, extra)
        self.conversations.touch(conversation["id"])
        self.query_logs.add(
            owner_id=user["id"],
            conversation_id=conversation["id"],
            question=request.question,
            status=result.status,
            confidence=result.confidence,
            chunks_used=result.context_chunks,
            rewrite_ms=result.rewrite_ms,
            retrieval_ms=result.retrieval_ms,
            llm_ms=result.llm_ms,
            total_ms=result.total_ms,
        )
        logger.info(
            "Answered question (status=%s, confidence=%s, chunks=%d, total=%.0f ms)",
            result.status, result.confidence, result.context_chunks, result.total_ms,
        )
        return {
            "conversation_id": conversation["id"],
            "message_id": message_id,
            "answer": result.answer,
            "status": result.status,
            "citations": [dataclasses.asdict(c) for c in result.citations],
            "confidence": result.confidence,
            "confidence_score": round(result.confidence_score, 4),
            "standalone_question": result.standalone_question,
            "retrieval": retrieval_to_dict(result.retrieval),
            "latency": {
                "rewrite_ms": round(result.rewrite_ms, 1),
                "retrieval_ms": round(result.retrieval_ms, 1),
                "llm_ms": round(result.llm_ms, 1),
                "total_ms": round(result.total_ms, 1),
            },
            "model": result.model,
            "context_chunks": result.context_chunks,
            "context_truncated": result.context_truncated,
            "notice": result.notice,
            "prompt": result.prompt,
        }

    @staticmethod
    def _assistant_extra(result: AnswerResult) -> dict[str, Any]:
        return {
            "status": result.status,
            "citations": [dataclasses.asdict(c) for c in result.citations],
            "confidence": result.confidence,
            "confidence_score": round(result.confidence_score, 4),
            "standalone_question": result.standalone_question,
            "latency": {
                "rewrite_ms": round(result.rewrite_ms, 1),
                "retrieval_ms": round(result.retrieval_ms, 1),
                "llm_ms": round(result.llm_ms, 1),
                "total_ms": round(result.total_ms, 1),
            },
            "model": result.model,
            "retrieval": retrieval_to_dict(result.retrieval),
        }

    # ----------------------------------------------------- retrieval debugging
    def debug_retrieval(self, user: dict[str, Any], request: RetrievalDebugRequest) -> dict[str, Any]:
        options = self._options(user["id"], request)
        result = self.pipeline.retrieve(request.query.strip(), user["id"], options)
        return {
            "retrieval": retrieval_to_dict(result),
            "confidence": result.confidence,
            "confidence_score": round(result.confidence_score, 4),
            "latency_ms": round(result.latency_ms, 1),
        }

    # ---------------------------------------------------------- conversations
    def list_conversations(self, user: dict[str, Any]) -> list[dict[str, Any]]:
        return self.conversations.list_for_owner(user["id"])

    def get_messages(self, user: dict[str, Any], conversation_id: str) -> list[dict[str, Any]]:
        if self.conversations.get(conversation_id, user["id"]) is None:
            raise NotFoundError("Conversation not found.")
        return self.messages.list_for_conversation(conversation_id)

    def delete_conversation(self, user: dict[str, Any], conversation_id: str) -> None:
        if not self.conversations.delete(conversation_id, user["id"]):
            raise NotFoundError("Conversation not found.")

    def clear_all(self, user: dict[str, Any]) -> int:
        return self.conversations.delete_all(user["id"])
