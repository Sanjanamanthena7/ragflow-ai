"""The RAG pipeline: ingestion (documents -> vectors) and answering (question -> grounded answer).

Ingestion:   extract text -> clean -> chunk -> embed -> store in ChromaDB.
Answering:   rewrite follow-up -> retrieve (hybrid, optional rerank) -> build context ->
             generate with the LLM -> validate citations -> report confidence and latencies.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path

from app.config import Settings
from app.core.exceptions import DocumentParseError, LLMUnavailableError
from app.models.domain import (
    AnswerResult,
    HistoryTurn,
    QueryOptions,
    RetrievalResult,
)
from app.rag.chunking import chunk_document
from app.rag.citations import build_citations
from app.rag.context import build_context
from app.rag.embeddings import Embedder
from app.rag.keyword import KeywordIndex
from app.rag.llm import ChatMessage, LLMClient
from app.rag.loaders import load_document
from app.rag.prompts import NO_ANSWER_TEXT, QUESTION_TEMPLATE, SYSTEM_PROMPT, is_no_answer
from app.rag.query_rewriter import QueryRewriter
from app.rag.retriever import HybridRetriever
from app.rag.vector_store import VectorStore
from app.utils.timing import Timer

logger = logging.getLogger(__name__)

_CITATION_MARKER = re.compile(r"\s*\[\d+(?:\s*[,;]\s*\d+)*\]")


@dataclass
class IngestResult:
    page_count: int | None
    chunk_count: int


class RAGPipeline:
    def __init__(
        self,
        settings: Settings,
        embedder: Embedder,
        store: VectorStore,
        keyword_index: KeywordIndex,
        retriever: HybridRetriever,
        llm: LLMClient,
        rewriter: QueryRewriter,
    ) -> None:
        self.settings = settings
        self.embedder = embedder
        self.store = store
        self.keyword_index = keyword_index
        self.retriever = retriever
        self.llm = llm
        self.rewriter = rewriter

    # ------------------------------------------------------------- ingestion
    def ingest_file(
        self,
        *,
        path: Path,
        document_id: str,
        owner_id: int,
        filename: str,
        file_type: str,
        chunk_size: int,
        chunk_overlap: int,
    ) -> IngestResult:
        """Run stages 1-6 for one file. Re-running replaces the document's old vectors."""
        parsed = load_document(path, file_type, max_pdf_pages=self.settings.max_pdf_pages)
        chunks = chunk_document(
            parsed,
            document_id=document_id,
            owner_id=owner_id,
            filename=filename,
            file_type=file_type,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        if not chunks:
            raise DocumentParseError("The document has too little text to index.")
        embeddings = self.embedder.embed_documents([c.embedding_text for c in chunks])
        self.store.delete_document(document_id)  # makes reprocessing idempotent
        self.store.upsert(chunks, embeddings)
        self.keyword_index.invalidate(owner_id)
        logger.info("Indexed document %s: %d chunks", document_id, len(chunks))
        return IngestResult(page_count=parsed.page_count, chunk_count=len(chunks))

    def delete_document(self, owner_id: int, document_id: str) -> None:
        self.store.delete_document(document_id)
        self.keyword_index.invalidate(owner_id)

    # -------------------------------------------------------------- retrieval
    def retrieve(self, query: str, owner_id: int, options: QueryOptions) -> RetrievalResult:
        """Retrieval only (no LLM). Powers the Retrieval Lab / debugging page."""
        return self.retriever.retrieve(query, owner_id, options)

    # --------------------------------------------------------------- answering
    def answer(
        self,
        question: str,
        owner_id: int,
        history: list[HistoryTurn],
        options: QueryOptions,
    ) -> AnswerResult:
        with Timer() as total:
            with Timer() as rewrite_timer:
                standalone = self.rewriter.rewrite(question, history)
            retrieval = self.retriever.retrieve(standalone, owner_id, options)
            result = self._generate(question, standalone, retrieval, history, options)
        result.rewrite_ms = rewrite_timer.ms
        result.retrieval_ms = retrieval.latency_ms
        result.total_ms = total.ms
        return result

    def _generate(
        self,
        question: str,
        standalone: str,
        retrieval: RetrievalResult,
        history: list[HistoryTurn],
        options: QueryOptions,
    ) -> AnswerResult:
        base = dict(
            standalone_question=standalone,
            retrieval=retrieval,
            confidence=retrieval.confidence,
            confidence_score=retrieval.confidence_score,
            model=self.llm.name,
        )
        # Not enough evidence: say so instead of letting a model guess.
        if not retrieval.chunks or retrieval.confidence_score < self.settings.min_relevance:
            return AnswerResult(answer=NO_ANSWER_TEXT, status="no_answer", citations=[], **base)  # type: ignore[arg-type]

        context = build_context(retrieval.chunks, self.settings.context_token_budget)
        messages = self._build_messages(standalone, context.text, history)
        prompt = "\n\n".join(f"[{m.role.upper()}]\n{m.content}" for m in messages) if options.include_prompt else None

        with Timer() as llm_timer:
            try:
                raw_answer = self.llm.generate(messages)
                llm_error: LLMUnavailableError | None = None
            except LLMUnavailableError as exc:
                raw_answer, llm_error = "", exc
        common = dict(
            llm_ms=llm_timer.ms,
            context_chunks=len(context.chunks),
            context_truncated=context.truncated,
            prompt=prompt,
        )

        if llm_error is not None:
            _, citations = build_citations("", context, question)
            return AnswerResult(
                answer="The language model could not produce an answer (see the note for the reason), so here are "
                "the most relevant passages from your documents instead.",
                status="llm_unavailable",
                citations=citations,
                notice=llm_error.message,
                **base,  # type: ignore[arg-type]
                **common,  # type: ignore[arg-type]
            )

        if not raw_answer.strip() or is_no_answer(raw_answer):
            return AnswerResult(answer=NO_ANSWER_TEXT, status="no_answer", citations=[], **base, **common)  # type: ignore[arg-type]

        clean_answer, citations = build_citations(raw_answer, context, question)
        return AnswerResult(answer=clean_answer, status="answered", citations=citations, **base, **common)  # type: ignore[arg-type]

    def _build_messages(self, question: str, context_text: str, history: list[HistoryTurn]) -> list[ChatMessage]:
        messages = [ChatMessage("system", SYSTEM_PROMPT)]
        turns = history[-(self.settings.history_turns * 2):] if self.settings.history_turns else []
        for turn in turns:
            # Old [n] markers point at excerpts from earlier questions, so they must not be repeated.
            text = _CITATION_MARKER.sub("", turn.content)[:700]
            messages.append(ChatMessage(turn.role, text))
        messages.append(ChatMessage("user", QUESTION_TEMPLATE.format(context=context_text, question=question)))
        return messages
