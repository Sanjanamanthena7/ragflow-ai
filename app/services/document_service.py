"""Document management: upload, duplicate detection, background processing, delete, reprocess."""

from __future__ import annotations

import hashlib
import logging
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, BinaryIO

from app.config import Settings
from app.core.exceptions import AppError, BadRequestError, NotFoundError, PayloadTooLargeError
from app.database.repositories import DocumentRepository
from app.rag.chunking import validate_chunk_settings
from app.rag.pipeline import RAGPipeline
from app.services.settings_service import SettingsService
from app.utils.files import require_allowed_extension, retry_file_operation, sanitize_filename, validate_file_content

logger = logging.getLogger(__name__)

_READ_BLOCK = 1024 * 1024


class DocumentService:
    def __init__(
        self,
        settings: Settings,
        docs: DocumentRepository,
        pipeline: RAGPipeline,
        user_settings: SettingsService,
    ) -> None:
        self.settings = settings
        self.docs = docs
        self.pipeline = pipeline
        self.user_settings = user_settings
        # One worker: embedding models are memory hungry, so documents are processed one at a time.
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ingest")
        settings.ensure_directories()

    # ----------------------------------------------------------------- upload
    def save_upload(
        self,
        user: dict[str, Any],
        filename: str,
        stream: BinaryIO,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
    ) -> tuple[dict[str, Any], bool]:
        """Validate and store one uploaded file and queue it for processing.

        Returns ``(document_row, is_duplicate)``. A duplicate (same content already uploaded by
        this user) is not stored again; the existing document is returned instead.
        """
        display_name = sanitize_filename(filename or "document")
        extension = require_allowed_extension(display_name)
        prefs = self.user_settings.get(user["id"])
        size = chunk_size or prefs.chunk_size
        overlap = prefs.chunk_overlap if chunk_overlap is None else chunk_overlap
        validate_chunk_settings(size, overlap)

        upload_dir = self.settings.upload_dir
        upload_dir.mkdir(parents=True, exist_ok=True)
        temp_path = upload_dir / f".incoming-{uuid.uuid4().hex}.part"
        digest = hashlib.sha256()
        total = 0
        try:
            with temp_path.open("wb") as out:
                while block := stream.read(_READ_BLOCK):
                    total += len(block)
                    if total > self.settings.max_upload_bytes:
                        raise PayloadTooLargeError(
                            f"'{display_name}' is larger than the {self.settings.max_upload_mb} MB limit."
                        )
                    digest.update(block)
                    out.write(block)
            validate_file_content(temp_path, extension)
            content_hash = digest.hexdigest()

            existing = self.docs.find_by_hash(user["id"], content_hash)
            if existing:
                return existing, True

            stored_name = f"{uuid.uuid4().hex}.{extension}"
            retry_file_operation(lambda: temp_path.replace(upload_dir / stored_name))
            document = self.docs.create(
                owner_id=user["id"],
                filename=display_name,
                stored_name=stored_name,
                file_type=extension,
                size_bytes=total,
                content_hash=content_hash,
                chunk_size=size,
                chunk_overlap=overlap,
            )
        finally:
            try:
                retry_file_operation(lambda: temp_path.unlink(missing_ok=True), attempts=4)
            except OSError:  # a leftover ".part" file is harmless; never hide the real result because of it
                logger.warning("Could not remove a temporary upload file")

        self.enqueue(document["id"])
        return document, False

    # -------------------------------------------------------------- processing
    def enqueue(self, document_id: str) -> None:
        """Process now (tests) or in the background worker (normal operation)."""
        if self.settings.ingest_sync:
            self.process(document_id)
        else:
            self._executor.submit(self.process, document_id)

    def process(self, document_id: str) -> None:
        """Extract, chunk, embed and index one document, recording the outcome in the database."""
        document = self.docs.get(document_id)
        if document is None:
            return
        self.docs.set_status(document_id, "processing")
        started = time.perf_counter()
        try:
            result = self.pipeline.ingest_file(
                path=self._stored_path(document["stored_name"]),
                document_id=document_id,
                owner_id=document["owner_id"],
                filename=document["filename"],
                file_type=document["file_type"],
                chunk_size=document["chunk_size"],
                chunk_overlap=document["chunk_overlap"],
            )
            if self.docs.get(document_id) is None:  # deleted while it was being processed
                self.pipeline.delete_document(document["owner_id"], document_id)
                return
            self.docs.mark_ready(
                document_id,
                page_count=result.page_count,
                chunk_count=result.chunk_count,
                embedding_model=self.pipeline.embedder.name,
                processing_ms=int((time.perf_counter() - started) * 1000),
            )
        except AppError as exc:
            logger.warning("Processing document %s failed: %s", document_id, exc.message)
            self.pipeline.delete_document(document["owner_id"], document_id)
            self.docs.mark_failed(document_id, exc.message)
        except Exception:
            logger.exception("Unexpected error while processing document %s", document_id)
            self.pipeline.delete_document(document["owner_id"], document_id)
            self.docs.mark_failed(document_id, "Unexpected error while processing the file.")

    def recover_interrupted(self) -> int:
        """After a restart, requeue documents that were waiting or half-processed."""
        pending = self.docs.list_by_status("queued", "processing")
        for document in pending:
            self.enqueue(document["id"])
        return len(pending)

    # ------------------------------------------------------------------ CRUD
    def list(self, user: dict[str, Any]) -> list[dict[str, Any]]:
        return self.docs.list_for_owner(user["id"])

    def get(self, user: dict[str, Any], document_id: str) -> dict[str, Any]:
        document = self.docs.get_for_owner(document_id, user["id"])
        if document is None:
            raise NotFoundError("Document not found.")
        return document

    def delete(self, user: dict[str, Any], document_id: str) -> None:
        document = self.get(user, document_id)
        self.pipeline.delete_document(user["id"], document_id)
        stored = self._stored_path(document["stored_name"])
        try:
            retry_file_operation(lambda: stored.unlink(missing_ok=True), attempts=5)
        except OSError:
            # Still locked (for example by a scanner). The record and the index entries are removed
            # anyway so the document disappears for the user; the leftover file has a random name.
            logger.warning("Could not delete stored file for document %s", document_id)
        self.docs.delete(document_id)

    def reprocess(
        self,
        user: dict[str, Any],
        document_id: str,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
    ) -> dict[str, Any]:
        document = self.get(user, document_id)
        if document["status"] == "processing":
            raise BadRequestError("This document is being processed right now. Try again in a moment.")
        if not self._stored_path(document["stored_name"]).exists():
            raise NotFoundError("The original file is missing, so it cannot be reprocessed. Please upload it again.")
        size = chunk_size or document["chunk_size"]
        overlap = document["chunk_overlap"] if chunk_overlap is None else chunk_overlap
        validate_chunk_settings(size, overlap)
        self.docs.set_chunking(document_id, size, overlap)
        self.docs.set_status(document_id, "queued")
        self.enqueue(document_id)
        return self.get(user, document_id)

    def shutdown(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=True)

    # ---------------------------------------------------------------- helpers
    def _stored_path(self, stored_name: str) -> Path:
        """Resolve a stored file name and make sure it cannot point outside the upload folder."""
        base = self.settings.upload_dir.resolve()
        path = (base / stored_name).resolve()
        if path.parent != base:
            raise BadRequestError("Invalid stored file path.")
        return path
