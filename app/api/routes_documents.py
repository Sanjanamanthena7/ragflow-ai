"""Upload, list, delete and reprocess documents."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, File, Form, Response, UploadFile

from app.api.deps import Container, CurrentUser
from app.core.exceptions import AppError, BadRequestError
from app.models.schemas import DocumentOut, ReprocessRequest, UploadItem, UploadResponse

router = APIRouter(prefix="/documents", tags=["documents"])

MAX_FILES_PER_REQUEST = 20


@router.post("", response_model=UploadResponse, status_code=201)
def upload_documents(
    response: Response,
    container: Container,
    user: CurrentUser,
    files: Annotated[list[UploadFile], File(description="One or more PDF, DOCX, TXT or MD files")],
    chunk_size: Annotated[int | None, Form(ge=100, le=4000)] = None,
    chunk_overlap: Annotated[int | None, Form(ge=0, le=2000)] = None,
) -> UploadResponse:
    """Upload files. Each file is validated, de-duplicated and queued for processing.

    With a single file, a rejected upload returns the matching HTTP error (415, 413, 422, ...).
    With several files, each file gets its own result entry instead.
    """
    if len(files) > MAX_FILES_PER_REQUEST:
        raise BadRequestError(f"Please upload at most {MAX_FILES_PER_REQUEST} files at a time.")
    results: list[UploadItem] = []
    for upload in files:
        name = upload.filename or "document"
        try:
            document, duplicate = container.documents.save_upload(user, name, upload.file, chunk_size, chunk_overlap)
        except AppError as exc:
            if len(files) == 1:
                raise
            results.append(UploadItem(filename=name, outcome="rejected", error=exc.message))
            continue
        results.append(
            UploadItem(
                filename=document["filename"],
                outcome="duplicate" if duplicate else "queued",
                document=DocumentOut(**document),
            )
        )
    if not any(item.outcome == "queued" for item in results):
        response.status_code = 200
    return UploadResponse(results=results)


@router.get("", response_model=list[DocumentOut])
def list_documents(container: Container, user: CurrentUser) -> list[DocumentOut]:
    return [DocumentOut(**d) for d in container.documents.list(user)]


@router.get("/{document_id}", response_model=DocumentOut)
def get_document(document_id: str, container: Container, user: CurrentUser) -> DocumentOut:
    return DocumentOut(**container.documents.get(user, document_id))


@router.delete("/{document_id}", status_code=204)
def delete_document(document_id: str, container: Container, user: CurrentUser) -> Response:
    container.documents.delete(user, document_id)
    return Response(status_code=204)


@router.post("/{document_id}/reprocess", response_model=DocumentOut, status_code=202)
def reprocess_document(
    document_id: str,
    container: Container,
    user: CurrentUser,
    body: ReprocessRequest | None = None,
) -> DocumentOut:
    body = body or ReprocessRequest()
    document = container.documents.reprocess(user, document_id, body.chunk_size, body.chunk_overlap)
    return DocumentOut(**document)
