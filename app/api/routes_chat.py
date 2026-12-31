"""Ask questions, debug retrieval and manage conversations."""

from __future__ import annotations

from fastapi import APIRouter, Response

from app.api.deps import Container, CurrentUser
from app.models.schemas import (
    ChatRequest,
    ChatResponse,
    ConversationOut,
    MessageOut,
    RetrievalDebugRequest,
    RetrievalDebugResponse,
)

router = APIRouter(tags=["chat"])


@router.post("/chat", response_model=ChatResponse)
def chat(body: ChatRequest, container: Container, user: CurrentUser) -> ChatResponse:
    """Answer a question using the signed-in user's documents."""
    return ChatResponse(**container.chat.ask(user, body))


@router.post("/retrieval/debug", response_model=RetrievalDebugResponse)
def retrieval_debug(body: RetrievalDebugRequest, container: Container, user: CurrentUser) -> RetrievalDebugResponse:
    """Run retrieval only (no language model) and return every score, for tuning and debugging."""
    return RetrievalDebugResponse(**container.chat.debug_retrieval(user, body))


@router.get("/conversations", response_model=list[ConversationOut])
def list_conversations(container: Container, user: CurrentUser) -> list[ConversationOut]:
    return [ConversationOut(**c) for c in container.chat.list_conversations(user)]


@router.get("/conversations/{conversation_id}/messages", response_model=list[MessageOut])
def conversation_messages(conversation_id: str, container: Container, user: CurrentUser) -> list[MessageOut]:
    return [MessageOut(**m) for m in container.chat.get_messages(user, conversation_id)]


@router.delete("/conversations/{conversation_id}", status_code=204)
def delete_conversation(conversation_id: str, container: Container, user: CurrentUser) -> Response:
    container.chat.delete_conversation(user, conversation_id)
    return Response(status_code=204)


@router.delete("/conversations", status_code=204)
def clear_conversations(container: Container, user: CurrentUser) -> Response:
    container.chat.clear_all(user)
    return Response(status_code=204)
