"""A small client for the RAGFlow AI HTTP API (used by every Streamlit page)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, BinaryIO

import requests

DEFAULT_API_URL = "http://127.0.0.1:8000"
_CONNECT_TIMEOUT = 5
_READ_TIMEOUT = 600  # answering on a CPU can take minutes


class ApiError(Exception):
    """An error returned by (or while reaching) the API, with a message safe to show to users."""

    def __init__(self, message: str, status: int = 0, code: str = "error") -> None:
        super().__init__(message)
        self.message, self.status, self.code = message, status, code


def default_api_url() -> str:
    """``API_BASE_URL`` from the environment, then from a local ``.env`` file, then localhost."""
    value = os.getenv("API_BASE_URL")
    if not value:
        env_file = Path(__file__).resolve().parent.parent / ".env"
        if env_file.exists():
            for line in env_file.read_text(encoding="utf-8").splitlines():
                key, _, raw = line.partition("=")
                if key.strip() == "API_BASE_URL" and raw.strip():
                    value = raw.strip().strip("\"'")
    return (value or DEFAULT_API_URL).rstrip("/")


class ApiClient:
    def __init__(self, base_url: str | None = None, token: str | None = None) -> None:
        self.base_url = (base_url or default_api_url()).rstrip("/")
        self.token = token
        self._session = requests.Session()

    # ------------------------------------------------------------------ plumbing
    def _request(self, method: str, path: str, **kwargs: Any) -> Any:
        headers = kwargs.pop("headers", {})
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        try:
            response = self._session.request(
                method, f"{self.base_url}/api{path}", headers=headers,
                timeout=kwargs.pop("timeout", (_CONNECT_TIMEOUT, _READ_TIMEOUT)), **kwargs,
            )
        except requests.ConnectionError as exc:
            raise ApiError(
                f"Cannot reach the RAGFlow API at {self.base_url}. Is the backend running? "
                "(uvicorn app.main:app --reload)", code="unreachable",
            ) from exc
        except requests.Timeout as exc:
            raise ApiError("The request took too long. The language model may still be loading; try again.", code="timeout") from exc
        if response.status_code >= 400:
            message, code = f"Request failed ({response.status_code}).", "error"
            try:
                body = response.json().get("error", {})
                message, code = body.get("message", message), body.get("code", code)
                problems = body.get("details", {}).get("problems", [])[:3]
                if problems:
                    detail = "; ".join(
                        f"{p['field']}: {p['message']}" if p.get("field") else str(p.get("message", ""))
                        for p in problems
                    )
                    message = f"{message.rstrip('.')}: {detail}"
            except ValueError:
                pass
            raise ApiError(message, response.status_code, code)
        if response.status_code == 204 or not response.content:
            return None
        return response.json()

    # ---------------------------------------------------------------------- auth
    def register(self, email: str, name: str, password: str) -> dict[str, Any]:
        return self._request("POST", "/auth/register", json={"email": email, "name": name, "password": password})

    def login(self, email: str, password: str) -> dict[str, Any]:
        return self._request("POST", "/auth/login", json={"email": email, "password": password})

    def logout(self) -> None:
        self._request("POST", "/auth/logout")

    def me(self) -> dict[str, Any]:
        return self._request("GET", "/auth/me")

    # ------------------------------------------------------------------- system
    def health(self) -> dict[str, Any]:
        return self._request("GET", "/health", timeout=(2, 5))

    def system(self) -> dict[str, Any]:
        return self._request("GET", "/system", timeout=(3, 10))

    def analytics(self) -> dict[str, Any]:
        return self._request("GET", "/analytics/summary")

    def get_settings(self) -> dict[str, Any]:
        return self._request("GET", "/settings")

    def save_settings(self, values: dict[str, Any]) -> dict[str, Any]:
        return self._request("PUT", "/settings", json=values)

    def reset_settings(self) -> dict[str, Any]:
        return self._request("DELETE", "/settings")

    # ---------------------------------------------------------------- documents
    def list_documents(self) -> list[dict[str, Any]]:
        return self._request("GET", "/documents")

    def upload_document(self, filename: str, stream: BinaryIO | bytes, chunk_size: int | None = None, chunk_overlap: int | None = None) -> dict[str, Any]:
        data = {k: str(v) for k, v in (("chunk_size", chunk_size), ("chunk_overlap", chunk_overlap)) if v is not None}
        result = self._request("POST", "/documents", files=[("files", (filename, stream, "application/octet-stream"))], data=data)
        return result["results"][0]

    def delete_document(self, document_id: str) -> None:
        self._request("DELETE", f"/documents/{document_id}")

    def reprocess_document(self, document_id: str, chunk_size: int | None = None, chunk_overlap: int | None = None) -> dict[str, Any]:
        body = {k: v for k, v in (("chunk_size", chunk_size), ("chunk_overlap", chunk_overlap)) if v is not None}
        return self._request("POST", f"/documents/{document_id}/reprocess", json=body)

    # --------------------------------------------------------------------- chat
    def chat(self, question: str, conversation_id: str | None = None, **options: Any) -> dict[str, Any]:
        body = {"question": question, "conversation_id": conversation_id, **{k: v for k, v in options.items() if v is not None}}
        return self._request("POST", "/chat", json=body)

    def debug_retrieval(self, query: str, **options: Any) -> dict[str, Any]:
        return self._request("POST", "/retrieval/debug", json={"query": query, **{k: v for k, v in options.items() if v is not None}})

    def list_conversations(self) -> list[dict[str, Any]]:
        return self._request("GET", "/conversations")

    def conversation_messages(self, conversation_id: str) -> list[dict[str, Any]]:
        return self._request("GET", f"/conversations/{conversation_id}/messages")

    def delete_conversation(self, conversation_id: str) -> None:
        self._request("DELETE", f"/conversations/{conversation_id}")

    def clear_conversations(self) -> None:
        self._request("DELETE", "/conversations")
