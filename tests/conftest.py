"""Shared fixtures.

The automated tests never need Ollama or a model download: they use a deterministic
``HashEmbedder`` and a scripted ``FakeLLM``. Tests that need the real thing are marked
``slow`` or ``integration`` and skip themselves when it is unavailable.
"""

from __future__ import annotations

import itertools
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.config import PROJECT_ROOT, Settings
from app.main import create_app
from app.rag.embeddings import HashEmbedder
from app.rag.llm import FakeLLM
from app.rag.reranker import LexicalReranker
from app.services.container import ServiceContainer, build_container

SAMPLE_DIR = PROJECT_ROOT / "sample_documents"
STRONG_PASSWORD = "Sup3rSecret-pass"


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None,
        environment="test",
        data_dir=tmp_path / "data",
        secret_key="test-secret-key-test-secret-key-1234",
        embedding_backend="hash",
        llm_backend="fake",
        ingest_sync=True,
        login_max_attempts=3,
        max_upload_mb=1,
    )


@pytest.fixture
def container(settings: Settings) -> Iterator[ServiceContainer]:
    built = build_container(settings, embedder=HashEmbedder(), llm=FakeLLM(), reranker=LexicalReranker())
    yield built
    built.shutdown()


@pytest.fixture
def fake_llm(container: ServiceContainer) -> FakeLLM:
    assert isinstance(container.llm, FakeLLM)
    return container.llm


@pytest.fixture
def client(settings: Settings, container: ServiceContainer) -> Iterator[TestClient]:
    app = create_app(settings, container)
    # raise_server_exceptions=False lets us check that unexpected errors become clean 500 responses
    with TestClient(app, raise_server_exceptions=False) as test_client:
        yield test_client


_counter = itertools.count(1)


@pytest.fixture
def make_user(client: TestClient):
    """Register a new user and return their Authorization headers."""

    def _make(email: str | None = None, name: str = "Test User") -> dict[str, str]:
        email = email or f"user{next(_counter)}@example.com"
        response = client.post("/api/auth/register", json={"email": email, "name": name, "password": STRONG_PASSWORD})
        assert response.status_code == 201, response.text
        return {"Authorization": f"Bearer {response.json()['token']}"}

    return _make


@pytest.fixture
def auth(make_user) -> dict[str, str]:
    """Headers of a signed-in user (the first user, who is also the administrator)."""
    return make_user("admin@example.com", "Admin User")


@pytest.fixture
def upload(client: TestClient):
    """Upload a file for the given user and return the response."""

    def _upload(headers: dict[str, str], path: Path | None = None, *, name: str | None = None, content: bytes | None = None):
        data = content if content is not None else Path(path).read_bytes()
        filename = name or Path(path).name
        return client.post("/api/documents", headers=headers, files=[("files", (filename, data, "application/octet-stream"))])

    return _upload


@pytest.fixture
def indexed_user(auth: dict[str, str], upload) -> dict[str, str]:
    """A user who has already uploaded and indexed all five sample documents."""
    for path in sorted(SAMPLE_DIR.iterdir()):
        if path.suffix.lower() in (".pdf", ".docx", ".txt", ".md"):
            response = upload(auth, path)
            assert response.status_code in (200, 201), response.text
    return auth


def ask(client: TestClient, headers: dict[str, str], question: str, **extra: Any) -> dict[str, Any]:
    response = client.post("/api/chat", headers=headers, json={"question": question, **extra})
    assert response.status_code == 200, response.text
    return response.json()
