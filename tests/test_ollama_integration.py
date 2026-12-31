"""Integration tests that talk to a real Ollama server and a real sentence-transformer model.

They are skipped by default because they need Ollama running with the configured model and
the embedding model downloaded. To run them::

    ollama serve                      # in another terminal
    ollama pull qwen3:4b
    $env:RUN_OLLAMA_TESTS = "1"       # PowerShell   (Linux/macOS: export RUN_OLLAMA_TESTS=1)
    python -m pytest tests/test_ollama_integration.py -v

``OLLAMA_MODEL`` and ``OLLAMA_BASE_URL`` are read from the environment or ``.env`` as usual.

Reasoning models (the default ``qwen3:4b`` is one) think for hundreds of tokens before answering, so
these tests allow ``OLLAMA_TEST_MAX_TOKENS`` (default 1500) tokens and up to 15 minutes per call; on a
CPU-only laptop the whole file takes about 5-15 minutes. A non-reasoning model finishes in seconds.
"""

from __future__ import annotations

import os

import pytest

from app.config import Settings
from app.rag.llm import ChatMessage, OllamaLLM
from tests.conftest import SAMPLE_DIR, STRONG_PASSWORD

MAX_TOKENS = int(os.environ.get("OLLAMA_TEST_MAX_TOKENS", "1500"))
TIMEOUT_SECONDS = 900

pytestmark = [
    pytest.mark.integration,
    pytest.mark.slow,
    pytest.mark.skipif(os.environ.get("RUN_OLLAMA_TESTS") != "1", reason="set RUN_OLLAMA_TESTS=1 to run tests that need Ollama"),
]


@pytest.fixture(scope="module")
def llm() -> OllamaLLM:
    model = OllamaLLM(Settings(_env_file=None, llm_max_tokens=MAX_TOKENS, llm_timeout_seconds=TIMEOUT_SECONDS))
    status = model.status()
    if not status["reachable"]:
        pytest.skip("Ollama is not reachable (run `ollama serve`)")
    if not status["model_available"]:
        pytest.skip(f"model {model.name!r} is not pulled (run `ollama pull {model.name}`)")
    return model


def test_ollama_answers_a_simple_prompt(llm):
    reply = llm.generate([ChatMessage("user", "Reply with exactly one word: pong")], temperature=0.0)
    assert reply.strip() and "<think>" not in reply and "</think>" not in reply


def test_end_to_end_with_real_models(tmp_path, llm):
    """Register -> upload -> ask, with the real embedding model, ChromaDB and Ollama."""
    from fastapi.testclient import TestClient

    from app.main import create_app
    from app.services.container import build_container

    settings = Settings(
        _env_file=None, environment="test", data_dir=tmp_path, secret_key="integration-secret-key-integration-12345",
        embedding_backend="sentence-transformers", llm_backend="ollama", ingest_sync=True,
        llm_max_tokens=MAX_TOKENS, llm_timeout_seconds=TIMEOUT_SECONDS,
    )
    container = build_container(settings)
    try:
        with TestClient(create_app(settings, container)) as client:
            token = client.post("/api/auth/register", json={"email": "it@example.com", "name": "IT", "password": STRONG_PASSWORD}).json()["token"]
            headers = {"Authorization": f"Bearer {token}"}
            path = SAMPLE_DIR / "employee_handbook.md"
            upload = client.post("/api/documents", headers=headers, files=[("files", (path.name, path.read_bytes(), "text/markdown"))])
            assert upload.status_code in (200, 201, 202), upload.text
            reply = client.post("/api/chat", headers=headers, json={"question": "What is the dress code?"}).json()
            assert reply["status"] == "answered"
            assert reply["citations"] and all(c["filename"] == "employee_handbook.md" for c in reply["citations"])
            assert any(c["cited"] for c in reply["citations"]), "the answer should cite at least one excerpt"
            assert "casual" in reply["answer"].lower()
    finally:
        container.shutdown()
