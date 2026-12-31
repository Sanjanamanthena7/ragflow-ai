"""End-to-end API tests: sign-up, uploads, chat, isolation, errors, analytics, settings."""

from __future__ import annotations

import io

import pymupdf
import pytest

from app.rag.llm import FakeLLM
from tests.conftest import SAMPLE_DIR, STRONG_PASSWORD, ask


# ------------------------------------------------------------------------- health
def test_health_is_public(client):
    response = client.get("/api/health")
    assert response.status_code == 200 and response.json()["status"] == "ok"
    assert response.headers["X-Request-ID"]


# --------------------------------------------------------------------------- auth
def test_first_user_is_admin_and_second_is_not(client):
    first = client.post("/api/auth/register", json={"email": "a@example.com", "name": "A", "password": STRONG_PASSWORD})
    second = client.post("/api/auth/register", json={"email": "b@example.com", "name": "B", "password": STRONG_PASSWORD})
    assert first.status_code == second.status_code == 201
    assert first.json()["user"]["is_admin"] is True and second.json()["user"]["is_admin"] is False
    assert "password" not in first.text.lower().replace("password_hash", "")


def test_registration_rejects_duplicates_weak_passwords_and_bad_emails(client):
    body = {"email": "dup@example.com", "name": "Dup", "password": STRONG_PASSWORD}
    assert client.post("/api/auth/register", json=body).status_code == 201
    assert client.post("/api/auth/register", json=body).status_code == 409
    assert client.post("/api/auth/register", json={**body, "email": "DUP@example.com"}).status_code == 409
    assert client.post("/api/auth/register", json={**body, "email": "new@example.com", "password": "weak"}).status_code == 400
    assert client.post("/api/auth/register", json={**body, "email": "not-an-email"}).status_code == 400


def test_login_logout_and_me(client, make_user):
    make_user("login@example.com")
    bad = client.post("/api/auth/login", json={"email": "login@example.com", "password": "Wrong-pass-1"})
    assert bad.status_code == 401 and bad.json()["error"]["code"] == "authentication_failed"
    good = client.post("/api/auth/login", json={"email": "LOGIN@example.com", "password": STRONG_PASSWORD})
    assert good.status_code == 200
    headers = {"Authorization": f"Bearer {good.json()['token']}"}
    assert client.get("/api/auth/me", headers=headers).json()["email"] == "login@example.com"
    assert client.post("/api/auth/logout", headers=headers).status_code == 204
    assert client.get("/api/auth/me", headers=headers).status_code == 401


def test_unknown_email_and_wrong_password_look_the_same(client, make_user):
    make_user("real@example.com")
    unknown = client.post("/api/auth/login", json={"email": "nobody@example.com", "password": STRONG_PASSWORD})
    wrong = client.post("/api/auth/login", json={"email": "real@example.com", "password": "Wrong-pass-1"})
    assert unknown.status_code == wrong.status_code == 401
    assert unknown.json()["error"]["message"] == wrong.json()["error"]["message"]


def test_login_is_rate_limited_after_repeated_failures(client, make_user):
    make_user("limited@example.com")
    attempt = {"email": "limited@example.com", "password": "Wrong-pass-1"}
    codes = [client.post("/api/auth/login", json=attempt).status_code for _ in range(3)]
    assert codes == [401, 401, 401]
    blocked = client.post("/api/auth/login", json={"email": "limited@example.com", "password": STRONG_PASSWORD})
    assert blocked.status_code == 429  # even the right password is refused while locked out


@pytest.mark.parametrize(
    "method, path",
    [("get", "/api/documents"), ("get", "/api/auth/me"), ("post", "/api/chat"), ("get", "/api/conversations"),
     ("get", "/api/analytics/summary"), ("get", "/api/settings"), ("delete", "/api/documents/abc")],
)
def test_protected_routes_need_a_token(client, method, path):
    assert getattr(client, method)(path).status_code == 401
    assert getattr(client, method)(path, headers={"Authorization": "Bearer not-a-real-token"}).status_code == 401


# ------------------------------------------------------------------------ uploads
def test_upload_each_supported_type_and_get_ready_status(client, auth, upload):
    for path in sorted(SAMPLE_DIR.iterdir()):
        response = upload(auth, path)
        assert response.status_code == 201, response.text
        item = response.json()["results"][0]
        assert item["outcome"] == "queued" and item["document"]["status"] in ("queued", "ready")
    documents = client.get("/api/documents", headers=auth).json()
    assert len(documents) == 5
    assert all(d["status"] == "ready" and d["chunk_count"] > 0 and d["embedding_model"] for d in documents)
    pdf = next(d for d in documents if d["file_type"] == "pdf")
    assert pdf["page_count"] == 2 and pdf["filename"] == "hr_policy.pdf"


def test_duplicate_upload_is_detected_not_stored_twice(client, auth, upload):
    path = SAMPLE_DIR / "company_overview.txt"
    first = upload(auth, path)
    second = upload(auth, path, name="renamed copy.txt")
    assert first.status_code == 201
    assert second.status_code == 200  # nothing new was queued
    item = second.json()["results"][0]
    assert item["outcome"] == "duplicate" and item["document"]["id"] == first.json()["results"][0]["document"]["id"]
    assert len(client.get("/api/documents", headers=auth).json()) == 1


def test_same_file_by_two_users_is_allowed(client, make_user, upload):
    path = SAMPLE_DIR / "company_overview.txt"
    assert upload(make_user(), path).status_code == 201
    assert upload(make_user(), path).status_code == 201


@pytest.mark.parametrize("name", ["malware.exe", "script.py", "image.png", "noextension", "archive.zip"])
def test_unsupported_file_types_get_415(client, auth, upload, name):
    response = upload(auth, name=name, content=b"data")
    assert response.status_code == 415 and response.json()["error"]["code"] == "unsupported_file_type"


def test_oversized_upload_gets_413(client, auth, upload):
    response = upload(auth, name="big.txt", content=b"a" * (1024 * 1024 + 10))  # limit is 1 MB in tests
    assert response.status_code == 413 and "limit" in response.json()["error"]["message"]


def test_file_with_wrong_content_is_rejected(client, auth, upload):
    response = upload(auth, name="fake.pdf", content=b"MZ this is really an executable")
    assert response.status_code == 422 and client.get("/api/documents", headers=auth).json() == []


def test_unreadable_pdf_is_stored_as_failed_with_a_reason(client, auth, upload):
    blank = pymupdf.open()
    blank.new_page()
    response = upload(auth, name="scan.pdf", content=blank.tobytes())
    assert response.status_code == 201
    document = client.get("/api/documents", headers=auth).json()[0]
    assert document["status"] == "failed" and "text" in document["error"].lower()


def test_failed_document_never_appears_in_search(client, auth, upload):
    upload(auth, name="empty.txt", content=b"   \n\n  ")
    assert client.get("/api/documents", headers=auth).json()[0]["status"] == "failed"
    result = client.post("/api/retrieval/debug", headers=auth, json={"query": "anything"}).json()
    assert result["retrieval"]["chunks"] == []


def test_upload_path_traversal_in_filename_is_neutralised(client, auth, upload, settings):
    response = upload(auth, name="../../evil.txt", content=b"Harmless text about a safe topic for the test.")
    assert response.status_code == 201
    assert response.json()["results"][0]["document"]["filename"] == "evil.txt"
    stored = list(settings.upload_dir.iterdir())
    assert len(stored) == 1 and stored[0].parent == settings.upload_dir and stored[0].name != "evil.txt"


def test_multiple_files_in_one_request_report_each_result(client, auth):
    files = [
        ("files", ("good.txt", b"A short note about the parking policy for staff.", "text/plain")),
        ("files", ("bad.exe", b"MZ", "application/octet-stream")),
    ]
    response = client.post("/api/documents", headers=auth, files=files)
    assert response.status_code == 201
    outcomes = {r["filename"]: r["outcome"] for r in response.json()["results"]}
    assert outcomes == {"good.txt": "queued", "bad.exe": "rejected"}


def test_delete_document_removes_file_vectors_and_record(client, auth, upload, container, settings):
    document = upload(auth, SAMPLE_DIR / "company_overview.txt").json()["results"][0]["document"]
    assert container.store.count() > 0
    assert client.delete(f"/api/documents/{document['id']}", headers=auth).status_code == 204
    assert client.get(f"/api/documents/{document['id']}", headers=auth).status_code == 404
    assert container.store.count() == 0 and list(settings.upload_dir.iterdir()) == []


def test_reprocess_with_new_chunk_size_changes_chunk_count(client, auth, upload):
    document = upload(auth, SAMPLE_DIR / "technical_documentation.md").json()["results"][0]["document"]
    before = client.get(f"/api/documents/{document['id']}", headers=auth).json()
    response = client.post(f"/api/documents/{document['id']}/reprocess", headers=auth, json={"chunk_size": 300, "chunk_overlap": 40})
    assert response.status_code == 202
    after = client.get(f"/api/documents/{document['id']}", headers=auth).json()
    assert after["status"] == "ready" and after["chunk_size"] == 300 and after["chunk_count"] > before["chunk_count"]


def test_reprocess_rejects_invalid_chunk_settings(client, auth, upload):
    document = upload(auth, SAMPLE_DIR / "company_overview.txt").json()["results"][0]["document"]
    response = client.post(f"/api/documents/{document['id']}/reprocess", headers=auth, json={"chunk_size": 200, "chunk_overlap": 150})
    assert response.status_code == 400


# ------------------------------------------------------------------------- chat
def test_chat_answers_with_citations_and_stores_history(client, indexed_user):
    reply = ask(client, indexed_user, "How many days of annual leave do employees get?")
    assert reply["status"] == "answered" and reply["answer"]
    cited = [c for c in reply["citations"] if c["cited"]]
    assert cited and cited[0]["filename"] and cited[0]["snippet"]
    assert reply["confidence"] in ("high", "medium", "low")
    assert set(reply["latency"]) == {"rewrite_ms", "retrieval_ms", "llm_ms", "total_ms"}
    assert reply["retrieval"]["chunks"][0]["rank"] == 1

    messages = client.get(f"/api/conversations/{reply['conversation_id']}/messages", headers=indexed_user).json()
    assert [m["role"] for m in messages] == ["user", "assistant"]
    assert messages[1]["extra"]["citations"]


def test_pdf_citations_include_page_numbers(client, indexed_user):
    reply = ask(client, indexed_user, "What is the maternity leave policy?", file_types=["pdf"])
    pages = {c["page"] for c in reply["citations"] if c["filename"] == "hr_policy.pdf"}
    assert pages and None not in pages


def test_followup_in_same_conversation_uses_history(client, indexed_user, fake_llm):
    fake_llm.responder = lambda m: (
        "How many days of sick leave do employees get?" if "Last question" in m[-1].content else "12 days [1]."
    )
    first = ask(client, indexed_user, "How many days of annual leave do employees get?")
    follow = ask(client, indexed_user, "What about sick leave?", conversation_id=first["conversation_id"])
    assert follow["conversation_id"] == first["conversation_id"]
    assert follow["standalone_question"] == "How many days of sick leave do employees get?"
    messages = client.get(f"/api/conversations/{first['conversation_id']}/messages", headers=indexed_user).json()
    assert len(messages) == 4


def test_question_not_in_documents_gets_clear_no_answer(client, indexed_user):
    reply = ask(client, indexed_user, "zzzxqv blorptastic wumpus")
    assert reply["status"] == "no_answer"
    assert reply["answer"] == "I couldn't find that information in the uploaded documents."
    assert reply["citations"] == []


def test_chat_with_no_documents_uploaded(client, auth):
    reply = ask(client, auth, "What is the leave policy?")
    assert reply["status"] == "no_answer" and reply["confidence"] == "none"


def test_chat_degrades_gracefully_when_model_is_down(client, indexed_user, fake_llm):
    fake_llm.available = False
    reply = ask(client, indexed_user, "How many days of annual leave do employees get?")
    assert reply["status"] == "llm_unavailable" and reply["citations"] and reply["notice"]


def test_debug_flag_returns_the_prompt_only_when_asked(client, indexed_user):
    assert ask(client, indexed_user, "annual leave days")["prompt"] is None
    assert "Document excerpts" in ask(client, indexed_user, "annual leave days", debug=True)["prompt"]


def test_chat_validates_input(client, auth):
    for body in ({"question": ""}, {"question": "   "}, {"question": "x" * 2001}, {"question": "ok", "top_k": 0},
                 {"question": "ok", "retrieval_mode": "magic"}, {"question": "ok", "file_types": ["exe"]}, {}):
        response = client.post("/api/chat", headers=auth, json=body)
        assert response.status_code == 422, body
        assert response.json()["error"]["code"] == "validation_error"


def test_unknown_conversation_gets_404(client, auth):
    assert client.post("/api/chat", headers=auth, json={"question": "hello", "conversation_id": "nope"}).status_code == 404
    assert client.get("/api/conversations/nope/messages", headers=auth).status_code == 404


def test_delete_and_clear_conversations(client, indexed_user):
    first = ask(client, indexed_user, "annual leave days")
    ask(client, indexed_user, "notice period")
    assert len(client.get("/api/conversations", headers=indexed_user).json()) == 2
    assert client.delete(f"/api/conversations/{first['conversation_id']}", headers=indexed_user).status_code == 204
    assert len(client.get("/api/conversations", headers=indexed_user).json()) == 1
    assert client.delete("/api/conversations", headers=indexed_user).status_code == 204
    assert client.get("/api/conversations", headers=indexed_user).json() == []


def test_retrieval_debug_endpoint_exposes_all_scores_without_calling_the_model(client, indexed_user, fake_llm):
    calls_before = len(fake_llm.calls)
    response = client.post("/api/retrieval/debug", headers=indexed_user, json={"query": "notice period", "top_k": 3, "retrieval_mode": "hybrid"})
    assert response.status_code == 200
    body = response.json()
    chunk = body["retrieval"]["chunks"][0]
    assert {"semantic", "keyword", "bm25", "fused", "relevance", "found_by", "text"} <= set(chunk)
    assert len(body["retrieval"]["chunks"]) == 3 and body["confidence"] in ("high", "medium", "low")
    assert len(fake_llm.calls) == calls_before


def test_document_filter_limits_sources(client, indexed_user):
    documents = client.get("/api/documents", headers=indexed_user).json()
    handbook = next(d for d in documents if d["filename"] == "employee_handbook.md")
    reply = ask(client, indexed_user, "leave", document_ids=[handbook["id"]])
    assert {c["filename"] for c in reply["citations"]} <= {"employee_handbook.md"}


# ------------------------------------------------------------------- isolation
def test_users_cannot_see_or_search_each_others_data(client, make_user, upload):
    alice, bob = make_user("alice@example.com"), make_user("bob@example.com")
    document = upload(alice, SAMPLE_DIR / "hr_policy.pdf").json()["results"][0]["document"]
    conversation = ask(client, alice, "How many days of annual leave?")["conversation_id"]

    assert client.get("/api/documents", headers=bob).json() == []
    assert client.get(f"/api/documents/{document['id']}", headers=bob).status_code == 404
    assert client.delete(f"/api/documents/{document['id']}", headers=bob).status_code == 404
    assert client.post(f"/api/documents/{document['id']}/reprocess", headers=bob).status_code == 404
    assert client.get(f"/api/conversations/{conversation}/messages", headers=bob).status_code == 404
    assert client.get("/api/conversations", headers=bob).json() == []
    assert ask(client, bob, "How many days of annual leave?")["status"] == "no_answer"
    assert client.post("/api/retrieval/debug", headers=bob, json={"query": "annual leave"}).json()["retrieval"]["chunks"] == []
    assert len(client.get("/api/documents", headers=alice).json()) == 1  # Alice is unaffected


# ------------------------------------------------------------------- error handling
def test_unexpected_errors_become_a_clean_500_without_details(client, auth, container, monkeypatch):
    def boom(*args, **kwargs):
        raise RuntimeError("secret internal detail /etc/passwd")

    monkeypatch.setattr(container.pipeline, "answer", boom)
    response = client.post("/api/chat", headers=auth, json={"question": "hello"})
    assert response.status_code == 500
    body = response.json()
    assert body["error"]["code"] == "internal_error" and body["error"]["request_id"]
    assert "secret internal detail" not in response.text


def test_unknown_route_returns_json_404(client):
    response = client.get("/api/does-not-exist")
    assert response.status_code == 404 and response.json()["error"]["code"] == "not_found"


def test_wrong_method_returns_json_405(client):
    response = client.put("/api/health")
    assert response.status_code == 405 and response.json()["error"]["code"] == "method_not_allowed"


# --------------------------------------------------------------- analytics + settings
def test_analytics_reflects_usage(client, indexed_user):
    ask(client, indexed_user, "How many days of annual leave do employees get?")
    ask(client, indexed_user, "zzzxqv blorptastic wumpus")
    summary = client.get("/api/analytics/summary", headers=indexed_user).json()
    assert summary["scope"] == "all_users" and summary["documents_total"] == 5
    assert summary["documents_by_status"]["ready"] == 5 and summary["chunks_total"] > 20
    assert summary["queries_total"] == 2 and summary["queries_by_status"] == {"answered": 1, "no_answer": 1}
    assert summary["avg_retrieval_ms"] is not None and summary["avg_total_ms"] is not None
    assert len(summary["queries_per_day"]) == 7 and sum(d["queries"] for d in summary["queries_per_day"]) == 2
    assert summary["recent_queries"][0]["question"] == "zzzxqv blorptastic wumpus"
    assert len(summary["recent_documents"]) == 5


def test_regular_users_only_see_their_own_analytics(client, auth, make_user, upload):
    other = make_user("other@example.com")
    upload(auth, SAMPLE_DIR / "company_overview.txt")
    ask(client, auth, "company founded")
    mine = client.get("/api/analytics/summary", headers=other).json()
    assert mine["scope"] == "my_data" and mine["documents_total"] == 0 and mine["queries_total"] == 0
    assert client.get("/api/analytics/summary", headers=auth).json()["queries_total"] == 1


def test_settings_defaults_update_and_reset(client, auth):
    defaults = client.get("/api/settings", headers=auth).json()
    assert defaults == {"chunk_size": 800, "chunk_overlap": 120, "top_k": 5, "retrieval_mode": "hybrid", "use_reranker": False}
    new = {"chunk_size": 500, "chunk_overlap": 60, "top_k": 3, "retrieval_mode": "semantic", "use_reranker": True}
    assert client.put("/api/settings", headers=auth, json=new).json() == new
    assert client.get("/api/settings", headers=auth).json() == new
    assert client.delete("/api/settings", headers=auth).json() == defaults


def test_invalid_settings_are_rejected(client, auth):
    base = {"chunk_size": 500, "chunk_overlap": 60, "top_k": 3, "retrieval_mode": "hybrid", "use_reranker": False}
    for change in ({"chunk_size": 50}, {"chunk_overlap": 400}, {"top_k": 0}, {"top_k": 99}, {"retrieval_mode": "other"}):
        assert client.put("/api/settings", headers=auth, json={**base, **change}).status_code == 422, change


def test_saved_settings_apply_to_new_uploads_and_questions(client, auth, upload):
    client.put("/api/settings", headers=auth, json={"chunk_size": 300, "chunk_overlap": 40, "top_k": 2, "retrieval_mode": "keyword", "use_reranker": False})
    document = upload(auth, SAMPLE_DIR / "technical_documentation.md").json()["results"][0]["document"]
    assert document["chunk_size"] == 300
    reply = ask(client, auth, "webhook retries")
    assert reply["retrieval"]["mode"] == "keyword" and len(reply["retrieval"]["chunks"]) <= 2


def test_system_status_reports_components(client, auth):
    body = client.get("/api/system", headers=auth).json()
    assert body["embedding_model"].startswith("hash") and body["llm"]["backend"] == "fake"


def test_registration_can_be_disabled_after_the_first_user(settings, container):
    from fastapi.testclient import TestClient

    from app.main import create_app

    locked = settings.model_copy(update={"allow_registration": False})
    container.auth.settings = locked
    with TestClient(create_app(locked, container), raise_server_exceptions=False) as client:
        body = {"email": "first@example.com", "name": "First", "password": STRONG_PASSWORD}
        assert client.post("/api/auth/register", json=body).status_code == 201  # bootstrap account is always allowed
        assert client.post("/api/auth/register", json={**body, "email": "second@example.com"}).status_code == 403
