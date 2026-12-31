"""Frontend tests.

The Streamlit pages are exercised with Streamlit's own ``AppTest`` runner against a real,
running API server (started in a background thread with the offline test components), so
these tests cover the whole path: page -> HTTP client -> API -> RAG pipeline.
"""

from __future__ import annotations

import socket
import threading
import time
from pathlib import Path

import pytest
import uvicorn
from streamlit.testing.v1 import AppTest

from app.config import PROJECT_ROOT, Settings
from app.main import create_app
from app.rag.embeddings import HashEmbedder
from app.rag.llm import FakeLLM
from app.rag.reranker import LexicalReranker
from app.services.container import build_container
from frontend import ui
from frontend.api_client import ApiClient, ApiError
from tests.conftest import SAMPLE_DIR, STRONG_PASSWORD

TIMEOUT = 60


# ------------------------------------------------------------------ live API fixture
@pytest.fixture(scope="module")
def live_api(tmp_path_factory) -> str:
    settings = Settings(
        _env_file=None, environment="test", data_dir=tmp_path_factory.mktemp("frontend-data"),
        secret_key="frontend-test-secret-key-frontend-1234", embedding_backend="hash", llm_backend="fake", ingest_sync=True,
    )
    container = build_container(settings, embedder=HashEmbedder(), llm=FakeLLM(), reranker=LexicalReranker())
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(create_app(settings, container), host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.time() + 20
    while not server.started and time.time() < deadline:
        time.sleep(0.05)
    assert server.started, "test API server did not start"
    yield f"http://127.0.0.1:{port}"
    server.should_exit = True
    thread.join(timeout=10)
    container.shutdown()


_emails = iter(range(1, 10_000))


@pytest.fixture
def api(live_api: str, monkeypatch) -> ApiClient:
    """An API client signed in as a brand-new user."""
    monkeypatch.setenv("API_BASE_URL", live_api)
    client = ApiClient(live_api)
    response = client.register(f"fe{next(_emails)}@example.com", "Frontend Tester", STRONG_PASSWORD)
    client.token = response["token"]
    client.user = response["user"]  # type: ignore[attr-defined]
    return client


@pytest.fixture
def with_documents(api: ApiClient) -> ApiClient:
    for path in sorted(SAMPLE_DIR.iterdir()):
        api.upload_document(path.name, path.read_bytes())
    return api


def view_test(module: str, api: ApiClient | None) -> AppTest:
    """An AppTest that renders one page module, optionally as a signed-in user."""
    script = (
        f"import sys\nsys.path.insert(0, {str(PROJECT_ROOT)!r})\n"
        "from frontend import ui\nui.inject_css()\n"
        f"from frontend.views import {module}\n{module}.render()\n"
    )
    app = AppTest.from_string(script, default_timeout=TIMEOUT)
    if api is not None:
        app.session_state["api"] = api
        app.session_state["user"] = api.user  # type: ignore[attr-defined]
    return app


def texts(app: AppTest) -> str:
    """Everything visible as plain text (markdown blocks, captions, headings, labels)."""
    parts = [m.value for m in app.markdown] + [c.value for c in app.caption] + [e.label for e in app.expander]
    parts += [m.value for m in app.metric] + [t.value for t in app.text] + [i.value for i in app.info] + [w.value for w in app.warning]
    return "\n".join(parts)


def click(app: AppTest, label: str) -> AppTest:
    return next(b for b in app.button if b.label == label).click().run()


# ---------------------------------------------------------------------------- login
def test_login_page_shows_sign_in_and_register_forms(live_api, monkeypatch):
    monkeypatch.setenv("API_BASE_URL", live_api)
    app = view_test("login", None).run()
    assert not app.exception
    assert [t.label for t in app.tabs] == ["Sign in", "Create account"]
    assert {i.key for i in app.text_input} >= {"login_email", "login_password", "reg_name", "reg_email", "reg_password"}


def test_register_form_signs_the_user_in(live_api, monkeypatch):
    monkeypatch.setenv("API_BASE_URL", live_api)
    app = view_test("login", None).run()
    app.text_input(key="reg_name").input("Form User")
    app.text_input(key="reg_email").input("formuser@example.com")
    app.text_input(key="reg_password").input(STRONG_PASSWORD)
    click(app, "Create account")
    assert not app.exception and app.session_state["user"]["email"] == "formuser@example.com"


def test_wrong_password_shows_an_error_and_does_not_sign_in(live_api, monkeypatch, api):
    monkeypatch.setenv("API_BASE_URL", live_api)
    app = view_test("login", None).run()
    app.text_input(key="login_email").input(api.user["email"])
    app.text_input(key="login_password").input("Wrong-password-1")
    click(app, "Sign in")
    assert [e.value for e in app.error] == ["Incorrect e-mail or password."]
    assert "user" not in app.session_state


def test_unreachable_api_is_reported_clearly():
    client = ApiClient("http://127.0.0.1:9")  # nothing listens on the discard port
    with pytest.raises(ApiError) as caught:
        client.health()
    assert caught.value.code == "unreachable" and "Is the backend running" in caught.value.message


# -------------------------------------------------------------------------- pages
def test_dashboard_shows_zero_state_for_a_new_user(api):
    app = view_test("dashboard", api).run()
    assert not app.exception
    body = texts(app)
    assert "Welcome back, Frontend Tester" in body and "No documents yet" in body
    assert [m.label for m in app.metric] == [] and "Get started" in body


def test_documents_page_lists_uploaded_files_with_status(with_documents):
    app = view_test("documents", with_documents).run()
    assert not app.exception
    body = texts(app)
    for name in ("hr_policy.pdf", "recruitment_process.docx", "company_overview.txt", "employee_handbook.md", "technical_documentation.md"):
        assert name in body
    assert body.count(">ready<") == 5 and "5 of 5 document(s)" in body


def test_documents_page_filter_narrows_the_list(with_documents):
    app = view_test("documents", with_documents).run()
    app.text_input(key="doc_filter").input("handbook").run()
    assert "1 of 5 document(s)" in texts(app)


def test_documents_page_empty_state(api):
    app = view_test("documents", api).run()
    assert not app.exception and any("No documents yet" in i.value for i in app.info)


def test_chat_page_asks_for_documents_first(api):
    app = view_test("chat", api).run()
    assert not app.exception and any("no processed documents" in i.value for i in app.info)


def test_chat_answers_a_question_with_sources(with_documents):
    app = view_test("chat", with_documents).run()
    assert not app.exception and "Try asking:" in texts(app)
    app.chat_input[0].set_value("How many days of annual leave do employees get?").run()
    assert not app.exception
    roles = [m.name for m in app.chat_message]
    assert roles == ["user", "assistant"]
    assert any(e.label.startswith("Sources (") for e in app.expander)
    assert any(e.label == "How this answer was found" for e in app.expander)
    assert app.session_state["chat_conversation"] and len(app.session_state["chat_messages"]) == 2


def test_chat_says_when_nothing_relevant_was_found(with_documents):
    app = view_test("chat", with_documents).run()
    app.chat_input[0].set_value("zzzxqv blorptastic wumpus").run()
    assert "I couldn't find that information in the uploaded documents." in texts(app)


def test_chat_history_can_be_reopened_and_cleared(with_documents):
    first = view_test("chat", with_documents).run()
    first.chat_input[0].set_value("annual leave days").run()
    second = view_test("chat", with_documents).run()  # a fresh browser session
    history_buttons = [b for b in second.button if b.key and b.key.startswith("conv_")]
    assert len(history_buttons) == 1
    history_buttons[0].click().run()
    assert len(second.chat_message) == 2 and second.session_state["chat_conversation"]
    click(second, "New chat")
    assert second.session_state["chat_messages"] == []


def test_retrieval_lab_shows_scores_and_comparison(with_documents):
    app = view_test("retrieval_lab", with_documents).run()
    assert not app.exception
    app.text_area(key="lab_query").input("notice period after confirmation")
    click(app, "Run retrieval")
    assert not app.exception
    body = texts(app)
    assert "confidence" in body.lower() and "ms" in body
    assert len(app.dataframe) == 1 and "Relevance" in app.dataframe[0].value.columns
    app.checkbox(key="lab_compare").check()
    click(app, "Run retrieval")
    assert all(name in texts(app) for name in ("Hybrid", "Semantic", "Keyword"))


def test_analytics_page_reflects_questions(with_documents):
    chat = view_test("chat", with_documents).run()
    chat.chat_input[0].set_value("annual leave days").run()
    app = view_test("analytics", with_documents).run()
    assert not app.exception
    body = texts(app)
    assert "Questions per day" in body and "Recent questions" in body
    assert "1 answered" in body


def test_analytics_page_empty_state(api):
    app = view_test("analytics", api).run()
    assert not app.exception and "No questions in the last 7 days." in texts(app)


def test_settings_page_saves_and_restores_values(api):
    app = view_test("settings", api).run()
    assert not app.exception
    form_size = app.number_input[0]
    assert form_size.value == 800
    form_size.set_value(500)
    app.number_input[1].set_value(60)
    click(app, "Save settings")
    assert api.get_settings()["chunk_size"] == 500 and api.get_settings()["chunk_overlap"] == 60
    click(app, "Restore defaults")
    assert api.get_settings()["chunk_size"] == 800


def test_settings_page_rejects_invalid_overlap_with_a_message(api):
    app = view_test("settings", api).run()
    app.number_input[0].set_value(400)
    app.number_input[1].set_value(300)  # more than half of the chunk size
    click(app, "Save settings")
    assert any("chunk_overlap may be at most half of chunk_size" in e.value for e in app.error)
    assert not any("None" in e.value for e in app.error)
    assert api.get_settings()["chunk_size"] == 800  # nothing was saved


# ------------------------------------------------------------------- whole app
def test_full_app_requires_sign_in_then_shows_navigation(live_api, monkeypatch):
    monkeypatch.setenv("API_BASE_URL", live_api)
    app = AppTest.from_file(str(Path(PROJECT_ROOT, "frontend", "streamlit_app.py")), default_timeout=TIMEOUT).run()
    assert not app.exception
    assert [t.label for t in app.tabs] == ["Sign in", "Create account"]  # not signed in: only the login page
    app.text_input(key="reg_name").input("App User")
    app.text_input(key="reg_email").input("appuser@example.com")
    app.text_input(key="reg_password").input(STRONG_PASSWORD)
    click(app, "Create account")
    assert not app.exception and app.session_state["user"]["name"] == "App User"
    assert any("Welcome back, App User" in m.value or "Welcome back, App User" in str(m.proto) for m in list(app.markdown) + list(app.main))


# ------------------------------------------------------------- helpers and safety
def test_html_in_documents_and_filenames_is_escaped_in_source_cards():
    card = ui.source_card({"index": 1, "filename": "<img src=x onerror=alert(1)>.pdf", "page": 1, "section": "<b>x</b>",
                           "snippet": "<script>alert('x')</script>", "relevance": 0.5, "cited": True})
    assert "<script>" not in card and "<img" not in card and "<b>" not in card
    assert "&lt;script&gt;" in card and "&lt;img" in card


def test_badges_and_cards_escape_their_text():
    assert "<" not in ui.badge("<i>x</i>", "ready").replace('<span class="rf-badge rf-ready">', "").replace("</span>", "")
    assert "&lt;b&gt;" in ui.stat_card("<b>", "<b>", "<b>")


def test_formatting_helpers():
    assert ui.fmt_bytes(512) == "512 B" and ui.fmt_bytes(1536) == "1.5 KB" and ui.fmt_bytes(5 * 1024 * 1024) == "5.0 MB"
    assert ui.fmt_ms(None) == "–" and ui.fmt_ms(250) == "250 ms" and ui.fmt_ms(2500) == "2.5 s"
    assert ui.fmt_time(None) == "–" and ui.fmt_time("not a date") == "not a date"
    assert "2026" in ui.fmt_time("2026-12-31T10:00:00+00:00")
    assert ui.confidence_badge("high", 0.7).count("rf-high") == 1 and "No evidence" in ui.confidence_badge("none")


def test_api_client_turns_error_bodies_into_readable_messages(api):
    with pytest.raises(ApiError) as caught:
        api.chat("")  # empty question fails validation
    assert caught.value.status == 422 and "question" in caught.value.message
    api.token = "invalid-token-value"
    with pytest.raises(ApiError) as unauthorised:
        api.list_documents()
    assert unauthorised.value.status == 401
