"""Password hashing, tokens, rate limiting and upload validation helpers."""

from __future__ import annotations

import zipfile
from pathlib import Path

import pytest

from app.core.exceptions import (
    BadRequestError,
    DocumentParseError,
    TooManyAttemptsError,
    UnsupportedFileTypeError,
)
from app.core.logging import redact
from app.core.security import (
    LoginRateLimiter,
    generate_token,
    hash_password,
    hash_token,
    normalize_email,
    validate_email,
    validate_password,
    verify_password,
)
from app.utils.files import require_allowed_extension, retry_file_operation, sanitize_filename, validate_file_content


def test_password_hash_verifies_and_is_salted():
    first, second = hash_password("Correct-horse-9"), hash_password("Correct-horse-9")
    assert first != second  # random salt
    assert first.startswith("scrypt$")
    assert verify_password("Correct-horse-9", first)
    assert not verify_password("correct-horse-9", first)
    assert "Correct-horse-9" not in first


def test_verify_password_rejects_malformed_hashes():
    assert not verify_password("anything", "not-a-valid-hash")
    assert not verify_password("anything", "")


@pytest.mark.parametrize("password", ["short1", "alllettersnodigits", "12345678901"])
def test_weak_passwords_are_rejected(password):
    with pytest.raises(BadRequestError):
        validate_password(password)


def test_strong_password_is_accepted():
    validate_password("Sup3rSecret-pass")


def test_email_validation_and_normalisation():
    assert validate_email("  Alice@Example.COM ") == "alice@example.com"
    assert normalize_email(" Bob@X.io ") == "bob@x.io"
    for bad in ("", "not-an-email", "a@b", "two@@example.com", "spaces in@example.com"):
        with pytest.raises(BadRequestError):
            validate_email(bad)


def test_tokens_are_random_and_hashes_depend_on_the_secret():
    token = generate_token()
    assert len(token) >= 40 and token != generate_token()
    assert hash_token(token, "secret-a") == hash_token(token, "secret-a")
    assert hash_token(token, "secret-a") != hash_token(token, "secret-b")
    assert token not in hash_token(token, "secret-a")


def test_rate_limiter_locks_out_after_too_many_failures_and_resets():
    limiter = LoginRateLimiter(max_attempts=3, window_seconds=60)
    for _ in range(3):
        limiter.check("user")
        limiter.record_failure("user")
    with pytest.raises(TooManyAttemptsError):
        limiter.check("user")
    limiter.check("someone-else")  # other keys are unaffected
    limiter.reset("user")
    limiter.check("user")


def test_log_redaction_hides_secrets_and_emails():
    text = redact("login for alice@example.com with Bearer abc123.def password=hunter2 failed")
    assert "alice@example.com" not in text and "abc123.def" not in text and "hunter2" not in text


# --------------------------------------------------------------------- upload helpers
@pytest.mark.parametrize(
    "raw, expected",
    [
        ("../../etc/passwd.txt", "passwd.txt"),
        ("C:\\Users\\me\\report.pdf", "report.pdf"),
        ("nice name (1).docx", "nice name (1).docx"),
        ("bad<>:\"|?*name.md", "bad_name.md"),
    ],
)
def test_filenames_are_sanitised(raw, expected):
    assert sanitize_filename(raw) == expected


def test_empty_filename_gets_a_safe_default():
    assert sanitize_filename("../") != ""


@pytest.mark.parametrize("name", ["a.pdf", "a.DOCX", "notes.txt", "README.md"])
def test_allowed_extensions(name):
    assert require_allowed_extension(name) in {"pdf", "docx", "txt", "md"}


@pytest.mark.parametrize("name", ["virus.exe", "script.py", "archive.zip", "noextension", "image.png", "double.pdf.exe"])
def test_disallowed_extensions(name):
    with pytest.raises(UnsupportedFileTypeError):
        require_allowed_extension(name)


def test_content_validation_checks_real_file_signatures(tmp_path: Path):
    fake_pdf = tmp_path / "fake.pdf"
    fake_pdf.write_bytes(b"MZ\x90\x00 this is a Windows executable")
    with pytest.raises(DocumentParseError):
        validate_file_content(fake_pdf, "pdf")

    not_zip = tmp_path / "fake.docx"
    not_zip.write_bytes(b"just text pretending to be word")
    with pytest.raises(DocumentParseError):
        validate_file_content(not_zip, "docx")

    binary_txt = tmp_path / "binary.txt"
    binary_txt.write_bytes(b"abc\x00\x01\x02def")
    with pytest.raises(DocumentParseError):
        validate_file_content(binary_txt, "txt")


def test_docx_must_contain_word_document_xml(tmp_path: Path):
    path = tmp_path / "other.docx"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("hello.txt", "not a word file")
    with pytest.raises(DocumentParseError):
        validate_file_content(path, "docx")


def test_valid_files_pass_content_validation(tmp_path: Path):
    ok_txt = tmp_path / "ok.txt"
    ok_txt.write_text("plain text", encoding="utf-8")
    validate_file_content(ok_txt, "txt")
    ok_pdf = tmp_path / "ok.pdf"
    ok_pdf.write_bytes(b"%PDF-1.7\n...")
    validate_file_content(ok_pdf, "pdf")


# --------------------------------------------- busy files (Windows antivirus / indexer)
def test_retry_file_operation_succeeds_after_a_temporary_lock(monkeypatch):
    monkeypatch.setattr("app.utils.files.time.sleep", lambda _seconds: None)
    attempts = []

    def flaky() -> str:
        attempts.append(1)
        if len(attempts) < 3:
            raise PermissionError("busy")
        return "moved"

    assert retry_file_operation(flaky) == "moved"
    assert len(attempts) == 3


def test_retry_file_operation_gives_up_after_the_last_attempt(monkeypatch):
    monkeypatch.setattr("app.utils.files.time.sleep", lambda _seconds: None)
    calls = []

    def always_busy() -> None:
        calls.append(1)
        raise PermissionError("busy")

    with pytest.raises(PermissionError):
        retry_file_operation(always_busy, attempts=4)
    assert len(calls) == 4


def test_retry_file_operation_does_not_hide_other_errors():
    calls = []

    def broken() -> None:
        calls.append(1)
        raise FileNotFoundError("gone")

    with pytest.raises(FileNotFoundError):
        retry_file_operation(broken)
    assert len(calls) == 1  # only "busy" errors are retried


def test_upload_survives_a_briefly_locked_file(client, auth, monkeypatch):
    """The first rename attempt fails with 'access denied'; the upload must still succeed."""
    monkeypatch.setattr("app.utils.files.time.sleep", lambda _seconds: None)
    real_replace = Path.replace
    state = {"failed": False}

    def flaky_replace(self: Path, target):
        if self.name.endswith(".part") and not state["failed"]:
            state["failed"] = True
            raise PermissionError(5, "Access is denied")
        return real_replace(self, target)

    monkeypatch.setattr(Path, "replace", flaky_replace)
    response = client.post("/api/documents", headers=auth, files=[("files", ("note.txt", b"Annual leave is 24 days.", "text/plain"))])
    assert response.status_code == 201, response.text
    assert state["failed"] and response.json()["results"][0]["outcome"] == "queued"
