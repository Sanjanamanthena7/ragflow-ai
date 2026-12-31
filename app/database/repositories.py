"""Data-access classes: every SQL statement of the application lives here."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any

from app.database.db import Database, utcnow_iso


class UserRepository:
    def __init__(self, db: Database) -> None:
        self.db = db

    def count(self) -> int:
        row = self.db.query_one("SELECT COUNT(*) AS n FROM users")
        return int(row["n"]) if row else 0

    def create(self, email: str, name: str, password_hash: str, is_admin: bool) -> dict[str, Any]:
        user_id = self.db.execute(
            "INSERT INTO users (email, name, password_hash, is_admin, created_at) VALUES (?, ?, ?, ?, ?)",
            (email, name, password_hash, int(is_admin), utcnow_iso()),
        )
        user = self.get(user_id)
        assert user is not None
        return user

    def get(self, user_id: int) -> dict[str, Any] | None:
        return self.db.query_one("SELECT * FROM users WHERE id = ?", (user_id,))

    def get_by_email(self, email: str) -> dict[str, Any] | None:
        return self.db.query_one("SELECT * FROM users WHERE email = ?", (email,))


class SessionRepository:
    def __init__(self, db: Database) -> None:
        self.db = db

    def create(self, user_id: int, token_hash: str, ttl_hours: int) -> str:
        now = datetime.now(timezone.utc)
        expires = (now + timedelta(hours=ttl_hours)).isoformat(timespec="seconds")
        self.db.execute(
            "INSERT INTO sessions (user_id, token_hash, created_at, expires_at) VALUES (?, ?, ?, ?)",
            (user_id, token_hash, now.isoformat(timespec="seconds"), expires),
        )
        return expires

    def get_user_for_token(self, token_hash: str) -> dict[str, Any] | None:
        """Return the user owning a still-valid session, or ``None``."""
        return self.db.query_one(
            "SELECT u.* FROM sessions s JOIN users u ON u.id = s.user_id "
            "WHERE s.token_hash = ? AND s.expires_at > ?",
            (token_hash, utcnow_iso()),
        )

    def delete(self, token_hash: str) -> None:
        self.db.execute("DELETE FROM sessions WHERE token_hash = ?", (token_hash,))

    def purge_expired(self) -> int:
        return self.db.execute_count("DELETE FROM sessions WHERE expires_at <= ?", (utcnow_iso(),))


class DocumentRepository:
    def __init__(self, db: Database) -> None:
        self.db = db

    def create(
        self,
        *,
        owner_id: int,
        filename: str,
        stored_name: str,
        file_type: str,
        size_bytes: int,
        content_hash: str,
        chunk_size: int,
        chunk_overlap: int,
    ) -> dict[str, Any]:
        doc_id = uuid.uuid4().hex
        now = utcnow_iso()
        self.db.execute(
            "INSERT INTO documents (id, owner_id, filename, stored_name, file_type, size_bytes, content_hash, "
            "status, chunk_size, chunk_overlap, created_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, 'queued', ?, ?, ?, ?)",
            (doc_id, owner_id, filename, stored_name, file_type, size_bytes, content_hash, chunk_size, chunk_overlap, now, now),
        )
        doc = self.get(doc_id)
        assert doc is not None
        return doc

    def get(self, doc_id: str) -> dict[str, Any] | None:
        return self.db.query_one("SELECT * FROM documents WHERE id = ?", (doc_id,))

    def get_for_owner(self, doc_id: str, owner_id: int) -> dict[str, Any] | None:
        return self.db.query_one("SELECT * FROM documents WHERE id = ? AND owner_id = ?", (doc_id, owner_id))

    def find_by_hash(self, owner_id: int, content_hash: str) -> dict[str, Any] | None:
        return self.db.query_one(
            "SELECT * FROM documents WHERE owner_id = ? AND content_hash = ?", (owner_id, content_hash)
        )

    def list_for_owner(self, owner_id: int) -> list[dict[str, Any]]:
        return self.db.query_all("SELECT * FROM documents WHERE owner_id = ? ORDER BY created_at DESC, rowid DESC", (owner_id,))

    def list_by_status(self, *statuses: str) -> list[dict[str, Any]]:
        marks = ",".join("?" for _ in statuses)
        return self.db.query_all(f"SELECT * FROM documents WHERE status IN ({marks})", tuple(statuses))  # noqa: S608

    def set_status(self, doc_id: str, status: str, *, error: str | None = None) -> None:
        self.db.execute(
            "UPDATE documents SET status = ?, error = ?, updated_at = ? WHERE id = ?",
            (status, error, utcnow_iso(), doc_id),
        )

    def set_chunking(self, doc_id: str, chunk_size: int, chunk_overlap: int) -> None:
        self.db.execute(
            "UPDATE documents SET chunk_size = ?, chunk_overlap = ?, updated_at = ? WHERE id = ?",
            (chunk_size, chunk_overlap, utcnow_iso(), doc_id),
        )

    def mark_ready(
        self, doc_id: str, *, page_count: int | None, chunk_count: int, embedding_model: str, processing_ms: int
    ) -> None:
        now = utcnow_iso()
        self.db.execute(
            "UPDATE documents SET status = 'ready', error = NULL, page_count = ?, chunk_count = ?, "
            "embedding_model = ?, processing_ms = ?, processed_at = ?, updated_at = ? WHERE id = ?",
            (page_count, chunk_count, embedding_model, processing_ms, now, now, doc_id),
        )

    def mark_failed(self, doc_id: str, error: str) -> None:
        self.db.execute(
            "UPDATE documents SET status = 'failed', error = ?, chunk_count = 0, updated_at = ? WHERE id = ?",
            (error[:500], utcnow_iso(), doc_id),
        )

    def delete(self, doc_id: str) -> None:
        self.db.execute("DELETE FROM documents WHERE id = ?", (doc_id,))


class ConversationRepository:
    def __init__(self, db: Database) -> None:
        self.db = db

    def create(self, owner_id: int, title: str) -> dict[str, Any]:
        conv_id = uuid.uuid4().hex
        now = utcnow_iso()
        self.db.execute(
            "INSERT INTO conversations (id, owner_id, title, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
            (conv_id, owner_id, title[:80], now, now),
        )
        conv = self.get(conv_id, owner_id)
        assert conv is not None
        return conv

    def get(self, conv_id: str, owner_id: int) -> dict[str, Any] | None:
        return self.db.query_one("SELECT * FROM conversations WHERE id = ? AND owner_id = ?", (conv_id, owner_id))

    def list_for_owner(self, owner_id: int, limit: int = 50) -> list[dict[str, Any]]:
        return self.db.query_all(
            "SELECT * FROM conversations WHERE owner_id = ? ORDER BY updated_at DESC, rowid DESC LIMIT ?", (owner_id, limit)
        )

    def touch(self, conv_id: str) -> None:
        self.db.execute("UPDATE conversations SET updated_at = ? WHERE id = ?", (utcnow_iso(), conv_id))

    def delete(self, conv_id: str, owner_id: int) -> bool:
        return self.db.execute_count("DELETE FROM conversations WHERE id = ? AND owner_id = ?", (conv_id, owner_id)) > 0

    def delete_all(self, owner_id: int) -> int:
        return self.db.execute_count("DELETE FROM conversations WHERE owner_id = ?", (owner_id,))


class MessageRepository:
    def __init__(self, db: Database) -> None:
        self.db = db

    def add(self, conversation_id: str, role: str, content: str, extra: dict[str, Any] | None = None) -> int:
        return self.db.execute(
            "INSERT INTO messages (conversation_id, role, content, extra_json, created_at) VALUES (?, ?, ?, ?, ?)",
            (conversation_id, role, content, json.dumps(extra) if extra else None, utcnow_iso()),
        )

    def list_for_conversation(self, conversation_id: str, limit: int | None = None) -> list[dict[str, Any]]:
        """Messages oldest-first. With ``limit`` only the newest ``limit`` messages are returned."""
        if limit is None:
            rows = self.db.query_all("SELECT * FROM messages WHERE conversation_id = ? ORDER BY id", (conversation_id,))
        else:
            rows = self.db.query_all(
                "SELECT * FROM (SELECT * FROM messages WHERE conversation_id = ? ORDER BY id DESC LIMIT ?) ORDER BY id",
                (conversation_id, limit),
            )
        for row in rows:
            row["extra"] = json.loads(row["extra_json"]) if row.get("extra_json") else None
        return rows


class QueryLogRepository:
    def __init__(self, db: Database) -> None:
        self.db = db

    def add(
        self,
        *,
        owner_id: int,
        conversation_id: str | None,
        question: str,
        status: str,
        confidence: str,
        chunks_used: int,
        rewrite_ms: float,
        retrieval_ms: float,
        llm_ms: float,
        total_ms: float,
    ) -> None:
        self.db.execute(
            "INSERT INTO query_logs (owner_id, conversation_id, question, status, confidence, chunks_used, "
            "rewrite_ms, retrieval_ms, llm_ms, total_ms, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (owner_id, conversation_id, question[:500], status, confidence, chunks_used,
             rewrite_ms, retrieval_ms, llm_ms, total_ms, utcnow_iso()),
        )


class SettingsRepository:
    def __init__(self, db: Database) -> None:
        self.db = db

    def get(self, user_id: int) -> dict[str, Any]:
        row = self.db.query_one("SELECT data_json FROM user_settings WHERE user_id = ?", (user_id,))
        return json.loads(row["data_json"]) if row else {}

    def save(self, user_id: int, data: dict[str, Any]) -> None:
        self.db.execute(
            "INSERT INTO user_settings (user_id, data_json, updated_at) VALUES (?, ?, ?) "
            "ON CONFLICT(user_id) DO UPDATE SET data_json = excluded.data_json, updated_at = excluded.updated_at",
            (user_id, json.dumps(data), utcnow_iso()),
        )
