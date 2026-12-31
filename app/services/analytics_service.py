"""Numbers for the analytics dashboard."""

from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone
from typing import Any

from app.database.db import Database


def _percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, math.ceil(pct / 100 * len(ordered)) - 1))
    return round(ordered[index], 1)


def _round(value: float | None) -> float | None:
    return None if value is None else round(float(value), 1)


class AnalyticsService:
    def __init__(self, db: Database) -> None:
        self.db = db

    def summary(self, user: dict[str, Any], days: int = 7) -> dict[str, Any]:
        """Administrators see all users; everybody else sees only their own data."""
        is_admin = bool(user["is_admin"])
        where = "" if is_admin else "WHERE owner_id = ?"
        params: tuple[Any, ...] = () if is_admin else (user["id"],)

        status_rows = self.db.query_all(f"SELECT status, COUNT(*) AS n FROM documents {where} GROUP BY status", params)  # noqa: S608
        totals = self.db.query_one(
            f"SELECT COALESCE(SUM(chunk_count), 0) AS chunks, COALESCE(SUM(size_bytes), 0) AS bytes FROM documents {where}",  # noqa: S608
            params,
        ) or {"chunks": 0, "bytes": 0}

        query_status = self.db.query_all(f"SELECT status, COUNT(*) AS n FROM query_logs {where} GROUP BY status", params)  # noqa: S608
        averages = self.db.query_one(
            "SELECT AVG(retrieval_ms) AS retrieval, AVG(NULLIF(llm_ms, 0)) AS llm, AVG(total_ms) AS total "
            f"FROM query_logs {where}",  # noqa: S608
            params,
        ) or {}
        recent_totals = [
            r["total_ms"]
            for r in self.db.query_all(
                f"SELECT total_ms FROM query_logs {where} ORDER BY id DESC LIMIT 1000", params  # noqa: S608
            )
        ]

        since = (datetime.now(timezone.utc) - timedelta(days=days - 1)).date()
        per_day_rows = self.db.query_all(
            f"SELECT substr(created_at, 1, 10) AS day, COUNT(*) AS n FROM query_logs {where} "  # noqa: S608
            f"{'AND' if where else 'WHERE'} substr(created_at, 1, 10) >= ? GROUP BY day",
            (*params, since.isoformat()),
        )
        counts = {r["day"]: r["n"] for r in per_day_rows}
        per_day = [
            {"day": (since + timedelta(days=i)).isoformat(), "queries": counts.get((since + timedelta(days=i)).isoformat(), 0)}
            for i in range(days)
        ]

        join = "LEFT JOIN users u ON u.id = q.owner_id"
        recent_queries = self.db.query_all(
            "SELECT q.question, q.status, q.confidence, q.chunks_used, q.retrieval_ms, q.llm_ms, q.total_ms, "
            f"q.created_at, u.name AS user_name FROM query_logs q {join} "  # noqa: S608
            f"{'' if is_admin else 'WHERE q.owner_id = ?'} ORDER BY q.id DESC LIMIT 15",
            params,
        )
        recent_documents = self.db.query_all(
            f"SELECT filename, file_type, status, chunk_count, processing_ms, created_at FROM documents {where} "  # noqa: S608
            "ORDER BY created_at DESC, rowid DESC LIMIT 10",
            params,
        )
        by_status = {r["status"]: r["n"] for r in status_rows}
        return {
            "scope": "all_users" if is_admin else "my_data",
            "documents_total": sum(by_status.values()),
            "documents_by_status": {k: by_status.get(k, 0) for k in ("queued", "processing", "ready", "failed")},
            "chunks_total": int(totals["chunks"]),
            "storage_bytes": int(totals["bytes"]),
            "queries_total": sum(r["n"] for r in query_status),
            "queries_by_status": {r["status"]: r["n"] for r in query_status},
            "avg_retrieval_ms": _round(averages.get("retrieval")),
            "avg_llm_ms": _round(averages.get("llm")),
            "avg_total_ms": _round(averages.get("total")),
            "p95_total_ms": _percentile(recent_totals, 95),
            "queries_per_day": per_day,
            "recent_queries": recent_queries,
            "recent_documents": recent_documents,
        }
