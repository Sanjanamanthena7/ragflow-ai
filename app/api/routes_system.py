"""Health, analytics and settings endpoints."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Response

from app import __version__
from app.api.deps import Container, CurrentUser
from app.models.schemas import AnalyticsOut, HealthOut, UserSettingsModel

router = APIRouter(tags=["system"])


@router.get("/health", response_model=HealthOut)
def health() -> HealthOut:
    """Public liveness check (does not touch the model or database)."""
    return HealthOut(status="ok", version=__version__)


@router.get("/system")
def system_status(container: Container, user: CurrentUser) -> dict[str, Any]:
    """Detailed component status for the dashboard."""
    llm_status = container.llm.status()
    return {
        "version": __version__,
        "environment": container.settings.environment,
        "embedding_model": container.embedder.name,
        "vector_collection": container.store.collection_name,
        "vector_chunks_total": container.store.count(),
        "llm": llm_status,
        "limits": {"max_upload_mb": container.settings.max_upload_mb, "allowed_types": ["pdf", "docx", "txt", "md"]},
    }


@router.get("/analytics/summary", response_model=AnalyticsOut)
def analytics_summary(container: Container, user: CurrentUser) -> AnalyticsOut:
    return AnalyticsOut(**container.analytics.summary(user))


@router.get("/settings", response_model=UserSettingsModel)
def get_settings(container: Container, user: CurrentUser) -> UserSettingsModel:
    return container.user_settings.get(user["id"])


@router.put("/settings", response_model=UserSettingsModel)
def update_settings(body: UserSettingsModel, container: Container, user: CurrentUser) -> UserSettingsModel:
    return container.user_settings.update(user["id"], body)


@router.delete("/settings", response_model=UserSettingsModel)
def reset_settings(container: Container, user: CurrentUser) -> UserSettingsModel:
    """Restore the default RAG parameters."""
    return container.user_settings.reset(user["id"])
