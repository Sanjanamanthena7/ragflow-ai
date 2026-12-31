"""Per-user RAG parameters (stored in SQLite, defaults come from the environment settings)."""

from __future__ import annotations

from app.config import Settings
from app.database.repositories import SettingsRepository
from app.models.schemas import UserSettingsModel


class SettingsService:
    def __init__(self, settings: Settings, repo: SettingsRepository) -> None:
        self._settings = settings
        self._repo = repo

    def defaults(self) -> UserSettingsModel:
        s = self._settings
        return UserSettingsModel(
            chunk_size=s.chunk_size,
            chunk_overlap=s.chunk_overlap,
            top_k=s.top_k,
            retrieval_mode=s.retrieval_mode,
            use_reranker=s.use_reranker,
        )

    def get(self, user_id: int) -> UserSettingsModel:
        """Defaults overlaid with whatever the user saved (invalid stored values fall back to defaults)."""
        merged = {**self.defaults().model_dump(), **self._repo.get(user_id)}
        try:
            return UserSettingsModel(**merged)
        except ValueError:
            return self.defaults()

    def update(self, user_id: int, new: UserSettingsModel) -> UserSettingsModel:
        self._repo.save(user_id, new.model_dump())
        return new

    def reset(self, user_id: int) -> UserSettingsModel:
        self._repo.save(user_id, {})
        return self.defaults()
