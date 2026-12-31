"""Registration, login, sessions."""

from __future__ import annotations

import logging
import sqlite3
from typing import Any

from app.config import Settings
from app.core.exceptions import AuthenticationError, BadRequestError, ConflictError, PermissionDeniedError
from app.core.security import (
    DUMMY_HASH,
    LoginRateLimiter,
    generate_token,
    hash_password,
    hash_token,
    normalize_email,
    validate_email,
    validate_password,
    verify_password,
)
from app.database.repositories import SessionRepository, UserRepository

logger = logging.getLogger(__name__)


def public_user(user: dict[str, Any]) -> dict[str, Any]:
    """The user fields that are safe to send to the browser (never the password hash)."""
    return {
        "id": user["id"],
        "email": user["email"],
        "name": user["name"],
        "is_admin": bool(user["is_admin"]),
        "created_at": user["created_at"],
    }


class AuthService:
    def __init__(
        self,
        settings: Settings,
        users: UserRepository,
        sessions: SessionRepository,
        secret_key: str,
    ) -> None:
        self.settings = settings
        self.users = users
        self.sessions = sessions
        self._secret = secret_key
        self._limiter = LoginRateLimiter(settings.login_max_attempts, settings.login_lockout_seconds)

    def register(self, email: str, name: str, password: str) -> tuple[dict[str, Any], str, str]:
        """Create an account and sign it in. The first account becomes the administrator."""
        if not self.settings.allow_registration and self.users.count() > 0:
            raise PermissionDeniedError("Registration is disabled on this server.")
        clean_email = validate_email(email)
        clean_name = " ".join(name.split())
        if not clean_name:
            raise BadRequestError("Please enter your name.")
        validate_password(password)
        if self.users.get_by_email(clean_email):
            raise ConflictError("An account with this e-mail address already exists.")
        try:
            user = self.users.create(clean_email, clean_name[:80], hash_password(password), is_admin=self.users.count() == 0)
        except sqlite3.IntegrityError as exc:  # two sign-ups racing for the same e-mail
            raise ConflictError("An account with this e-mail address already exists.") from exc
        logger.info("New user registered (id=%s)", user["id"])
        token, expires = self._start_session(user["id"])
        return user, token, expires

    def login(self, email: str, password: str, client_id: str = "") -> tuple[dict[str, Any], str, str]:
        key = f"{normalize_email(email)}|{client_id}"
        self._limiter.check(key)
        user = self.users.get_by_email(normalize_email(email))
        # Always run a hash comparison so response time does not reveal which e-mails exist.
        valid = verify_password(password, user["password_hash"] if user else DUMMY_HASH)
        if not user or not valid:
            self._limiter.record_failure(key)
            raise AuthenticationError("Incorrect e-mail or password.")
        self._limiter.reset(key)
        token, expires = self._start_session(user["id"])
        return user, token, expires

    def authenticate(self, token: str) -> dict[str, Any]:
        user = self.sessions.get_user_for_token(hash_token(token, self._secret))
        if user is None:
            raise AuthenticationError("Your session has expired. Please sign in again.")
        return user

    def logout(self, token: str) -> None:
        self.sessions.delete(hash_token(token, self._secret))

    def _start_session(self, user_id: int) -> tuple[str, str]:
        self.sessions.purge_expired()
        token = generate_token()
        expires = self.sessions.create(user_id, hash_token(token, self._secret), self.settings.session_ttl_hours)
        return token, expires
