"""Password hashing, session tokens and brute-force protection.

Only the Python standard library is used here (``hashlib.scrypt``, ``hmac``,
``secrets``), so there is nothing extra to install and nothing to misconfigure.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import os
import re
import secrets
import threading
import time
from collections import defaultdict, deque

from app.core.exceptions import BadRequestError, TooManyAttemptsError

# scrypt cost parameters (memory = 128 * N * r bytes = 16 MiB).
_N, _R, _P, _DKLEN = 2**14, 8, 1, 32
_MAXMEM = 64 * 1024 * 1024

_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}$")

MIN_PASSWORD_LENGTH = 8


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def hash_password(password: str) -> str:
    """Hash a password with scrypt and a random salt.

    The result looks like ``scrypt$N$r$p$salt$hash`` so the parameters can change
    later without breaking old hashes.
    """
    salt = os.urandom(16)
    digest = hashlib.scrypt(password.encode("utf-8"), salt=salt, n=_N, r=_R, p=_P, dklen=_DKLEN, maxmem=_MAXMEM)
    return f"scrypt${_N}${_R}${_P}${_b64(salt)}${_b64(digest)}"


def verify_password(password: str, stored: str) -> bool:
    """Check a password against a stored hash in constant time."""
    try:
        scheme, n, r, p, salt_b64, hash_b64 = stored.split("$")
        if scheme != "scrypt":
            return False
        salt = base64.b64decode(salt_b64)
        expected = base64.b64decode(hash_b64)
        candidate = hashlib.scrypt(
            password.encode("utf-8"), salt=salt, n=int(n), r=int(r), p=int(p), dklen=len(expected), maxmem=_MAXMEM
        )
    except (ValueError, TypeError):
        return False
    return hmac.compare_digest(candidate, expected)


#: A real hash of a throw-away password, used to keep login timing equal for unknown e-mails.
DUMMY_HASH = hash_password(secrets.token_urlsafe(16))


def generate_token() -> str:
    """Create an unguessable random session token (sent to the client once)."""
    return secrets.token_urlsafe(32)


def hash_token(token: str, secret_key: str) -> str:
    """Return the HMAC-SHA256 of a token. Only this hash is stored in the database."""
    return hmac.new(secret_key.encode("utf-8"), token.encode("utf-8"), hashlib.sha256).hexdigest()


def normalize_email(email: str) -> str:
    return email.strip().lower()


def validate_email(email: str) -> str:
    """Return the normalised e-mail or raise :class:`BadRequestError`."""
    cleaned = normalize_email(email)
    if len(cleaned) > 254 or not _EMAIL_RE.match(cleaned):
        raise BadRequestError("Please enter a valid e-mail address.")
    return cleaned


def validate_password(password: str) -> None:
    """Enforce a minimal password policy."""
    if len(password) < MIN_PASSWORD_LENGTH:
        raise BadRequestError(f"The password must be at least {MIN_PASSWORD_LENGTH} characters long.")
    if len(password) > 200:
        raise BadRequestError("The password is too long (maximum 200 characters).")
    if password.isdigit() or password.isalpha():
        raise BadRequestError("Please mix letters with numbers or symbols in the password.")


class LoginRateLimiter:
    """Blocks a key (e-mail + client address) after too many failed logins."""

    def __init__(self, max_attempts: int = 5, window_seconds: int = 300) -> None:
        self.max_attempts = max_attempts
        self.window_seconds = window_seconds
        self._failures: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def _prune(self, key: str, now: float) -> deque[float]:
        attempts = self._failures[key]
        while attempts and now - attempts[0] > self.window_seconds:
            attempts.popleft()
        return attempts

    def check(self, key: str) -> None:
        """Raise :class:`TooManyAttemptsError` if the key is currently locked."""
        now = time.monotonic()
        with self._lock:
            if len(self._prune(key, now)) >= self.max_attempts:
                raise TooManyAttemptsError("Too many failed sign-in attempts. Please wait a few minutes and try again.")

    def record_failure(self, key: str) -> None:
        now = time.monotonic()
        with self._lock:
            self._prune(key, now).append(now)

    def reset(self, key: str) -> None:
        with self._lock:
            self._failures.pop(key, None)
