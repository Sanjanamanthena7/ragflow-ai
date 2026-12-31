"""Logging setup with automatic redaction of sensitive values."""

from __future__ import annotations

import logging
import re
import sys

# Patterns that must never end up in a log file.
_REDACTIONS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(?i)(bearer\s+)[A-Za-z0-9._~+/=-]{8,}"), r"\1[REDACTED]"),
    (re.compile(r"(?i)\b(password|passwd|secret|token|api[_-]?key|authorization)\b(\s*[=:]\s*)\S+"), r"\1\2[REDACTED]"),
    (re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"), "[EMAIL]"),
)


def redact(text: str) -> str:
    """Mask e-mail addresses, bearer tokens and ``password=...`` style values."""
    for pattern, replacement in _REDACTIONS:
        text = pattern.sub(replacement, text)
    return text


class RedactingFilter(logging.Filter):
    """Logging filter that applies :func:`redact` to every record."""

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            message = record.getMessage()
        except Exception:  # pragma: no cover - defensive: malformed format args
            return True
        record.msg = redact(message)
        record.args = ()
        return True


def configure_logging(level: str = "INFO") -> None:
    """Configure the root logger once (safe to call repeatedly)."""
    root = logging.getLogger()
    root.setLevel(level.upper())
    if any(getattr(h, "_ragflow", False) for h in root.handlers):
        return
    handler = logging.StreamHandler(sys.stdout)
    handler._ragflow = True  # type: ignore[attr-defined]
    handler.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)-8s %(name)s: %(message)s", "%Y-%m-%d %H:%M:%S")
    )
    handler.addFilter(RedactingFilter())
    root.addHandler(handler)
    # Third-party libraries are chatty at INFO.
    for noisy in ("httpx", "httpcore", "chromadb", "urllib3", "sentence_transformers", "PIL"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
