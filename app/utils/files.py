"""Safe handling of uploaded files: names, types, sizes and content checks."""

from __future__ import annotations

import hashlib
import re
import time
import unicodedata
import zipfile
from collections.abc import Callable
from pathlib import Path
from typing import TypeVar

from app.config import ALLOWED_EXTENSIONS
from app.core.exceptions import DocumentParseError, UnsupportedFileTypeError

T = TypeVar("T")

_UNSAFE_CHARS = re.compile(r"[^\w.\- ()\[\]]+", re.UNICODE)
_MAX_NAME_LENGTH = 120
_MAX_DOCX_UNCOMPRESSED = 200 * 1024 * 1024  # protects against "zip bombs"
_MAX_DOCX_ENTRIES = 5000


def sanitize_filename(raw_name: str) -> str:
    """Return a display-safe file name: no folders, no control characters, bounded length.

    The sanitised name is only used for *display*; files are stored on disk under a random
    name, so a malicious upload name such as ``../../etc/passwd`` can never reach the disk path.
    """
    name = raw_name.replace("\\", "/").split("/")[-1]  # drop any folder part
    name = unicodedata.normalize("NFKC", name)
    name = _UNSAFE_CHARS.sub("_", name).strip(" .")
    if not name:
        name = "document"
    stem, dot, ext = name.rpartition(".")
    if not dot:
        stem, ext = name, ""
    stem = stem[: _MAX_NAME_LENGTH - len(ext) - 1] if ext else stem[:_MAX_NAME_LENGTH]
    return f"{stem}.{ext}" if ext else stem


def file_extension(filename: str) -> str:
    """Lower-case extension without the dot ('' if none)."""
    return Path(filename).suffix.lower().lstrip(".")


def require_allowed_extension(filename: str) -> str:
    """Return the extension or raise :class:`UnsupportedFileTypeError`."""
    ext = file_extension(filename)
    if ext not in ALLOWED_EXTENSIONS:
        allowed = ", ".join(f".{e}" for e in ALLOWED_EXTENSIONS)
        raise UnsupportedFileTypeError(f"'{filename}' is not supported. Allowed file types: {allowed}.")
    return ext


def retry_file_operation(action: Callable[[], T], *, attempts: int = 8, first_delay: float = 0.05) -> T:
    """Run a file operation, retrying briefly if the operating system says the file is busy.

    On Windows, antivirus scanners and the search indexer often keep a freshly written file
    open for a few milliseconds, which makes ``rename`` / ``delete`` fail with
    ``PermissionError`` even though nothing is wrong. Waiting a moment and trying again is the
    standard remedy. The delay doubles each time (about 6 seconds in total) and the last error
    is raised if the file never becomes available.
    """
    delay = first_delay
    for attempt in range(1, attempts + 1):
        try:
            return action()
        except PermissionError:
            if attempt == attempts:
                raise
            time.sleep(delay)
            delay = min(delay * 2, 2.0)
    raise RuntimeError("unreachable")  # pragma: no cover - the loop always returns or raises


def sha256_of_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(chunk_size), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_file_content(path: Path, extension: str) -> None:
    """Check that the bytes really look like the claimed type (the extension alone is not trusted).

    Raises:
        DocumentParseError: the file is empty or does not match its extension.
    """
    size = path.stat().st_size
    if size == 0:
        raise DocumentParseError("The file is empty.")
    with path.open("rb") as handle:
        head = handle.read(8192)

    if extension == "pdf":
        if not head.lstrip(b"\x00\r\n\t ").startswith(b"%PDF-"):
            raise DocumentParseError("This file is not a valid PDF (missing the PDF header).")
    elif extension == "docx":
        if not zipfile.is_zipfile(path):
            raise DocumentParseError("This file is not a valid DOCX document.")
        try:
            with zipfile.ZipFile(path) as archive:
                infos = archive.infolist()
                if "word/document.xml" not in {i.filename for i in infos}:
                    raise DocumentParseError("This file is not a valid DOCX document (no document body).")
                if len(infos) > _MAX_DOCX_ENTRIES or sum(i.file_size for i in infos) > _MAX_DOCX_UNCOMPRESSED:
                    raise DocumentParseError("This DOCX file is unusually large when unpacked and was rejected.")
        except zipfile.BadZipFile as exc:
            raise DocumentParseError("This DOCX file is damaged.") from exc
    else:  # txt, md
        if b"\x00" in head:
            raise DocumentParseError("This looks like a binary file, not plain text.")
