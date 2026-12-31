"""Stage 2 - text extraction for PDF, DOCX, TXT and Markdown files."""

from __future__ import annotations

import logging
import re
from pathlib import Path

from app.core.exceptions import DocumentParseError, UnsupportedFileTypeError
from app.models.domain import ParsedDocument, Segment
from app.rag.cleaning import clean_text

logger = logging.getLogger(__name__)

_MD_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")


def load_document(path: Path, file_type: str, *, max_pdf_pages: int = 500) -> ParsedDocument:
    """Extract clean text segments from a file.

    Args:
        path: file on disk.
        file_type: one of ``pdf``, ``docx``, ``txt``, ``md``.
        max_pdf_pages: refuse PDFs longer than this (protects memory and CPU).

    Raises:
        DocumentParseError: damaged, encrypted, empty or image-only documents.
        UnsupportedFileTypeError: unknown ``file_type``.
    """
    if file_type == "pdf":
        parsed = _load_pdf(path, max_pdf_pages)
    elif file_type == "docx":
        parsed = _load_docx(path)
    elif file_type == "md":
        parsed = ParsedDocument(_split_markdown(_read_text(path)))
    elif file_type == "txt":
        parsed = ParsedDocument([Segment(_read_text(path))])
    else:
        raise UnsupportedFileTypeError(f"Unsupported file type: {file_type}")

    cleaned = [Segment(clean_text(s.text), s.page, s.section) for s in parsed.segments]
    parsed.segments = [s for s in cleaned if s.text]
    if not parsed.segments:
        raise DocumentParseError(
            "No readable text was found in this file. Scanned or image-only documents need OCR, which is not supported."
        )
    return parsed


# --------------------------------------------------------------------------- PDF
def _load_pdf(path: Path, max_pages: int) -> ParsedDocument:
    import pymupdf  # imported lazily: it is only needed for PDFs

    try:
        doc = pymupdf.open(str(path), filetype="pdf")
    except Exception as exc:  # pymupdf raises several different error types
        raise DocumentParseError("The PDF is damaged or cannot be opened.") from exc
    with doc:
        if doc.needs_pass:
            raise DocumentParseError("The PDF is password-protected. Remove the password and upload it again.")
        if doc.page_count > max_pages:
            raise DocumentParseError(f"The PDF has {doc.page_count} pages; the limit is {max_pages}.")
        segments: list[Segment] = []
        try:
            for number, page in enumerate(doc, start=1):
                segments.append(Segment(page.get_text("text"), page=number))
        except Exception as exc:
            raise DocumentParseError("The PDF could not be read (it may be damaged).") from exc
        return ParsedDocument(segments, page_count=doc.page_count)


# -------------------------------------------------------------------------- DOCX
def _load_docx(path: Path) -> ParsedDocument:
    import docx
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    try:
        document = docx.Document(str(path))
    except Exception as exc:
        raise DocumentParseError("The DOCX file is damaged or cannot be opened.") from exc

    segments: list[Segment] = []
    headings: list[tuple[int, str]] = []  # (level, title) stack
    buffer: list[str] = []

    def flush() -> None:
        if buffer:
            segments.append(Segment("\n".join(buffer), section=_section_label(headings)))
            buffer.clear()

    for child in document.element.body.iterchildren():
        tag = child.tag.rsplit("}", 1)[-1]
        if tag == "p":
            paragraph = Paragraph(child, document)
            text = paragraph.text.strip()
            if not text:
                buffer.append("")
                continue
            level = _heading_level(paragraph.style.name if paragraph.style is not None else "")
            if level:
                flush()
                _push_heading(headings, level, text)
            buffer.append(text)
        elif tag == "tbl":
            for row in Table(child, document).rows:
                cells = [c.text.strip().replace("\n", " ") for c in row.cells]
                if any(cells):
                    buffer.append(" | ".join(cells))
            buffer.append("")
    flush()
    return ParsedDocument(segments)


def _heading_level(style_name: str) -> int:
    match = re.match(r"(?i)heading\s*(\d)", style_name or "")
    if match:
        return int(match.group(1))
    return 1 if (style_name or "").lower() == "title" else 0


# ---------------------------------------------------------------- TXT / Markdown
def _read_text(path: Path) -> str:
    raw = path.read_bytes()
    # UTF-16 is only trusted when the file starts with a byte-order mark; without one,
    # almost any even-length byte string "decodes" as UTF-16 and produces garbage.
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        try:
            return raw.decode("utf-16")
        except UnicodeDecodeError:
            pass
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        logger.info("Text file is not UTF-8; decoding as Windows-1252")
        return raw.decode("cp1252", errors="replace")


def _split_markdown(text: str) -> list[Segment]:
    """Split Markdown at headings so every segment knows its section path."""
    segments: list[Segment] = []
    headings: list[tuple[int, str]] = []
    buffer: list[str] = []
    in_code_block = False

    def flush() -> None:
        if any(line.strip() for line in buffer):
            segments.append(Segment("\n".join(buffer), section=_section_label(headings)))
        buffer.clear()

    for line in text.splitlines():
        if line.lstrip().startswith("```"):
            in_code_block = not in_code_block
        match = None if in_code_block else _MD_HEADING.match(line)
        if match:
            flush()
            _push_heading(headings, len(match.group(1)), match.group(2).strip())
        buffer.append(line)
    flush()
    return segments


def _push_heading(stack: list[tuple[int, str]], level: int, title: str) -> None:
    while stack and stack[-1][0] >= level:
        stack.pop()
    stack.append((level, title))


def _section_label(stack: list[tuple[int, str]]) -> str | None:
    return " > ".join(title for _, title in stack) or None
