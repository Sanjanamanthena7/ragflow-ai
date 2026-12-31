"""Stage 4 - recursive chunking.

Language models and embedding models work best on passages of a few hundred words.
We split every document with LangChain's ``RecursiveCharacterTextSplitter``, which tries
to break at paragraph boundaries first, then lines, then sentences, then words, so
chunks end at natural places. A small overlap repeats the end of one chunk at the start
of the next so that facts on a boundary are not lost.
"""

from __future__ import annotations

import re

from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.core.exceptions import BadRequestError
from app.models.domain import Chunk, ParsedDocument

_SEPARATORS = ["\n\n", "\n", ". ", "? ", "! ", "; ", ", ", " ", ""]
_MIN_USEFUL_CHARS = 15


def validate_chunk_settings(chunk_size: int, chunk_overlap: int) -> None:
    """Raise :class:`BadRequestError` for impossible combinations."""
    if chunk_size < 100:
        raise BadRequestError("Chunk size must be at least 100 characters.")
    if chunk_overlap < 0:
        raise BadRequestError("Chunk overlap cannot be negative.")
    if chunk_overlap * 2 > chunk_size:
        raise BadRequestError("Chunk overlap may be at most half of the chunk size.")


def build_splitter(chunk_size: int, chunk_overlap: int) -> RecursiveCharacterTextSplitter:
    validate_chunk_settings(chunk_size, chunk_overlap)
    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=_SEPARATORS,
        keep_separator="end",
        length_function=len,
        is_separator_regex=False,
    )


def chunk_document(
    parsed: ParsedDocument,
    *,
    document_id: str,
    owner_id: int,
    filename: str,
    file_type: str,
    chunk_size: int,
    chunk_overlap: int,
) -> list[Chunk]:
    """Split a parsed document into :class:`Chunk` objects that keep page and section info."""
    splitter = build_splitter(chunk_size, chunk_overlap)
    chunks: list[Chunk] = []
    for segment in parsed.segments:
        for piece in splitter.split_text(segment.text):
            text = piece.strip()
            if len(re.sub(r"\W", "", text)) < _MIN_USEFUL_CHARS:
                continue  # skip fragments such as lone page numbers
            index = len(chunks)
            chunks.append(
                Chunk(
                    id=f"{document_id}-{index:05d}",
                    document_id=document_id,
                    owner_id=owner_id,
                    filename=filename,
                    file_type=file_type,
                    index=index,
                    text=text,
                    page=segment.page,
                    section=segment.section,
                )
            )
    return chunks
