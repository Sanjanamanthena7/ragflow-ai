"""Stage 3 - text cleaning.

Raw text extracted from PDFs and Word files is messy: hard line-wraps in the middle of
sentences, soft hyphens, control characters and odd spacing. Clean text produces better
chunks, better embeddings and better citations.
"""

from __future__ import annotations

import re
import unicodedata

_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_SPACES = re.compile(r"[ \t\u00a0\u2000-\u200b\u202f\u205f\u3000]+")
_HYPHEN_BREAK = re.compile(r"(\w)-\n([a-z])")
_BLANK_RUNS = re.compile(r"\n{3,}")
_LIST_OR_HEADING = re.compile(r"^\s*(?:[-*+•●▪–]|\d+[.)]|#{1,6}\s|\|)")
_SENTENCE_END = (".", "!", "?", ":", ";")


def clean_text(text: str) -> str:
    """Normalise whitespace and fix extraction artefacts. Blank lines (paragraphs) are kept."""
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\u00ad", "")
    text = _CONTROL_CHARS.sub("", text)
    text = _HYPHEN_BREAK.sub(r"\1\2", text)  # "exam-\nple" -> "example"
    text = _SPACES.sub(" ", text)
    text = "\n".join(line.strip() for line in text.split("\n"))
    text = _unwrap_lines(text)
    return _BLANK_RUNS.sub("\n\n", text).strip()


def _unwrap_lines(text: str) -> str:
    """Join lines that were only wrapped for layout (PDF style) back into sentences.

    A line break is removed when the previous line does not end a sentence and the next
    line starts with a lowercase letter. Lists, headings and tables are left alone.
    """
    lines = text.split("\n")
    merged: list[str] = []
    for line in lines:
        if (
            merged
            and line
            and merged[-1]
            and line[0].islower()
            and not merged[-1].endswith(_SENTENCE_END)
            and not _LIST_OR_HEADING.match(line)
            and not _LIST_OR_HEADING.match(merged[-1])
        ):
            merged[-1] = f"{merged[-1]} {line}"
        else:
            merged.append(line)
    return "\n".join(merged)
