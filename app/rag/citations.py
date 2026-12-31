"""Stage 13 - citation generation.

The model is told to write ``[1]``, ``[2]`` ... after statements. This module checks those
markers against the excerpts that were really provided (models sometimes invent numbers),
removes invalid ones and builds the list of sources shown under the answer.
"""

from __future__ import annotations

import re

from app.models.domain import Citation
from app.rag.context import ContextBundle
from app.utils.text import make_snippet, tokenize

_MARKER = re.compile(r"\[(\d+(?:\s*[,;]\s*\d+)*)\]")


def build_citations(answer: str, context: ContextBundle, question: str) -> tuple[str, list[Citation]]:
    """Validate ``[n]`` markers and return ``(clean_answer, citations)``.

    ``citations`` lists the sources the answer actually cites first (``cited=True``, in order
    of appearance), followed by the other excerpts the model was shown (``cited=False``).
    """
    available = len(context.chunks)
    cited_order: list[int] = []

    def fix_marker(match: re.Match[str]) -> str:
        numbers = [int(n) for n in re.split(r"[,;]", match.group(1))]
        valid = [n for n in numbers if 1 <= n <= available]
        for n in valid:
            if n not in cited_order:
                cited_order.append(n)
        return "".join(f"[{n}]" for n in valid)

    clean = _MARKER.sub(fix_marker, answer)
    clean = re.sub(r"[ \t]+([.,;:])", r"\1", clean)  # tidy spaces left by removed markers
    terms = tokenize(question)

    def make(number: int, cited: bool) -> Citation:
        item = context.chunks[number - 1]
        chunk = item.chunk
        return Citation(
            index=number,
            document_id=chunk.document_id,
            filename=chunk.filename,
            page=chunk.page,
            section=chunk.section,
            snippet=make_snippet(chunk.text, terms),
            relevance=round(item.relevance, 4),
            cited=cited,
        )

    others = [n for n in range(1, available + 1) if n not in cited_order]
    citations = [make(n, True) for n in cited_order] + [make(n, False) for n in others]
    return clean, citations
