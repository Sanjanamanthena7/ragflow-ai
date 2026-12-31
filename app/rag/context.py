"""Stage 11 - context construction with a token budget.

The language model can only read a limited amount of text. We number the best chunks in
rank order and stop adding them when the budget is used up, so the most relevant
information is always included first.
"""

from __future__ import annotations

from dataclasses import dataclass

from app.models.domain import RetrievedChunk
from app.utils.text import estimate_tokens


@dataclass
class ContextBundle:
    text: str
    chunks: list[RetrievedChunk]  # chunks[i] is excerpt number i + 1
    truncated: bool
    tokens: int


def format_source(item: RetrievedChunk) -> str:
    chunk = item.chunk
    parts = [f"Source: {chunk.filename}"]
    if chunk.page is not None:
        parts.append(f"page {chunk.page}")
    if chunk.section:
        parts.append(f"section: {chunk.section}")
    return ", ".join(parts)


def build_context(chunks: list[RetrievedChunk], token_budget: int) -> ContextBundle:
    """Number the chunks and keep as many as fit in ``token_budget`` (always at least one)."""
    blocks: list[str] = []
    used: list[RetrievedChunk] = []
    tokens = 0
    seen_texts: set[str] = set()
    truncated = False
    for item in chunks:
        normalized = " ".join(item.chunk.text.split())
        if normalized in seen_texts:
            continue  # identical text from a duplicate document
        block = f"[{len(used) + 1}] {format_source(item)}\n{item.chunk.text}"
        cost = estimate_tokens(block)
        if used and tokens + cost > token_budget:
            truncated = True
            break
        if not used and cost > token_budget:
            max_chars = max(200, token_budget * 4)
            block = block[:max_chars].rsplit(" ", 1)[0] + " …"
            cost = estimate_tokens(block)
            truncated = True
        seen_texts.add(normalized)
        blocks.append(block)
        used.append(item)
        tokens += cost
    return ContextBundle(text="\n\n".join(blocks), chunks=used, truncated=truncated, tokens=tokens)
