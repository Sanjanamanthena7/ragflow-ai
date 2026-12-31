"""Evaluation metrics (pure functions, no model calls, easy to unit-test).

How "relevant" is decided
-------------------------
Every answerable question in ``dataset.json`` names the document that answers it and one or
more short *evidence phrases* copied from that document. A retrieved chunk counts as
**relevant** when it comes from the right document **and** contains at least one evidence
phrase. Because the check is based on text rather than chunk numbers, the labels stay valid
when you change the chunk size or overlap.

Metric definitions
------------------
* precision@k  - relevant chunks among the k returned, divided by k.
* recall@k     - share of the question's evidence phrases that appear in the returned chunks.
* hit rate@k   - 1 if at least one relevant chunk was returned, else 0.
* MRR          - 1 / rank of the first relevant chunk (0 if none).
* context relevance (proxy)  - mean cosine similarity between the question and the returned chunks.
* groundedness (proxy)       - share of the answer's content words that occur in the cited context.
* answer coverage            - share of expected keywords found in the answer.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence

from app.utils.text import tokenize


def normalize(text: str) -> str:
    """Lower-case and collapse whitespace so phrase matching ignores layout differences."""
    return re.sub(r"\s+", " ", text).strip().lower()


def chunk_flags(
    chunks: Sequence[tuple[str, str]],
    relevant_document: str,
    evidence: Sequence[str],
) -> list[bool]:
    """For ``(filename, text)`` pairs in rank order: is each chunk relevant?"""
    phrases = [normalize(p) for p in evidence]
    return [
        filename == relevant_document and any(p in normalize(text) for p in phrases)
        for filename, text in chunks
    ]


def evidence_recall(
    chunks: Sequence[tuple[str, str]],
    relevant_document: str,
    evidence: Sequence[str],
) -> float:
    """Fraction of evidence phrases found in at least one chunk of the right document."""
    if not evidence:
        return 0.0
    texts = [normalize(text) for filename, text in chunks if filename == relevant_document]
    found = sum(1 for phrase in evidence if any(normalize(phrase) in text for text in texts))
    return found / len(evidence)


def precision_at_k(flags: Sequence[bool], k: int) -> float:
    return sum(flags[:k]) / k if k > 0 else 0.0


def hit_at_k(flags: Sequence[bool], k: int) -> float:
    return 1.0 if any(flags[:k]) else 0.0


def reciprocal_rank(flags: Sequence[bool]) -> float:
    for position, flag in enumerate(flags, start=1):
        if flag:
            return 1.0 / position
    return 0.0


def groundedness(answer: str, context_texts: Iterable[str]) -> float | None:
    """Share of the answer's content words that appear in the context (``None`` if no words)."""
    clean = re.sub(r"\[\d+\]", " ", answer)
    words = set(tokenize(clean))
    if not words:
        return None
    context_words = set(tokenize(" ".join(context_texts)))
    return len(words & context_words) / len(words)


def keyword_coverage(answer: str, keywords: Sequence[str]) -> float | None:
    """Share of expected keywords (case-insensitive substrings) present in the answer."""
    if not keywords:
        return None
    text = normalize(answer)
    return sum(1 for k in keywords if normalize(k) in text) / len(keywords)


def mean(values: Iterable[float | None]) -> float | None:
    present = [v for v in values if v is not None]
    return sum(present) / len(present) if present else None


def percentile(values: Sequence[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, round(pct / 100 * (len(ordered) - 1))))
    return ordered[index]


def threshold_table(
    answerable_scores: Sequence[float],
    unanswerable_scores: Sequence[float],
    thresholds: Sequence[float],
) -> list[dict[str, float]]:
    """For each threshold: how many answerable questions pass it and how many unanswerable ones are blocked."""
    rows = []
    for t in thresholds:
        accepted = sum(1 for s in answerable_scores if s >= t) / len(answerable_scores) if answerable_scores else 0.0
        refused = sum(1 for s in unanswerable_scores if s < t) / len(unanswerable_scores) if unanswerable_scores else 0.0
        rows.append({"threshold": t, "answerable_accepted": accepted, "unanswerable_refused": refused,
                     "balanced_accuracy": (accepted + refused) / 2})
    return rows
