"""Text helpers: tokenising for keyword search, token estimates and snippets."""

from __future__ import annotations

import math
import re

_WORD_RE = re.compile(r"[a-z0-9]+(?:[._'][a-z0-9]+)*")

STOPWORDS: frozenset[str] = frozenset(
    """a about above after again all also am an and any are as at be because been before being below between both
    but by can could did do does doing down during each few for from further had has have having he her here hers
    him his how i if in into is it its just me more most my no nor not now of off on once only or other our out over
    own same she should so some such than that the their them then there these they this those through to too under
    until up very was we were what when where which while who whom why will with would you your tell please say
    give explain describe list""".split()
)


def _stem(token: str) -> str:
    """A tiny suffix stripper so that 'days' matches 'day' and 'approved' matches 'approval'."""
    if len(token) <= 3 or token.isdigit():
        return token
    for suffix in ("ations", "ation", "ings", "ing", "edly", "ied", "ies", "ed", "es", "s"):
        if token.endswith(suffix) and len(token) - len(suffix) >= 3:
            stem = token[: -len(suffix)]
            return stem + "y" if suffix in ("ied", "ies") else stem
    return token


def tokenize(text: str, *, remove_stopwords: bool = True) -> list[str]:
    """Lower-case, split into words and lightly stem them (for BM25 and word coverage)."""
    tokens = _WORD_RE.findall(text.lower())
    if remove_stopwords:
        tokens = [t for t in tokens if t not in STOPWORDS]
    return [_stem(t) for t in tokens]


def estimate_tokens(text: str) -> int:
    """Rough token count (about four characters per token for English)."""
    return max(1, math.ceil(len(text) / 4))


_TABLE_RULE = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$")


def plain_text(text: str) -> str:
    """Strip Markdown decoration (headings, table pipes, emphasis, code ticks) for display.

    Only used for the short source snippets shown to people; retrieval and the language
    model always see the original text.
    """
    lines = []
    for line in text.splitlines():
        if _TABLE_RULE.match(line):
            continue  # the "| --- | --- |" line under a table header
        line = re.sub(r"^\s{0,3}#{1,6}\s*", "", line)  # heading markers
        if line.lstrip().startswith("|"):
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            line = " · ".join(c for c in cells if c)  # table row -> "a · b · c"
        line = re.sub(r"\*\*|__|`", "", line)
        line = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", line)  # [label](url) -> label
        lines.append(line)
    return "\n".join(lines)


def make_snippet(text: str, query_terms: list[str] | None = None, max_chars: int = 320) -> str:
    """Return a short excerpt of ``text``, centred on the first query word that appears."""
    flat = re.sub(r"\s+", " ", plain_text(text)).strip()
    if len(flat) <= max_chars:
        return flat
    start = 0
    lowered = flat.lower()
    for term in query_terms or []:
        pos = lowered.find(term.lower())
        if pos != -1:
            start = max(0, pos - max_chars // 3)
            break
    if start > 0:
        # Do not start in the middle of a word.
        space = flat.find(" ", start)
        start = space + 1 if space != -1 else start
    end = min(len(flat), start + max_chars)
    snippet = flat[start:end].strip()
    return ("… " if start > 0 else "") + snippet + (" …" if end < len(flat) else "")
