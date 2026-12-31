"""Query rewriting for follow-up questions.

In a chat, people ask "What about for contractors?" The retriever cannot search for that:
it has no idea what "that" refers to. We use the conversation history to turn follow-ups
into standalone questions ("What is the leave policy for contractors?") before searching.
"""

from __future__ import annotations

import logging
import re

from app.core.exceptions import LLMUnavailableError
from app.models.domain import HistoryTurn
from app.rag.llm import ChatMessage, LLMClient, strip_reasoning
from app.rag.prompts import REWRITE_SYSTEM_PROMPT, is_no_answer

logger = logging.getLogger(__name__)

_REFERENCE_WORDS = re.compile(
    r"\b(it|its|they|them|their|this|that|those|these|he|she|his|her|there|same|above|previous|earlier|former|latter|one|ones)\b",
    re.IGNORECASE,
)
_FOLLOW_UP_START = re.compile(r"^\s*(and|also|but|so|then|what about|how about|what if|why|how long|how many|how much)\b", re.IGNORECASE)
_MAX_REWRITE_CHARS = 400


def needs_rewrite(question: str, history: list[HistoryTurn]) -> bool:
    """Cheap check: only questions that look like follow-ups are worth an extra model call."""
    if not history:
        return False
    return (
        len(question.split()) <= 6
        or bool(_REFERENCE_WORDS.search(question))
        or bool(_FOLLOW_UP_START.match(question))
    )


class QueryRewriter:
    def __init__(self, llm: LLMClient) -> None:
        self.llm = llm

    def rewrite(self, question: str, history: list[HistoryTurn]) -> str:
        """Return a standalone version of ``question`` (or the original when no rewrite is needed)."""
        if not needs_rewrite(question, history):
            return question
        transcript = "\n".join(f"{t.role.capitalize()}: {t.content[:300]}" for t in history[-4:])
        messages = [
            ChatMessage("system", REWRITE_SYSTEM_PROMPT),
            ChatMessage("user", f"Conversation:\n{transcript}\n\nLast question: {question}\n\nStandalone question:"),
        ]
        try:
            raw = self.llm.generate(messages, temperature=0.0, max_tokens=80)
        except LLMUnavailableError:
            logger.info("Query rewriting skipped: language model unavailable")
            return self._fallback(question, history)
        rewritten = strip_reasoning(raw).strip().splitlines()[0].strip().strip("\"'`") if raw.strip() else ""
        rewritten = re.sub(r"^(standalone question|rewritten question)\s*:\s*", "", rewritten, flags=re.IGNORECASE)
        if not rewritten or len(rewritten) > _MAX_REWRITE_CHARS or is_no_answer(rewritten):
            return self._fallback(question, history)  # the model misunderstood the task
        return rewritten

    @staticmethod
    def _fallback(question: str, history: list[HistoryTurn]) -> str:
        """Without a model, search for the previous question and the follow-up together."""
        previous = next((t.content for t in reversed(history) if t.role == "user"), "")
        return f"{previous} {question}".strip() if previous else question
