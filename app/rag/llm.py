"""Stage 12 - the language model.

``OllamaLLM`` talks to a local Ollama server through LangChain's ``ChatOllama``.
``FakeLLM`` is a tiny stand-in used by the automated tests so they never need a model.
"""

from __future__ import annotations

import logging
import re
import threading
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import requests

from app.config import Settings
from app.core.exceptions import LLMUnavailableError

logger = logging.getLogger(__name__)

_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


@dataclass(frozen=True)
class ChatMessage:
    role: Literal["system", "user", "assistant"]
    content: str


def strip_reasoning(text: str) -> str:
    """Remove ``<think>...</think>`` blocks that reasoning models such as Qwen3 may emit."""
    text = _THINK_BLOCK.sub("", text)
    if "</think>" in text:  # an unbalanced block: keep only what follows it
        text = text.split("</think>", 1)[1]
    return text.strip()


class LLMClient(ABC):
    name: str

    @abstractmethod
    def generate(self, messages: list[ChatMessage], *, temperature: float | None = None, max_tokens: int | None = None) -> str:
        """Return the model's reply. Raises :class:`LLMUnavailableError` on any failure."""

    @abstractmethod
    def status(self) -> dict[str, object]:
        """Cheap health information: ``{"reachable": bool, "model_available": bool, ...}``."""


class OllamaLLM(LLMClient):
    """Local LLM served by Ollama (https://ollama.com)."""

    def __init__(self, settings: Settings) -> None:
        self.name = settings.ollama_model
        self._base_url = settings.ollama_base_url.rstrip("/")
        self._temperature = settings.llm_temperature
        self._num_ctx = settings.llm_num_ctx
        self._max_tokens = settings.llm_max_tokens
        self._timeout = settings.llm_timeout_seconds
        self._clients: dict[tuple[float, int], object] = {}
        self._thinking_capable: bool | None = None
        self._lock = threading.Lock()

    def _chat_model(self, temperature: float, max_tokens: int):
        key = (temperature, max_tokens)
        with self._lock:
            if key not in self._clients:
                from langchain_ollama import ChatOllama

                self._clients[key] = ChatOllama(
                    model=self.name,
                    base_url=self._base_url,
                    temperature=temperature,
                    num_ctx=self._num_ctx,
                    num_predict=max_tokens,
                    reasoning=False,  # no hidden "thinking": faster and cleaner answers
                    client_kwargs={"timeout": self._timeout},
                )
            return self._clients[key]

    def generate(self, messages: list[ChatMessage], *, temperature: float | None = None, max_tokens: int | None = None) -> str:
        from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

        mapping = {"system": SystemMessage, "user": HumanMessage, "assistant": AIMessage}
        lc_messages = [mapping[m.role](content=m.content) for m in messages]
        model = self._chat_model(
            self._temperature if temperature is None else temperature, max_tokens or self._max_tokens
        )
        try:
            reply = model.invoke(lc_messages)  # type: ignore[attr-defined]
        except Exception as exc:
            logger.warning("Ollama call failed: %s", type(exc).__name__)
            raise LLMUnavailableError(
                f"The language model '{self.name}' could not be reached at {self._base_url}. "
                f"Start Ollama and run: ollama pull {self.name}"
            ) from exc
        content = reply.content if isinstance(reply.content, str) else str(reply.content)
        truncated = (getattr(reply, "response_metadata", None) or {}).get("done_reason") == "length"
        if truncated and "</think>" not in content and self._is_thinking_model():
            # A "thinking" model that used its whole budget before reaching the answer: what we have
            # is its private reasoning, which must not be shown to the user as if it were the answer.
            raise LLMUnavailableError(
                f"The model '{self.name}' ran out of its {max_tokens or self._max_tokens}-token limit while still "
                "reasoning. Use a non-thinking model (for example `ollama pull qwen3:4b-instruct` and set "
                "OLLAMA_MODEL=qwen3:4b-instruct) or raise LLM_MAX_TOKENS."
            )
        return strip_reasoning(content)

    def _is_thinking_model(self) -> bool:
        """Does Ollama list "thinking" among this model's capabilities? (asked once, then remembered)"""
        if self._thinking_capable is None:
            try:
                response = requests.post(f"{self._base_url}/api/show", json={"model": self.name}, timeout=5)
                response.raise_for_status()
                self._thinking_capable = "thinking" in (response.json().get("capabilities") or [])
            except (requests.RequestException, ValueError):
                return False  # unknown: do not remember, try again next time
        return self._thinking_capable

    def status(self) -> dict[str, object]:
        info: dict[str, object] = {"backend": "ollama", "model": self.name, "reachable": False, "model_available": False}
        try:
            response = requests.get(f"{self._base_url}/api/tags", timeout=5)  # generous: the PC may be busy indexing
            response.raise_for_status()
            names = {m.get("name", "") for m in response.json().get("models", [])}
            info["reachable"] = True
            wanted = self.name if ":" in self.name else f"{self.name}:latest"
            info["model_available"] = wanted in names
            info["installed_models"] = sorted(names)
        except (requests.RequestException, ValueError):
            pass
        return info


class FakeLLM(LLMClient):
    """Deterministic stand-in for tests and demos without a model.

    By default it answers extractively: it quotes the first sentence of excerpt [1] and
    cites it, or says the information was not found when the prompt has no excerpts.
    A custom ``responder`` can be supplied to script exact replies.
    """

    name = "fake-llm"

    def __init__(self, responder: Callable[[list[ChatMessage]], str] | None = None) -> None:
        self.responder = responder
        self.calls: list[list[ChatMessage]] = []
        self.available = True

    def generate(self, messages: list[ChatMessage], *, temperature: float | None = None, max_tokens: int | None = None) -> str:
        self.calls.append(messages)
        if not self.available:
            raise LLMUnavailableError("The fake language model is switched off.")
        if self.responder is not None:
            return self.responder(messages)
        prompt = messages[-1].content
        match = re.search(r"\[1\][^\n]*\n(.+?)(?:\n\n|\nQuestion:)", prompt, re.DOTALL)
        if not match:
            return "I couldn't find that information in the uploaded documents."
        first_sentence = re.split(r"(?<=[.!?])\s", match.group(1).strip())[0]
        return f"{first_sentence} [1]"

    def status(self) -> dict[str, object]:
        return {"backend": "fake", "model": self.name, "reachable": self.available, "model_available": self.available}


def get_llm(settings: Settings) -> LLMClient:
    if settings.llm_backend == "fake":
        return FakeLLM()
    return OllamaLLM(settings)
