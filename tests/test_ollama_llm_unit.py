"""OllamaLLM behaviour that can be checked without a running Ollama server (the network pieces are faked)."""

from __future__ import annotations

import pytest
from langchain_core.messages import AIMessage

from app.config import Settings
from app.core.exceptions import LLMUnavailableError
from app.rag.llm import ChatMessage, OllamaLLM


class _FakeChatModel:
    def __init__(self, message: AIMessage | Exception) -> None:
        self.message = message

    def invoke(self, _messages):
        if isinstance(self.message, Exception):
            raise self.message
        return self.message


def _llm(monkeypatch, message: AIMessage | Exception, *, thinking_capable: bool | None) -> OllamaLLM:
    llm = OllamaLLM(Settings(_env_file=None, llm_max_tokens=100))
    monkeypatch.setattr(llm, "_chat_model", lambda *_a, **_k: _FakeChatModel(message))
    llm._thinking_capable = thinking_capable
    return llm


ASK = [ChatMessage("user", "hello")]


def test_plain_answers_are_returned(monkeypatch):
    reply = AIMessage(content="24 days [1]", response_metadata={"done_reason": "stop"})
    assert _llm(monkeypatch, reply, thinking_capable=False).generate(ASK) == "24 days [1]"


def test_reasoning_before_a_lone_closing_tag_is_removed(monkeypatch):
    reply = AIMessage(content="Hmm, the user wants the leave days...\n</think>\n\n24 days [1]", response_metadata={"done_reason": "stop"})
    assert _llm(monkeypatch, reply, thinking_capable=True).generate(ASK) == "24 days [1]"


def test_a_thinking_model_that_runs_out_of_tokens_is_reported_not_shown(monkeypatch):
    reply = AIMessage(content="Hmm, the user asked for... I should check the excerpts and", response_metadata={"done_reason": "length"})
    with pytest.raises(LLMUnavailableError) as caught:
        _llm(monkeypatch, reply, thinking_capable=True).generate(ASK)
    assert "ran out of its 100-token limit" in caught.value.message and "qwen3:4b-instruct" in caught.value.message


def test_a_cut_off_answer_from_a_normal_model_is_still_returned(monkeypatch):
    reply = AIMessage(content="The notice period is two months and", response_metadata={"done_reason": "length"})
    assert _llm(monkeypatch, reply, thinking_capable=False).generate(ASK) == "The notice period is two months and"


def test_connection_problems_become_a_helpful_error(monkeypatch):
    with pytest.raises(LLMUnavailableError) as caught:
        _llm(monkeypatch, ConnectionError("refused"), thinking_capable=False).generate(ASK)
    assert "ollama pull" in caught.value.message


def test_capability_lookup_is_cached(monkeypatch):
    calls = []

    class _Response:
        def raise_for_status(self): ...
        def json(self): return {"capabilities": ["completion", "thinking"]}

    monkeypatch.setattr("app.rag.llm.requests.post", lambda *a, **k: calls.append(1) or _Response())
    llm = OllamaLLM(Settings(_env_file=None))
    assert llm._is_thinking_model() is True and llm._is_thinking_model() is True
    assert len(calls) == 1
