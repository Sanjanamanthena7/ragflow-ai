"""Hybrid retrieval, context building, citations, query rewriting and the answer pipeline."""

from __future__ import annotations

import pytest

from app.models.domain import Chunk, HistoryTurn, QueryOptions, RetrievedChunk
from app.rag.citations import build_citations
from app.rag.context import build_context
from app.rag.llm import ChatMessage, FakeLLM, strip_reasoning
from app.rag.prompts import NO_ANSWER_TEXT, is_no_answer
from app.rag.query_rewriter import QueryRewriter, needs_rewrite
from app.rag.reranker import LexicalReranker
from app.services.container import ServiceContainer
from tests.conftest import SAMPLE_DIR

OWNER = 1


@pytest.fixture
def ready(container: ServiceContainer, tmp_path):
    """A pipeline that has indexed every sample document for owner 1."""
    pipeline = container.pipeline
    for number, path in enumerate(sorted(SAMPLE_DIR.iterdir())):
        if path.suffix.lstrip(".") in ("pdf", "docx", "txt", "md"):
            pipeline.ingest_file(
                path=path, document_id=f"doc{number}", owner_id=OWNER, filename=path.name,
                file_type=path.suffix.lstrip("."), chunk_size=600, chunk_overlap=100,
            )
    return pipeline


def _filenames(result) -> list[str]:
    return [c.chunk.filename for c in result.chunks]


# ------------------------------------------------------------------- retrieval
def test_hybrid_retrieval_finds_the_right_document(ready):
    result = ready.retrieve("How many days of annual leave do employees get?", OWNER, QueryOptions(top_k=3))
    assert "hr_policy.pdf" in _filenames(result)
    assert result.chunks[0].rank == 1 and result.latency_ms > 0
    assert result.chunks == sorted(result.chunks, key=lambda c: c.rank)


def test_keyword_search_finds_exact_identifiers(ready):
    result = ready.retrieve("E2004", OWNER, QueryOptions(top_k=3, mode="keyword"))
    assert result.chunks and "E2004" in result.chunks[0].chunk.text
    assert result.chunks[0].found_by == ["keyword"]


def test_semantic_mode_does_not_use_keyword_scores(ready):
    result = ready.retrieve("rate limit requests per minute", OWNER, QueryOptions(top_k=3, mode="semantic"))
    assert result.chunks and all(c.found_by == ["semantic"] for c in result.chunks)
    assert result.keyword_candidates == 0


def test_hybrid_marks_chunks_found_by_both_methods(ready):
    result = ready.retrieve("notice period after confirmation", OWNER, QueryOptions(top_k=5))
    assert any(set(c.found_by) == {"semantic", "keyword"} for c in result.chunks)
    assert all(0.0 <= c.relevance <= 1.0 for c in result.chunks)


def test_metadata_filters_limit_results(ready):
    only_md = ready.retrieve("leave", OWNER, QueryOptions(top_k=10, file_types=["md"]))
    assert only_md.chunks and {c.chunk.file_type for c in only_md.chunks} == {"md"}
    one_doc = ready.retrieve("leave", OWNER, QueryOptions(top_k=10, document_ids=["doc0"]))
    assert {c.chunk.document_id for c in one_doc.chunks} == {"doc0"}


def test_top_k_is_respected(ready):
    assert len(ready.retrieve("company", OWNER, QueryOptions(top_k=2)).chunks) == 2


def test_other_users_documents_are_never_returned(ready):
    assert ready.retrieve("annual leave", owner_id=2, options=QueryOptions()).chunks == []


def test_reranker_reorders_and_reports_scores(ready):
    result = ready.retrieve("What is the referral bonus for senior roles?", OWNER, QueryOptions(top_k=3, use_reranker=True))
    assert result.reranked and all(c.rerank is not None for c in result.chunks)
    scores = [c.rerank for c in result.chunks]
    assert scores == sorted(scores, reverse=True)


def test_lexical_reranker_prefers_the_matching_passage():
    scores = LexicalReranker().score("notice period", ["The notice period is 30 days.", "Free fruit is provided."])
    assert scores[0] > scores[1]


def test_confidence_is_higher_for_answerable_than_off_topic_questions(ready):
    good = ready.retrieve("How many days of annual leave do employees get?", OWNER, QueryOptions())
    off_topic = ready.retrieve("quantum chromodynamics gluon plasma", OWNER, QueryOptions())
    assert good.confidence_score > off_topic.confidence_score
    assert good.confidence in ("high", "medium")


def test_empty_index_gives_no_chunks_and_confidence_none(container):
    result = container.pipeline.retrieve("anything at all", OWNER, QueryOptions())
    assert result.chunks == [] and result.confidence == "none"


def test_deleting_a_document_removes_it_from_search(ready):
    ready.delete_document(OWNER, "doc2")
    result = ready.retrieve("E2004 error code", OWNER, QueryOptions(mode="keyword", top_k=5))
    assert all(c.chunk.document_id != "doc2" for c in result.chunks)


def test_reingesting_replaces_old_chunks(container, tmp_path):
    path = tmp_path / "note.txt"
    path.write_text("Original text about the parking policy for employees.", encoding="utf-8")
    args = dict(path=path, document_id="n1", owner_id=OWNER, filename="note.txt", file_type="txt", chunk_size=300, chunk_overlap=50)
    container.pipeline.ingest_file(**args)
    path.write_text("Replacement text about the cafeteria menu for employees.", encoding="utf-8")
    container.pipeline.ingest_file(**args)
    assert container.store.count() == 1
    assert "cafeteria" in container.pipeline.retrieve("cafeteria", OWNER, QueryOptions(mode="keyword")).chunks[0].chunk.text


# ------------------------------------------------------------- context + citations
def _retrieved(text: str, index: int, page: int | None = None, section: str | None = None) -> RetrievedChunk:
    chunk = Chunk(id=f"d-{index}", document_id="d", owner_id=1, filename="f.pdf", file_type="pdf", index=index, text=text, page=page, section=section)
    return RetrievedChunk(chunk=chunk, relevance=0.6, rank=index + 1)


def test_context_is_numbered_and_names_the_source():
    bundle = build_context([_retrieved("Leave is 24 days.", 0, page=2, section="Leave"), _retrieved("Notice is 30 days.", 1)], 2000)
    assert "[1] Source: f.pdf, page 2, section: Leave\nLeave is 24 days." in bundle.text
    assert "[2] Source: f.pdf\nNotice is 30 days." in bundle.text
    assert len(bundle.chunks) == 2 and not bundle.truncated


def test_context_respects_the_token_budget_but_keeps_the_best_chunk():
    chunks = [_retrieved(f"topic{i} " * 400, i) for i in range(5)]
    bundle = build_context(chunks, token_budget=700)
    assert 1 <= len(bundle.chunks) < 5 and bundle.truncated
    assert bundle.chunks[0] is chunks[0]


def test_context_truncates_a_single_oversized_chunk():
    bundle = build_context([_retrieved("word " * 5000, 0)], token_budget=300)
    assert len(bundle.chunks) == 1 and bundle.truncated and len(bundle.text) < 2000


def test_context_skips_identical_duplicate_chunks():
    bundle = build_context([_retrieved("Same text twice here.", 0), _retrieved("Same  text twice here.", 1)], 2000)
    assert len(bundle.chunks) == 1


def test_citations_keep_valid_markers_and_drop_invented_ones():
    bundle = build_context([_retrieved("Leave is 24 days per year.", 0, page=2), _retrieved("Notice is 30 days.", 1)], 2000)
    answer, citations = build_citations("Leave is 24 days [1]. Notice is 30 days [2][7]. Bonus is big [9].", bundle, "leave days")
    assert "[7]" not in answer and "[9]" not in answer and "[1]" in answer and "[2]" in answer
    assert [(c.index, c.cited) for c in citations] == [(1, True), (2, True)]
    assert citations[0].page == 2 and citations[0].filename == "f.pdf" and "24 days" in citations[0].snippet


def test_citations_list_uncited_chunks_after_cited_ones():
    bundle = build_context([_retrieved("First fact here.", 0), _retrieved("Second fact here.", 1), _retrieved("Third fact here.", 2)], 2000)
    _, citations = build_citations("Only the second matters [2].", bundle, "second")
    assert [(c.index, c.cited) for c in citations] == [(2, True), (1, False), (3, False)]


def test_grouped_citation_markers_are_split():
    bundle = build_context([_retrieved("One fact.", 0), _retrieved("Another fact.", 1)], 2000)
    answer, citations = build_citations("Both facts agree [1, 2].", bundle, "facts")
    assert "[1][2]" in answer and all(c.cited for c in citations)


def test_no_answer_detection():
    assert is_no_answer(NO_ANSWER_TEXT)
    assert is_no_answer("Sorry, I could not find the information in the documents.")
    assert not is_no_answer("Annual leave is 24 days [1].")


def test_strip_reasoning_removes_think_blocks():
    assert strip_reasoning("<think>let me think...</think>\nThe answer is 24 days.") == "The answer is 24 days."
    assert strip_reasoning("no blocks here") == "no blocks here"
    assert strip_reasoning("cut off thinking</think> final") == "final"


# ----------------------------------------------------------------- query rewriting
HISTORY = [HistoryTurn("user", "How many days of annual leave do employees get?"), HistoryTurn("assistant", "24 days [1].")]


def test_needs_rewrite_detects_followups():
    assert needs_rewrite("What about sick leave?", HISTORY)
    assert needs_rewrite("Does it carry forward to next year?", HISTORY)
    assert not needs_rewrite("What is the notice period for senior employees after confirmation?", HISTORY)
    assert not needs_rewrite("What about sick leave?", [])


def test_rewriter_uses_the_model_for_followups():
    llm = FakeLLM(lambda messages: "How many days of sick leave do employees get?")
    assert QueryRewriter(llm).rewrite("What about sick leave?", HISTORY) == "How many days of sick leave do employees get?"
    assert "Conversation:" in llm.calls[0][-1].content


def test_rewriter_leaves_standalone_questions_alone():
    llm = FakeLLM()
    question = "What is the notice period for senior employees after confirmation?"
    assert QueryRewriter(llm).rewrite(question, HISTORY) == question
    assert llm.calls == []


def test_rewriter_ignores_a_reply_that_is_not_a_question():
    llm = FakeLLM(lambda messages: "I couldn't find that information in the uploaded documents.")
    rewritten = QueryRewriter(llm).rewrite("What about sick leave?", HISTORY)
    assert "annual leave" in rewritten and "sick leave" in rewritten


def test_keyword_search_works_with_a_single_small_document(container, tmp_path):
    """Regression: textbook BM25 gives negative scores when every chunk contains the word."""
    path = tmp_path / "only.txt"
    path.write_text("The cafeteria opens at eight every morning for all employees.", encoding="utf-8")
    container.pipeline.ingest_file(
        path=path, document_id="only", owner_id=OWNER, filename="only.txt", file_type="txt", chunk_size=300, chunk_overlap=50
    )
    hit = container.pipeline.retrieve("cafeteria", OWNER, QueryOptions(mode="keyword")).chunks
    assert len(hit) == 1 and hit[0].keyword == 1.0


def test_rewriter_falls_back_to_previous_question_when_model_is_down():
    llm = FakeLLM()
    llm.available = False
    rewritten = QueryRewriter(llm).rewrite("What about sick leave?", HISTORY)
    assert "annual leave" in rewritten and "sick leave" in rewritten


# --------------------------------------------------------------------- answering
def test_answer_is_grounded_and_cited(ready):
    result = ready.answer("How many days of annual leave do employees get?", OWNER, [], QueryOptions(top_k=3))
    assert result.status == "answered"
    assert any(c.cited for c in result.citations)
    assert result.model == "fake-llm" and result.total_ms >= result.retrieval_ms
    assert result.confidence in ("high", "medium")


def test_answer_for_unrelated_question_does_not_call_the_model(ready, fake_llm):
    before = len(fake_llm.calls)
    result = ready.answer("zzzxqv blorptastic wumpus", OWNER, [], QueryOptions())
    assert result.status == "no_answer" and result.answer == NO_ANSWER_TEXT and result.citations == []
    assert len(fake_llm.calls) == before


def test_model_saying_not_found_becomes_a_clean_no_answer(ready, fake_llm):
    fake_llm.responder = lambda messages: "I couldn't find that information in the uploaded documents."
    result = ready.answer("How many days of annual leave do employees get?", OWNER, [], QueryOptions())
    assert result.status == "no_answer" and result.citations == []


def test_when_the_model_is_down_the_passages_are_still_returned(ready, fake_llm):
    fake_llm.available = False
    result = ready.answer("How many days of annual leave do employees get?", OWNER, [], QueryOptions())
    assert result.status == "llm_unavailable" and result.citations and result.notice
    assert not any(c.cited for c in result.citations)


def test_prompt_contains_history_but_not_old_citation_markers(ready, fake_llm):
    fake_llm.responder = lambda messages: (
        "Can unused annual leave be carried forward to the next year?" if "Last question" in messages[-1].content else "Yes, up to 10 days [1]."
    )
    history = [HistoryTurn("user", "How many days of annual leave do employees get?"), HistoryTurn("assistant", "They get 24 days [1].")]
    ready.answer("Does it carry forward?", OWNER, history, QueryOptions(include_prompt=True))
    prompt_messages = fake_llm.calls[-1]
    assert "Document excerpts:" in prompt_messages[-1].content, "the answering call should be the last call"
    assert prompt_messages[0].role == "system"
    assert any(m.role == "assistant" and "24 days" in m.content and "[1]" not in m.content for m in prompt_messages)
    assert prompt_messages[-1].role == "user" and "Document excerpts:" in prompt_messages[-1].content


def test_prompt_is_returned_only_when_requested(ready):
    assert ready.answer("annual leave days", OWNER, [], QueryOptions(include_prompt=False)).prompt is None
    assert "Document excerpts" in (ready.answer("annual leave days", OWNER, [], QueryOptions(include_prompt=True)).prompt or "")


def test_followup_is_rewritten_before_retrieval(ready, fake_llm):
    fake_llm.responder = lambda messages: (
        "What is the notice period after confirmation?" if "Last question" in messages[-1].content else "30 days [1]."
    )
    history = [HistoryTurn("user", "Tell me about employment terms"), HistoryTurn("assistant", "See probation and notice.")]
    result = ready.answer("And after confirmation?", OWNER, history, QueryOptions())
    assert result.standalone_question == "What is the notice period after confirmation?"
    assert result.retrieval.query == result.standalone_question
