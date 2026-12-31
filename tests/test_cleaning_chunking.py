"""Text cleaning and chunking."""

from __future__ import annotations

import pytest

from app.core.exceptions import BadRequestError
from app.models.domain import ParsedDocument, Segment
from app.rag.chunking import chunk_document, validate_chunk_settings
from app.rag.cleaning import clean_text


def test_clean_text_removes_control_characters_and_normalises_whitespace():
    raw = "Hello\x00   world\u00a0!\r\n\r\n\r\n\r\nNext   paragraph\t here"
    cleaned = clean_text(raw)
    assert "\x00" not in cleaned
    assert "Hello world !" in cleaned
    assert "\n\n\n" not in cleaned
    assert "Next paragraph here" in cleaned


def test_clean_text_joins_hyphenated_line_breaks():
    assert "information" in clean_text("infor-\nmation retrieval")


def test_clean_text_keeps_paragraph_breaks_but_unwraps_hard_wrapped_lines():
    cleaned = clean_text("This sentence was wrapped\nby a PDF export.\n\nSecond paragraph.")
    assert "wrapped by a PDF export." in cleaned
    assert "\n\n" in cleaned


def test_clean_text_of_empty_input_is_empty():
    assert clean_text("   \n\t ") == ""


def _document(text: str, page: int | None = 1, section: str | None = "Policy") -> ParsedDocument:
    return ParsedDocument(segments=[Segment(text=text, page=page, section=section)], page_count=page)


def _chunks(parsed: ParsedDocument, size: int = 300, overlap: int = 50):
    return chunk_document(
        parsed, document_id="doc1", owner_id=7, filename="policy.md", file_type="md", chunk_size=size, chunk_overlap=overlap
    )


def test_chunks_respect_size_limit_and_keep_metadata():
    text = " ".join(f"Sentence number {i} explains one small rule." for i in range(80))
    chunks = _chunks(_document(text, page=3, section="Leave > Annual"))
    assert len(chunks) > 3
    assert all(len(c.text) <= 300 for c in chunks)
    assert {c.page for c in chunks} == {3}
    assert {c.section for c in chunks} == {"Leave > Annual"}
    assert [c.index for c in chunks] == list(range(len(chunks)))
    assert chunks[0].id == "doc1-00000"
    assert all(c.owner_id == 7 and c.filename == "policy.md" for c in chunks)


def test_chunk_overlap_repeats_text_between_neighbours():
    text = " ".join(f"word{i}" for i in range(400))
    chunks = _chunks(_document(text), size=200, overlap=60)
    first_tail = chunks[0].text.split()[-3:]
    assert all(word in chunks[1].text for word in first_tail)


def test_short_text_becomes_a_single_chunk():
    chunks = _chunks(_document("Annual leave is 24 days per year for full-time staff."))
    assert len(chunks) == 1


def test_fragments_without_real_content_are_dropped():
    parsed = ParsedDocument(segments=[Segment(text="12"), Segment(text="---"), Segment(text="A proper sentence with content.")])
    assert [c.text for c in _chunks(parsed)] == ["A proper sentence with content."]


def test_segments_keep_their_own_pages():
    parsed = ParsedDocument(
        segments=[Segment("First page text with enough words.", page=1), Segment("Second page text with enough words.", page=2)],
        page_count=2,
    )
    assert [c.page for c in _chunks(parsed)] == [1, 2]


def test_embedding_text_contains_filename_and_section():
    chunk = _chunks(_document("Some policy text that is long enough.", section="Leave"))[0]
    assert chunk.embedding_text.startswith("policy.md - Leave\n")


def test_metadata_round_trip_uses_simple_values():
    chunk = _chunks(_document("Some policy text that is long enough.", page=None, section=None))[0]
    metadata = chunk.to_metadata()
    assert metadata["page"] == -1 and metadata["section"] == ""
    restored = type(chunk).from_store(chunk.id, chunk.text, metadata)
    assert restored == chunk


@pytest.mark.parametrize(
    "size, overlap",
    [(50, 0), (500, -1), (500, 300), (200, 101)],
)
def test_invalid_chunk_settings_are_rejected(size, overlap):
    with pytest.raises(BadRequestError):
        validate_chunk_settings(size, overlap)


def test_valid_chunk_settings_are_accepted():
    validate_chunk_settings(800, 120)
