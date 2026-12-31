"""Text extraction from PDF, DOCX, TXT and Markdown, including damaged files."""

from __future__ import annotations

from pathlib import Path

import pymupdf
import pytest
from docx import Document

from app.core.exceptions import DocumentParseError, UnsupportedFileTypeError
from app.rag.loaders import load_document
from tests.conftest import SAMPLE_DIR


def test_txt_is_read_as_a_single_segment(tmp_path: Path):
    path = tmp_path / "note.txt"
    path.write_text("Hello world.\n\nSecond paragraph about leave.", encoding="utf-8")
    parsed = load_document(path, "txt")
    assert "Second paragraph about leave." in " ".join(s.text for s in parsed.segments)
    assert parsed.segments[0].page is None


def test_txt_with_windows_encoding_is_decoded(tmp_path: Path):
    path = tmp_path / "legacy.txt"
    path.write_bytes("Caf\xe9 policy: pay 100 \u20ac".encode("cp1252"))
    assert "Café policy" in load_document(path, "txt").segments[0].text


def test_markdown_sections_follow_headings(tmp_path: Path):
    path = tmp_path / "guide.md"
    path.write_text("# Leave\n\nIntro text here.\n\n## Annual\n\n24 days of leave.\n\n## Sick\n\n12 days of sick leave.\n", encoding="utf-8")
    sections = {s.section: s.text for s in load_document(path, "md").segments}
    assert "Leave > Annual" in sections and "24 days" in sections["Leave > Annual"]
    assert "Leave > Sick" in sections


def test_markdown_ignores_hash_lines_inside_code_blocks(tmp_path: Path):
    path = tmp_path / "code.md"
    path.write_text("# Setup\n\n```bash\n# this is a comment, not a heading\nrun --now\n```\n", encoding="utf-8")
    sections = {s.section for s in load_document(path, "md").segments}
    assert sections == {"Setup"}


def test_docx_text_headings_and_tables_are_extracted(tmp_path: Path):
    path = tmp_path / "doc.docx"
    document = Document()
    document.add_heading("Hiring", level=1)
    document.add_heading("Stages", level=2)
    document.add_paragraph("Screening takes two business days.")
    table = document.add_table(rows=2, cols=2)
    table.cell(0, 0).text, table.cell(0, 1).text = "Stage", "Owner"
    table.cell(1, 0).text, table.cell(1, 1).text = "Offer", "Compensation team"
    document.save(path)
    parsed = load_document(path, "docx")
    text = " ".join(s.text for s in parsed.segments)
    assert "Screening takes two business days." in text
    assert "Compensation team" in text
    assert any(s.section == "Hiring > Stages" for s in parsed.segments)


def _make_pdf(path: Path, pages: list[str]) -> None:
    pdf = pymupdf.open()
    for text in pages:
        page = pdf.new_page()
        page.insert_textbox(pymupdf.Rect(50, 50, 545, 790), text, fontsize=11)
    pdf.save(path)
    pdf.close()


def test_pdf_pages_are_numbered(tmp_path: Path):
    path = tmp_path / "doc.pdf"
    _make_pdf(path, ["Page one talks about annual leave of 24 days.", "Page two talks about the notice period of 30 days."])
    parsed = load_document(path, "pdf")
    assert parsed.page_count == 2
    by_page = {s.page: s.text for s in parsed.segments}
    assert "annual leave" in by_page[1] and "notice period" in by_page[2]


def test_pdf_without_text_is_rejected_as_scanned(tmp_path: Path):
    path = tmp_path / "blank.pdf"
    pdf = pymupdf.open()
    pdf.new_page()
    pdf.save(path)
    pdf.close()
    with pytest.raises(DocumentParseError, match="scanned|text"):
        load_document(path, "pdf")


def test_corrupt_pdf_is_rejected(tmp_path: Path):
    path = tmp_path / "broken.pdf"
    path.write_bytes(b"%PDF-1.7\nthis is not really a pdf file at all")
    with pytest.raises(DocumentParseError):
        load_document(path, "pdf")


def test_corrupt_docx_is_rejected(tmp_path: Path):
    path = tmp_path / "broken.docx"
    path.write_bytes(b"PK\x03\x04 definitely not a word document")
    with pytest.raises(DocumentParseError):
        load_document(path, "docx")


def test_empty_text_file_is_rejected(tmp_path: Path):
    path = tmp_path / "empty.txt"
    path.write_text("   \n\n", encoding="utf-8")
    with pytest.raises(DocumentParseError):
        load_document(path, "txt")


def test_unknown_type_is_rejected(tmp_path: Path):
    path = tmp_path / "data.xlsx"
    path.write_bytes(b"x")
    with pytest.raises(UnsupportedFileTypeError):
        load_document(path, "xlsx")


@pytest.mark.parametrize("name", ["hr_policy.pdf", "recruitment_process.docx", "company_overview.txt", "employee_handbook.md", "technical_documentation.md"])
def test_every_sample_document_can_be_loaded(name: str):
    path = SAMPLE_DIR / name
    parsed = load_document(path, path.suffix.lstrip("."))
    assert parsed.char_count > 1500
