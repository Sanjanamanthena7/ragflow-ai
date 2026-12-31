"""Create the PDF and DOCX sample documents from the Markdown sources.

The five sample documents describe a *fictional* company, Lumina Dynamics. Three are plain
text files that are committed as they are. The other two are generated here so that the
demo covers every supported file type:

* ``sample_documents/hr_policy.pdf``            (multi-page PDF, made with PyMuPDF)
* ``sample_documents/recruitment_process.docx`` (Word file with headings and a table, made with python-docx)

Run from the project root:   python scripts/generate_sample_documents.py
"""

from __future__ import annotations

import re
from pathlib import Path

import pymupdf
from docx import Document

ROOT = Path(__file__).resolve().parent.parent
SOURCES = ROOT / "scripts" / "sample_sources"
OUTPUT = ROOT / "sample_documents"

PAGE_WIDTH, PAGE_HEIGHT = 595, 842  # A4 in points
MARGIN = 56


def _strip_inline(text: str) -> str:
    return text.replace("**", "").replace("`", "")


def _parse_markdown(text: str) -> list[tuple[str, object]]:
    """Very small Markdown reader: headings, paragraphs and pipe tables."""
    blocks: list[tuple[str, object]] = []
    paragraph: list[str] = []
    table: list[list[str]] = []

    def flush_paragraph() -> None:
        if paragraph:
            blocks.append(("p", " ".join(paragraph)))
            paragraph.clear()

    def flush_table() -> None:
        if table:
            blocks.append(("table", list(table)))
            table.clear()

    for raw in text.splitlines():
        line = raw.rstrip()
        if line.startswith("|"):
            flush_paragraph()
            cells = [c.strip() for c in line.strip("|").split("|")]
            if not all(re.fullmatch(r":?-{2,}:?", c) for c in cells):
                table.append(cells)
            continue
        flush_table()
        heading = re.match(r"^(#{1,3})\s+(.*)", line)
        if heading:
            flush_paragraph()
            blocks.append((f"h{len(heading.group(1))}", heading.group(2)))
        elif not line.strip():
            flush_paragraph()
        else:
            paragraph.append(line.strip())
    flush_paragraph()
    flush_table()
    return blocks


# ---------------------------------------------------------------------------- PDF
def build_pdf(source: Path, target: Path) -> int:
    """Render the Markdown source as a clean multi-page PDF. Returns the page count."""
    blocks = _parse_markdown(source.read_text(encoding="utf-8"))
    doc = pymupdf.open()
    state = {"page": None, "y": 0.0}

    def new_page() -> None:
        page = doc.new_page(width=PAGE_WIDTH, height=PAGE_HEIGHT)
        footer = f"Lumina Dynamics HR Policy Manual (synthetic demo document) - page {len(doc)}"
        page.insert_text((MARGIN, PAGE_HEIGHT - 28), footer, fontsize=8, fontname="helv", color=(0.45, 0.45, 0.45))
        state["page"], state["y"] = page, MARGIN

    def write(text: str, size: float, font: str, space_after: float, color=(0, 0, 0)) -> None:
        text = _strip_inline(text)
        line_height = size * 1.35
        rect_width = PAGE_WIDTH - 2 * MARGIN
        # Use a throwaway page to measure the wrapped height, then place the text on the real page.
        needed = _measure(text, size, font, rect_width, line_height)
        if state["y"] + needed > PAGE_HEIGHT - 56:
            new_page()
        rect = pymupdf.Rect(MARGIN, state["y"], MARGIN + rect_width, state["y"] + needed + 4)
        state["page"].insert_textbox(rect, text, fontsize=size, fontname=font, color=color, lineheight=1.35)
        state["y"] += needed + space_after

    new_page()
    for kind, content in blocks:
        if kind == "h1":
            write(str(content), 17, "hebo", 8, (0.05, 0.25, 0.45))
        elif kind == "h2":
            write(str(content), 13, "hebo", 6, (0.1, 0.1, 0.1))
        elif kind == "h3":
            write(str(content), 11, "hebo", 4)
        elif kind == "p":
            write(str(content), 10, "helv", 7)
        elif kind == "table":
            for row in content:  # type: ignore[union-attr]
                write("   |   ".join(row), 9.5, "helv", 3)
    doc.save(target)
    pages = len(doc)
    doc.close()
    return pages


def _measure(text: str, size: float, font: str, width: float, line_height: float) -> float:
    """Height needed to draw ``text`` wrapped to ``width`` points."""
    lines = 0
    for paragraph in text.split("\n"):
        current = ""
        count = 1
        for word in paragraph.split(" "):
            candidate = f"{current} {word}".strip()
            if pymupdf.get_text_length(candidate, fontname=font, fontsize=size) > width and current:
                count += 1
                current = word
            else:
                current = candidate
        lines += count
    return lines * line_height


# --------------------------------------------------------------------------- DOCX
def build_docx(source: Path, target: Path) -> None:
    """Render the Markdown source as a Word document with real heading styles and a table."""
    document = Document()
    document.core_properties.title = "Lumina Dynamics Recruitment Process Guide"
    document.core_properties.author = "RAGFlow AI sample data"
    for kind, content in _parse_markdown(source.read_text(encoding="utf-8")):
        if kind in ("h1", "h2", "h3"):
            document.add_heading(_strip_inline(str(content)), level=int(kind[1]))
        elif kind == "p":
            document.add_paragraph(_strip_inline(str(content)))
        elif kind == "table":
            rows: list[list[str]] = content  # type: ignore[assignment]
            table = document.add_table(rows=len(rows), cols=len(rows[0]))
            table.style = "Light Grid Accent 1"
            for r, row in enumerate(rows):
                for c, cell in enumerate(row):
                    table.cell(r, c).text = _strip_inline(cell)
            document.add_paragraph()
    document.save(target)


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    pages = build_pdf(SOURCES / "hr_policy.md", OUTPUT / "hr_policy.pdf")
    print(f"Created {OUTPUT / 'hr_policy.pdf'} ({pages} pages)")
    build_docx(SOURCES / "recruitment_process.md", OUTPUT / "recruitment_process.docx")
    print(f"Created {OUTPUT / 'recruitment_process.docx'}")


if __name__ == "__main__":
    main()
