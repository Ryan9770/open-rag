"""Tests for document parsers and boundary-aware chunker."""

from __future__ import annotations

import io

import pytest
from docx import Document as DocxDocument
from reportlab.pdfgen import canvas

from app.ingestion.chunker import chunk_sections
from app.ingestion.parsers import ParsedSection, parse_document


def _make_pdf_bytes(pages: list[str]) -> bytes:
    buf = io.BytesIO()
    c = canvas.Canvas(buf)
    for text in pages:
        c.drawString(72, 720, text)
        c.showPage()
    c.save()
    return buf.getvalue()


def _make_docx_bytes() -> bytes:
    doc = DocxDocument()
    doc.add_heading("Architecture", level=1)
    doc.add_paragraph("SQLite stores normalized vectors and FTS5 rows.")
    doc.add_heading("Deployment", level=2)
    table = doc.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "Mode"
    table.cell(0, 1).text = "Port"
    table.cell(1, 0).text = "API"
    table.cell(1, 1).text = "8000"
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def test_parse_pdf_preserves_page_numbers():
    raw = _make_pdf_bytes(["First page content", "Second page content"])
    sections = parse_document("guide.pdf", raw)
    assert len(sections) == 2
    assert sections[0].page == 1
    assert "First page" in sections[0].text
    assert sections[1].page == 2
    assert "Second page" in sections[1].text


def test_parse_docx_tracks_headings_and_tables():
    raw = _make_docx_bytes()
    sections = parse_document("spec.docx", raw)
    assert len(sections) == 2
    assert sections[0].section == "Architecture"
    assert "SQLite stores normalized vectors" in sections[0].text
    assert sections[1].section == "Architecture > Deployment"
    assert "Mode | Port" in sections[1].text
    assert "API | 8000" in sections[1].text


def test_parse_markdown_tracks_heading_hierarchy():
    md = "# Intro\nOverview line.\n\n## Setup\nInstall deps.\n".encode("utf-8")
    sections = parse_document("README.md", md)
    assert len(sections) == 2
    assert sections[0].section == "Intro"
    assert sections[1].section == "Intro > Setup"


def test_parse_txt_and_csv_support_korean():
    txt = "한국어 문서 본문입니다.\n두 번째 문장입니다.".encode("utf-8")
    t_secs = parse_document("notes.txt", txt)
    assert len(t_secs) == 1
    assert "한국어 문서" in t_secs[0].text

    csv_raw = "service,port\nopenrag,8000\nvite,5173\n".encode("utf-8")
    c_secs = parse_document("ports.csv", csv_raw)
    assert len(c_secs) == 1
    assert "service: openrag; port: 8000" in c_secs[0].text


def test_parse_unsupported_extension_raises():
    with pytest.raises(ValueError, match="Unsupported"):
        parse_document("archive.zip", b"PK\x03\x04")


def test_chunk_sections_respects_size_and_overlap():
    text = ("Alpha sentence one. " * 20).strip()
    chunks = chunk_sections(
        [ParsedSection(text=text, section="SecA", page=3)],
        chunk_size=120,
        chunk_overlap=30,
    )
    assert len(chunks) >= 3
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
    assert all(c.section == "SecA" and c.page == 3 for c in chunks)
    assert all(len(c.content) <= 120 for c in chunks)
