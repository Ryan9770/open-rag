"""Format-specific parsers turning uploaded bytes into normalized text sections."""

from __future__ import annotations

import csv
import io
import re
from dataclasses import dataclass
from pathlib import Path

from docx import Document as DocxDocument
from pypdf import PdfReader

ALLOWED_EXTENSIONS: frozenset[str] = frozenset({".pdf", ".docx", ".md", ".txt", ".csv"})

_MD_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")


@dataclass(slots=True)
class ParsedSection:
    text: str
    section: str = ""
    page: int | None = None


def _decode_text(raw: bytes) -> str:
    for enc in ("utf-8-sig", "utf-8", "cp949"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def parse_pdf(raw: bytes) -> list[ParsedSection]:
    reader = PdfReader(io.BytesIO(raw))
    sections: list[ParsedSection] = []
    for idx, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            sections.append(ParsedSection(text=text, section=f"Page {idx}", page=idx))
    return sections


def _iter_docx_blocks(doc: DocxDocument):
    """Yield paragraphs and tables in document body order."""
    from docx.oxml.table import CT_Tbl
    from docx.oxml.text.paragraph import CT_P
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    body = doc.element.body
    for child in body.iterchildren():
        if isinstance(child, CT_P):
            yield Paragraph(child, doc)
        elif isinstance(child, CT_Tbl):
            yield Table(child, doc)


def parse_docx(raw: bytes) -> list[ParsedSection]:
    doc = DocxDocument(io.BytesIO(raw))
    sections: list[ParsedSection] = []
    heading_stack: dict[int, str] = {}
    current_lines: list[str] = []
    current_section = ""

    def flush() -> None:
        nonlocal current_lines
        body = "\n".join(line for line in current_lines if line.strip()).strip()
        if body:
            sections.append(ParsedSection(text=body, section=current_section))
        current_lines = []

    for block in _iter_docx_blocks(doc):
        if not hasattr(block, "rows"):  # Paragraph
            text = block.text.strip()
            if not text:
                continue
            style_name = (block.style.name or "") if block.style else ""
            if style_name.startswith("Heading"):
                flush()
                parts = style_name.split()
                level = int(parts[-1]) if parts and parts[-1].isdigit() else 1
                heading_stack = {k: v for k, v in heading_stack.items() if k < level}
                heading_stack[level] = text
                current_section = " > ".join(heading_stack[k] for k in sorted(heading_stack))
                current_lines.append(text)
            else:
                current_lines.append(text)
        else:  # Table
            rows_text: list[str] = []
            for row in block.rows:
                cells = [re.sub(r"\s+", " ", cell.text).strip() for cell in row.cells]
                if any(cells):
                    rows_text.append(" | ".join(cells))
            if rows_text:
                current_lines.append("\n".join(rows_text))

    flush()
    return sections


def parse_markdown(raw: bytes) -> list[ParsedSection]:
    text = _decode_text(raw)
    sections: list[ParsedSection] = []
    stack: dict[int, str] = {}
    current_lines: list[str] = []
    current_section = ""

    def flush() -> None:
        nonlocal current_lines
        body = "\n".join(current_lines).strip()
        if body:
            sections.append(ParsedSection(text=body, section=current_section))
        current_lines = []

    for line in text.splitlines():
        match = _MD_HEADING_RE.match(line)
        if match:
            flush()
            level = len(match.group(1))
            title = match.group(2).strip()
            stack = {k: v for k, v in stack.items() if k < level}
            stack[level] = title
            current_section = " > ".join(stack[k] for k in sorted(stack))
            current_lines.append(line)
        else:
            current_lines.append(line)

    flush()
    return sections


def parse_text(raw: bytes) -> list[ParsedSection]:
    text = _decode_text(raw).strip()
    return [ParsedSection(text=text)] if text else []


def parse_csv(raw: bytes, rows_per_section: int = 25) -> list[ParsedSection]:
    text = _decode_text(raw)
    reader = csv.reader(io.StringIO(text))
    rows = [r for r in reader if any(cell.strip() for cell in r)]
    if not rows:
        return []

    headers = [h.strip() or f"col_{i + 1}" for i, h in enumerate(rows[0])]
    data_rows = rows[1:] if len(rows) > 1 else rows
    sections: list[ParsedSection] = []

    for start in range(0, len(data_rows), rows_per_section):
        batch = data_rows[start : start + rows_per_section]
        lines = []
        for offset, row in enumerate(batch, start=start + 1):
            pairs = [
                f"{headers[i] if i < len(headers) else f'col_{i + 1}'}: {val.strip()}"
                for i, val in enumerate(row)
                if val.strip()
            ]
            if pairs:
                lines.append(f"Row {offset}: " + "; ".join(pairs))
        if lines:
            end = start + len(batch)
            sections.append(
                ParsedSection(text="\n".join(lines), section=f"Rows {start + 1}-{end}")
            )
    return sections


def parse_document(filename: str, raw: bytes) -> list[ParsedSection]:
    """Parse raw bytes according to validated filename extension."""
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise ValueError(f"Unsupported file extension: {ext!r}")
    if ext == ".pdf":
        return parse_pdf(raw)
    if ext == ".docx":
        return parse_docx(raw)
    if ext == ".md":
        return parse_markdown(raw)
    if ext == ".txt":
        return parse_text(raw)
    return parse_csv(raw)
