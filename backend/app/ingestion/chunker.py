"""Boundary-aware text chunker for parsed document sections."""

from __future__ import annotations

from dataclasses import dataclass

from app.ingestion.parsers import ParsedSection

_SEPARATORS = ("\n\n", "\n", "다. ", ". ", "? ", "! ", " ")


@dataclass(slots=True)
class TextChunk:
    chunk_index: int
    content: str
    section: str
    page: int | None


def _split_text(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    clean = text.strip()
    if not clean:
        return []
    if len(clean) <= chunk_size:
        return [clean]

    pieces: list[str] = []
    start = 0
    total = len(clean)
    step_floor = max(chunk_size // 3, 1)

    while start < total:
        end = min(start + chunk_size, total)
        if end < total:
            split_at = -1
            window_start = start + step_floor
            for sep in _SEPARATORS:
                pos = clean.rfind(sep, window_start, end)
                if pos != -1:
                    split_at = pos + len(sep)
                    break
            if split_at > start:
                end = split_at

        piece = clean[start:end].strip()
        if piece:
            pieces.append(piece)

        if end >= total:
            break
        next_start = max(end - chunk_overlap, start + 1)
        start = next_start

    return pieces


def chunk_sections(
    sections: list[ParsedSection],
    chunk_size: int = 900,
    chunk_overlap: int = 150,
) -> list[TextChunk]:
    """Chunk parsed sections while preserving section and page metadata."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be in [0, chunk_size)")

    chunks: list[TextChunk] = []
    idx = 0
    for sec in sections:
        for piece in _split_text(sec.text, chunk_size=chunk_size, chunk_overlap=chunk_overlap):
            chunks.append(
                TextChunk(
                    chunk_index=idx,
                    content=piece,
                    section=sec.section,
                    page=sec.page,
                )
            )
            idx += 1
    return chunks
