"""Document validation, parsing, chunking, embedding, and atomic indexing."""

from __future__ import annotations

import hashlib
import logging
import ntpath
import posixpath
from pathlib import Path

from fastapi import HTTPException

from app.config import Settings
from app.db.store import SQLiteStore
from app.ingestion.chunker import chunk_sections
from app.ingestion.parsers import ALLOWED_EXTENSIONS, parse_document
from app.providers import EmbeddingProvider
from app.providers.gemini import is_rate_limit_error
from app.schemas import DocumentOut

logger = logging.getLogger(__name__)


def format_embedding_text(filename: str, section: str, content: str) -> str:
    """Attach document title and section breadcrumb to embedding input (not stored content)."""
    header = f"{filename} · {section}" if section else filename
    return f"[{header}]\n{content}"


def embedding_http_error(exc: Exception) -> HTTPException:
    """Convert upstream embedding exceptions into user-friendly HTTP errors."""
    if is_rate_limit_error(exc):
        return HTTPException(
            status_code=429,
            detail=(
                "Embedding provider rate limit exceeded. Wait briefly and retry, "
                "or set EMBEDDING_PROVIDER=demo for unlimited local indexing."
            ),
        )
    logger.exception("Embedding provider request failed")
    return HTTPException(
        status_code=502,
        detail="Embedding provider request failed. Verify your provider configuration and API key.",
    )


def sanitize_filename(raw_name: str | None) -> str:
    """Return a clean single-segment filename or raise HTTP 400."""
    if not raw_name or "\x00" in raw_name:
        raise HTTPException(status_code=400, detail="Invalid filename.")

    base = ntpath.basename(posixpath.basename(raw_name)).strip()
    if not base or base in {".", ".."} or base.startswith("."):
        raise HTTPException(status_code=400, detail="Hidden or relative filenames are not allowed.")

    ext = Path(base).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        allowed = ", ".join(sorted(ALLOWED_EXTENSIONS))
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file extension {ext!r}. Allowed: {allowed}",
        )
    return base


async def ingest_document(
    store: SQLiteStore,
    embedder: EmbeddingProvider,
    settings: Settings,
    workspace_id: str,
    raw_filename: str | None,
    content_type: str,
    raw_bytes: bytes,
) -> DocumentOut:
    """Parse, chunk, embed, and store an uploaded document inside `workspace_id`."""
    if store.get_workspace(workspace_id) is None:
        raise HTTPException(status_code=404, detail="Workspace not found.")

    filename = sanitize_filename(raw_filename)
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    digest = hashlib.sha256(raw_bytes).hexdigest()
    if store.has_document_hash(workspace_id, digest):
        raise HTTPException(
            status_code=409,
            detail="An identical document already exists in this workspace.",
        )

    try:
        sections = parse_document(filename, raw_bytes)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to parse document: {exc}") from exc

    chunks = chunk_sections(
        sections,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )
    if not chunks:
        raise HTTPException(status_code=400, detail="No extractable text found in document.")

    try:
        embed_inputs = [format_embedding_text(filename, c.section, c.content) for c in chunks]
        vectors = await embedder.embed_texts(embed_inputs)
    except Exception as exc:
        raise embedding_http_error(exc) from exc
    if len(vectors) != len(chunks):
        raise HTTPException(status_code=502, detail="Embedding provider returned mismatched vector count.")

    payload = [
        {
            "chunk_index": c.chunk_index,
            "content": c.content,
            "section": c.section,
            "page": c.page,
            "embedding": vectors[idx],
        }
        for idx, c in enumerate(chunks)
    ]

    record = store.add_document_with_chunks(
        workspace_id=workspace_id,
        filename=filename,
        content_type=content_type or "application/octet-stream",
        size_bytes=len(raw_bytes),
        sha256=digest,
        chunks=payload,
    )
    return DocumentOut(**record)
