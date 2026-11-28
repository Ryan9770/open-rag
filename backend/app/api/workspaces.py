"""Workspace, document upload, and hybrid search endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile

from app.api.deps import AppContext, get_ctx, require_api_key
from app.providers import embed_query_text
from app.schemas import (
    DocumentOut,
    ReindexOut,
    SearchHitOut,
    SearchRequest,
    SearchResponse,
    WorkspaceCreate,
    WorkspaceOut,
    WorkspaceUpdate,
)
from app.services.indexing import embedding_http_error, format_embedding_text, ingest_document

router = APIRouter(
    prefix="/api/workspaces",
    tags=["workspaces"],
    dependencies=[Depends(require_api_key)],
)


@router.get("", response_model=list[WorkspaceOut])
def list_workspaces(ctx: AppContext = Depends(get_ctx)) -> list[WorkspaceOut]:
    return [WorkspaceOut(**row) for row in ctx.store.list_workspaces()]


@router.post("", response_model=WorkspaceOut, status_code=201)
def create_workspace(
    body: WorkspaceCreate, ctx: AppContext = Depends(get_ctx)
) -> WorkspaceOut:
    row = ctx.store.create_workspace(
        name=body.name.strip(),
        description=body.description.strip(),
        system_prompt=body.system_prompt.strip(),
    )
    return WorkspaceOut(**row)


@router.patch("/{workspace_id}", response_model=WorkspaceOut)
def update_workspace(
    workspace_id: str,
    body: WorkspaceUpdate,
    ctx: AppContext = Depends(get_ctx),
) -> WorkspaceOut:
    updated = ctx.store.update_workspace(
        workspace_id,
        name=body.name.strip() if body.name is not None else None,
        description=body.description.strip() if body.description is not None else None,
        system_prompt=body.system_prompt.strip() if body.system_prompt is not None else None,
    )
    if updated is None:
        raise HTTPException(status_code=404, detail="Workspace not found.")
    return WorkspaceOut(**updated)


@router.delete("/{workspace_id}", status_code=204)
def delete_workspace(workspace_id: str, ctx: AppContext = Depends(get_ctx)) -> None:
    if not ctx.store.delete_workspace(workspace_id):
        raise HTTPException(status_code=404, detail="Workspace not found.")


@router.get("/{workspace_id}/documents", response_model=list[DocumentOut])
def list_documents(workspace_id: str, ctx: AppContext = Depends(get_ctx)) -> list[DocumentOut]:
    if ctx.store.get_workspace(workspace_id) is None:
        raise HTTPException(status_code=404, detail="Workspace not found.")
    return [DocumentOut(**row) for row in ctx.store.list_documents(workspace_id)]


@router.post("/{workspace_id}/documents", response_model=DocumentOut, status_code=201)
async def upload_document(
    workspace_id: str,
    file: UploadFile = File(...),
    ctx: AppContext = Depends(get_ctx),
) -> DocumentOut:
    if ctx.store.get_workspace(workspace_id) is None:
        raise HTTPException(status_code=404, detail="Workspace not found.")

    limit = ctx.settings.max_upload_bytes
    buf = bytearray()
    while True:
        chunk = await file.read(65536)
        if not chunk:
            break
        buf.extend(chunk)
        if len(buf) > limit:
            raise HTTPException(
                status_code=413,
                detail=f"File exceeds maximum allowed size ({limit} bytes).",
            )

    return await ingest_document(
        store=ctx.store,
        embedder=ctx.embedder,
        settings=ctx.settings,
        workspace_id=workspace_id,
        raw_filename=file.filename,
        content_type=file.content_type or "application/octet-stream",
        raw_bytes=bytes(buf),
    )


@router.delete("/{workspace_id}/documents/{document_id}", status_code=204)
def delete_document(
    workspace_id: str,
    document_id: str,
    ctx: AppContext = Depends(get_ctx),
) -> None:
    if not ctx.store.delete_document(workspace_id, document_id):
        raise HTTPException(status_code=404, detail="Document not found.")


@router.post("/{workspace_id}/search", response_model=SearchResponse)
async def search_workspace(
    workspace_id: str,
    body: SearchRequest,
    ctx: AppContext = Depends(get_ctx),
) -> SearchResponse:
    if ctx.store.get_workspace(workspace_id) is None:
        raise HTTPException(status_code=404, detail="Workspace not found.")

    query_vector: list[float] | None = None
    if body.mode in ("hybrid", "vector"):
        try:
            query_vector = await embed_query_text(ctx.embedder, body.query)
        except Exception as exc:
            raise embedding_http_error(exc) from exc

    hits = ctx.store.search(
        workspace_id=workspace_id,
        query=body.query,
        query_vector=query_vector,
        mode=body.mode,
        top_k=body.top_k,
        rrf_k=ctx.settings.rrf_k,
        min_vector_score=ctx.settings.min_vector_score,
        document_ids=body.document_ids,
    )
    return SearchResponse(
        query=body.query,
        mode=body.mode,
        hits=[
            SearchHitOut(
                chunk_id=h.chunk_id,
                document_id=h.document_id,
                filename=h.filename,
                section=h.section,
                page=h.page,
                content=h.content,
                rrf_score=round(h.rrf_score, 6),
                vector_score=round(h.vector_score, 4) if h.vector_score is not None else None,
                lexical_score=round(h.lexical_score, 4) if h.lexical_score is not None else None,
            )
            for h in hits
        ],
    )


@router.post("/{workspace_id}/reindex", response_model=ReindexOut)
async def reindex_workspace(
    workspace_id: str,
    ctx: AppContext = Depends(get_ctx),
) -> ReindexOut:
    if ctx.store.get_workspace(workspace_id) is None:
        raise HTTPException(status_code=404, detail="Workspace not found.")

    chunks = ctx.store.list_workspace_chunks(workspace_id)
    if not chunks:
        return ReindexOut(
            workspace_id=workspace_id,
            documents_reindexed=0,
            chunks_reindexed=0,
            embedding_dim=0,
        )

    try:
        embed_inputs = [
            format_embedding_text(c["filename"], c["section"], c["content"]) for c in chunks
        ]
        vectors = await ctx.embedder.embed_texts(embed_inputs)
    except Exception as exc:
        raise embedding_http_error(exc) from exc

    if len(vectors) != len(chunks):
        raise HTTPException(status_code=502, detail="Embedding provider returned mismatched vector count.")

    mapping = {c["id"]: vectors[i] for i, c in enumerate(chunks)}
    updated = ctx.store.replace_workspace_embeddings(workspace_id, mapping)
    doc_count = len({c["document_id"] for c in chunks})
    dim = len(vectors[0]) if vectors else 0
    return ReindexOut(
        workspace_id=workspace_id,
        documents_reindexed=doc_count,
        chunks_reindexed=updated,
        embedding_dim=dim,
    )
