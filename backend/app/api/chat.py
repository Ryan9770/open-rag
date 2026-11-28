"""Conversation thread, SSE streaming chat, and chunk inspection routes."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse

from app.api.deps import AppContext, get_ctx, require_api_key
from app.schemas import ChatRequest, ChunkDetailOut, MessageOut, ThreadCreate, ThreadOut
from app.services.chat import stream_rag_turn

router = APIRouter(
    prefix="/api",
    tags=["chat"],
    dependencies=[Depends(require_api_key)],
)


@router.get("/workspaces/{workspace_id}/threads", response_model=list[ThreadOut])
def list_threads(workspace_id: str, ctx: AppContext = Depends(get_ctx)) -> list[ThreadOut]:
    if ctx.store.get_workspace(workspace_id) is None:
        raise HTTPException(status_code=404, detail="Workspace not found.")
    return [ThreadOut(**row) for row in ctx.store.list_threads(workspace_id)]


@router.post("/workspaces/{workspace_id}/threads", response_model=ThreadOut, status_code=201)
def create_thread(
    workspace_id: str,
    body: ThreadCreate | None = None,
    ctx: AppContext = Depends(get_ctx),
) -> ThreadOut:
    if ctx.store.get_workspace(workspace_id) is None:
        raise HTTPException(status_code=404, detail="Workspace not found.")
    title = body.title.strip() if body else "New conversation"
    row = ctx.store.create_thread(workspace_id=workspace_id, title=title)
    return ThreadOut(**row)


@router.delete("/threads/{thread_id}", status_code=204)
def delete_thread(thread_id: str, ctx: AppContext = Depends(get_ctx)) -> None:
    if not ctx.store.delete_thread(thread_id):
        raise HTTPException(status_code=404, detail="Thread not found.")


@router.get("/threads/{thread_id}/messages", response_model=list[MessageOut])
def list_messages(thread_id: str, ctx: AppContext = Depends(get_ctx)) -> list[MessageOut]:
    if ctx.store.get_thread(thread_id) is None:
        raise HTTPException(status_code=404, detail="Thread not found.")
    return [MessageOut(**row) for row in ctx.store.list_messages(thread_id)]


@router.post("/threads/{thread_id}/chat")
async def chat_stream(
    thread_id: str,
    body: ChatRequest,
    ctx: AppContext = Depends(get_ctx),
) -> StreamingResponse:
    thread = ctx.store.get_thread(thread_id)
    if thread is None:
        raise HTTPException(status_code=404, detail="Thread not found.")
    workspace = ctx.store.get_workspace(thread["workspace_id"])
    if workspace is None:
        raise HTTPException(status_code=404, detail="Workspace not found.")

    generator = stream_rag_turn(
        store=ctx.store,
        llm=ctx.llm,
        embedder=ctx.embedder,
        settings=ctx.settings,
        workspace=workspace,
        thread=thread,
        req=body,
    )
    return StreamingResponse(
        generator,
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@router.get("/chunks/{chunk_id}", response_model=ChunkDetailOut)
def get_chunk_detail(chunk_id: str, ctx: AppContext = Depends(get_ctx)) -> ChunkDetailOut:
    row = ctx.store.get_chunk(chunk_id)
    if row is None:
        raise HTTPException(status_code=404, detail="Chunk not found.")
    return ChunkDetailOut(**row)
