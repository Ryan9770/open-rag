"""Pydantic request and response schemas."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

SearchMode = Literal["hybrid", "vector", "keyword"]


class HealthOut(BaseModel):
    status: str
    llm_provider: str
    llm_model: str
    embedding_provider: str
    embedding_model: str
    auth_required: bool


class WorkspaceCreate(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    description: str = Field(default="", max_length=500)
    system_prompt: str = Field(default="", max_length=4000)


class WorkspaceUpdate(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=120)
    description: str | None = Field(default=None, max_length=500)
    system_prompt: str | None = Field(default=None, max_length=4000)


class WorkspaceOut(BaseModel):
    id: str
    name: str
    description: str
    system_prompt: str
    document_count: int
    chunk_count: int
    created_at: str
    updated_at: str


class DocumentOut(BaseModel):
    id: str
    workspace_id: str
    filename: str
    content_type: str
    size_bytes: int
    sha256: str
    chunk_count: int
    created_at: str


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    mode: SearchMode = "hybrid"
    top_k: int = Field(default=6, ge=1, le=30)
    document_ids: list[str] | None = None


class SearchHitOut(BaseModel):
    chunk_id: str
    document_id: str
    filename: str
    section: str
    page: int | None
    content: str
    rrf_score: float
    vector_score: float | None
    lexical_score: float | None


class SearchResponse(BaseModel):
    query: str
    mode: SearchMode
    hits: list[SearchHitOut]


class ThreadCreate(BaseModel):
    title: str = Field(default="New conversation", min_length=1, max_length=160)


class ThreadOut(BaseModel):
    id: str
    workspace_id: str
    title: str
    created_at: str
    updated_at: str


class CitationOut(BaseModel):
    index: int
    chunk_id: str
    document_id: str
    filename: str
    section: str
    page: int | None
    excerpt: str
    rrf_score: float
    vector_score: float | None
    lexical_score: float | None


class MessageOut(BaseModel):
    id: str
    thread_id: str
    role: Literal["user", "assistant"]
    content: str
    citations: list[CitationOut] = Field(default_factory=list)
    created_at: str


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=8000)
    mode: SearchMode = "hybrid"
    top_k: int = Field(default=6, ge=1, le=20)
    document_ids: list[str] | None = None


class ChunkDetailOut(BaseModel):
    chunk_id: str
    workspace_id: str
    document_id: str
    filename: str
    chunk_index: int
    section: str
    page: int | None
    content: str


class ReindexOut(BaseModel):
    workspace_id: str
    documents_reindexed: int
    chunks_reindexed: int
    embedding_dim: int
