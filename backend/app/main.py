"""FastAPI application factory for OpenRAG."""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from app.api import chat, workspaces
from app.api.deps import AppContext
from app.config import Settings
from app.db.store import SQLiteStore
from app.providers import EmbeddingProvider, LLMProvider, build_embedder, build_llm
from app.schemas import HealthOut


def _mount_spa_fallback(app: FastAPI, dist_dir: Path) -> None:
    if not dist_dir.is_dir():
        return
    dist_root = dist_dir.resolve()
    index_html = dist_root / "index.html"
    if not index_html.is_file():
        return

    @app.get("/{full_path:path}", include_in_schema=False)
    def serve_spa(full_path: str) -> FileResponse:
        if full_path.startswith("api/") or full_path == "api":
            raise HTTPException(status_code=404, detail="Not found")
        candidate = (dist_root / full_path).resolve()
        if (
            full_path
            and os.path.commonpath([str(dist_root), str(candidate)]) == str(dist_root)
            and candidate.is_file()
        ):
            return FileResponse(candidate)
        return FileResponse(index_html)


def create_app(
    settings: Settings | None = None,
    llm: LLMProvider | None = None,
    embedder: EmbeddingProvider | None = None,
) -> FastAPI:
    """Construct and wire the FastAPI app."""
    cfg = settings or Settings.from_env()
    store = SQLiteStore(cfg.db_path or cfg.data_dir / "open_rag.db")
    llm = llm or build_llm(cfg)
    embedder = embedder or build_embedder(cfg)

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        try:
            yield
        finally:
            application.state.ctx.store.close()

    application = FastAPI(
        title="OpenRAG API",
        version="0.1.0",
        lifespan=lifespan,
    )
    application.state.ctx = AppContext(
        settings=cfg,
        store=store,
        llm=llm,
        embedder=embedder,
    )

    if cfg.cors_origins:
        application.add_middleware(
            CORSMiddleware,
            allow_origins=cfg.cors_origins,
            allow_credentials=False,
            allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
            allow_headers=["Authorization", "Content-Type", "X-API-Key"],
        )

    @application.middleware("http")
    async def add_security_headers(request: Request, call_next) -> Response:
        response: Response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        return response

    @application.get("/api/health", response_model=HealthOut, tags=["system"])
    def health() -> HealthOut:
        return HealthOut(
            status="ok",
            llm_provider=cfg.llm_provider,
            llm_model=cfg.active_llm_model,
            embedding_provider=cfg.embedding_provider,
            embedding_model=cfg.active_embed_model,
            auth_required=bool(cfg.app_api_key),
        )

    application.include_router(workspaces.router)
    application.include_router(chat.router)
    _mount_spa_fallback(application, cfg.frontend_dist)
    return application


app = create_app()
