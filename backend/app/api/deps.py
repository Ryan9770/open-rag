"""Shared FastAPI dependencies and optional API key guard."""

from __future__ import annotations

import hmac
from dataclasses import dataclass

from fastapi import Header, HTTPException, Request

from app.config import Settings
from app.db.store import SQLiteStore
from app.providers import EmbeddingProvider, LLMProvider


@dataclass(slots=True)
class AppContext:
    settings: Settings
    store: SQLiteStore
    llm: LLMProvider
    embedder: EmbeddingProvider


def get_ctx(request: Request) -> AppContext:
    return request.app.state.ctx


def require_api_key(
    request: Request,
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None),
) -> None:
    """Enforce `APP_API_KEY` when configured; no-op in open local mode."""
    ctx: AppContext = request.app.state.ctx
    expected = ctx.settings.app_api_key
    if not expected:
        return

    token = ""
    if x_api_key:
        token = x_api_key.strip()
    elif authorization and authorization.lower().startswith("bearer "):
        token = authorization[7:].strip()

    if not token or not hmac.compare_digest(token.encode("utf-8"), expected.encode("utf-8")):
        raise HTTPException(
            status_code=401,
            detail="Invalid or missing API key.",
            headers={"WWW-Authenticate": "Bearer"},
        )
