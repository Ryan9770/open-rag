"""End-to-end ASGI integration tests for OpenRAG FastAPI endpoints."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
from httpx import ASGITransport

from app.config import Settings
from app.main import create_app


def _make_client(tmp_path: Path, app_api_key: str = "", max_upload_bytes: int = 1024 * 1024):
    settings = Settings(
        llm_provider="demo",
        embedding_provider="demo",
        data_dir=tmp_path,
        db_path=tmp_path / "test.db",
        max_upload_bytes=max_upload_bytes,
        app_api_key=app_api_key,
        frontend_dist=tmp_path / "missing_dist",
    )
    app = create_app(settings=settings)
    transport = ASGITransport(app=app)
    return app, httpx.AsyncClient(transport=transport, base_url="http://testserver")


async def test_full_workspace_upload_search_and_sse_chat(tmp_path: Path):
    _, client = _make_client(tmp_path)
    async with client:
        # 1. Health & security headers
        h = await client.get("/api/health")
        assert h.status_code == 200
        assert h.json()["llm_provider"] == "demo"
        assert h.headers["x-content-type-options"] == "nosniff"
        assert h.headers["x-frame-options"] == "DENY"

        # 2. Create workspace
        ws_resp = await client.post(
            "/api/workspaces",
            json={"name": "Product Docs", "description": "Architecture & guides"},
        )
        assert ws_resp.status_code == 201
        ws = ws_resp.json()
        ws_id = ws["id"]

        # 3. Upload document
        md_content = (
            "# Overview\n"
            "OpenRAG stores chunks in SQLite with FTS5 BM25 indexing and float32 cosine vectors.\n\n"
            "# Security\n"
            "API key enforcement uses constant-time comparison.\n"
        ).encode("utf-8")
        up = await client.post(
            f"/api/workspaces/{ws_id}/documents",
            files={"file": ("../docs/overview.md", md_content, "text/markdown")},
        )
        assert up.status_code == 201
        doc = up.json()
        assert doc["filename"] == "overview.md"
        assert doc["chunk_count"] >= 2

        # Duplicate SHA-256 -> 409
        dup = await client.post(
            f"/api/workspaces/{ws_id}/documents",
            files={"file": ("copy.md", md_content, "text/markdown")},
        )
        assert dup.status_code == 409

        # 4. Direct hybrid search
        sr = await client.post(
            f"/api/workspaces/{ws_id}/search",
            json={"query": "FTS5 BM25 SQLite", "mode": "hybrid", "top_k": 3},
        )
        assert sr.status_code == 200
        hits = sr.json()["hits"]
        assert len(hits) >= 1
        assert hits[0]["filename"] == "overview.md"

        # 5. Thread + SSE chat streaming
        th = await client.post(f"/api/workspaces/{ws_id}/threads", json={"title": "New conversation"})
        assert th.status_code == 201
        thread_id = th.json()["id"]

        sse_resp = await client.post(
            f"/api/threads/{thread_id}/chat",
            json={"message": "How does OpenRAG store chunks in SQLite?", "mode": "hybrid", "top_k": 3},
        )
        assert sse_resp.status_code == 200
        assert sse_resp.headers["content-type"].startswith("text/event-stream")

        events: list[tuple[str, object]] = []
        for block in sse_resp.text.strip().split("\n\n"):
            ev_name = ""
            ev_data = ""
            for line in block.splitlines():
                if line.startswith("event:"):
                    ev_name = line[6:].strip()
                elif line.startswith("data:"):
                    ev_data = line[5:].strip()
            if ev_name:
                events.append((ev_name, json.loads(ev_data)))

        names = [e[0] for e in events]
        assert names[0] == "citations"
        assert "delta" in names
        assert names[-1] == "done"

        done_msg = events[-1][1]
        assert isinstance(done_msg, dict)
        assert len(done_msg["citations"]) >= 1
        chunk_id = done_msg["citations"][0]["chunk_id"]

        # 6. Inspect chunk detail & persisted thread messages
        ch = await client.get(f"/api/chunks/{chunk_id}")
        assert ch.status_code == 200
        assert ch.json()["filename"] == "overview.md"

        msgs = await client.get(f"/api/threads/{thread_id}/messages")
        assert msgs.status_code == 200
        assert len(msgs.json()) == 2


async def test_upload_validation_and_api_key_auth(tmp_path: Path):
    _, client = _make_client(tmp_path, app_api_key="secret-token", max_upload_bytes=128)
    async with client:
        # Unauthenticated health works and advertises auth_required
        h = await client.get("/api/health")
        assert h.status_code == 200
        assert h.json()["auth_required"] is True

        # Protected endpoints require key
        assert (await client.get("/api/workspaces")).status_code == 401
        assert (await client.get("/api/workspaces", headers={"X-API-Key": "wrong"})).status_code == 401

        auth = {"Authorization": "Bearer secret-token"}
        ws = (await client.post("/api/workspaces", json={"name": "Secure"}, headers=auth)).json()
        ws_id = ws["id"]

        # Dotfile blocked
        r_dot = await client.post(
            f"/api/workspaces/{ws_id}/documents",
            files={"file": (".env", b"KEY=VAL", "text/plain")},
            headers=auth,
        )
        assert r_dot.status_code == 400

        # Disallowed extension blocked
        r_ext = await client.post(
            f"/api/workspaces/{ws_id}/documents",
            files={"file": ("script.exe", b"MZ", "application/octet-stream")},
            headers=auth,
        )
        assert r_ext.status_code == 400

        # Oversized upload rejected with 413
        r_big = await client.post(
            f"/api/workspaces/{ws_id}/documents",
            files={"file": ("big.txt", b"a" * 300, "text/plain")},
            headers=auth,
        )
        assert r_big.status_code == 413


async def test_upload_returns_429_on_embedding_rate_limit(tmp_path: Path):
    class RateLimitEmbedder:
        async def embed_texts(self, texts: list[str]) -> list[list[float]]:
            raise RuntimeError("429 RESOURCE_EXHAUSTED: quota exceeded")

    settings = Settings(
        llm_provider="demo",
        embedding_provider="gemini",
        gemini_api_key="dummy",
        data_dir=tmp_path,
        db_path=tmp_path / "rate.db",
        frontend_dist=tmp_path / "missing_dist",
    )
    app = create_app(settings=settings, embedder=RateLimitEmbedder())
    async with httpx.AsyncClient(transport=ASGITransport(app=app), base_url="http://testserver") as client:
        ws_id = (await client.post("/api/workspaces", json={"name": "RL"})).json()["id"]
        resp = await client.post(
            f"/api/workspaces/{ws_id}/documents",
            files={"file": ("doc.txt", b"hello world", "text/plain")},
        )
        assert resp.status_code == 429
        assert "rate limit" in resp.json()["detail"].lower()


async def test_reindex_workspace_endpoint(tmp_path: Path):
    class FixedDimEmbedder:
        def __init__(self, dim: int) -> None:
            self.dim = dim

        async def embed_texts(self, texts: list[str]) -> list[list[float]]:
            return [[1.0] + [0.0] * (self.dim - 1) for _ in texts]

    settings = Settings(
        llm_provider="demo",
        embedding_provider="demo",
        data_dir=tmp_path,
        db_path=tmp_path / "reindex.db",
        frontend_dist=tmp_path / "missing_dist",
    )
    app = create_app(settings=settings)
    async with httpx.AsyncClient(transport=ASGITransport(app=app), base_url="http://testserver") as client:
        ws_id = (await client.post("/api/workspaces", json={"name": "Reindex"})).json()["id"]
        up = await client.post(
            f"/api/workspaces/{ws_id}/documents",
            files={"file": ("note.md", b"# Topic\nBody content for reindexing.", "text/markdown")},
        )
        assert up.status_code == 201

        # Swap embedder to a 384-dim provider and trigger re-index
        app.state.ctx.embedder = FixedDimEmbedder(dim=384)
        res = await client.post(f"/api/workspaces/{ws_id}/reindex")
        assert res.status_code == 200
        body = res.json()
        assert body["documents_reindexed"] == 1
        assert body["chunks_reindexed"] >= 1
        assert body["embedding_dim"] == 384
