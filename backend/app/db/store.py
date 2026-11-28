"""SQLite storage with WAL mode, FTS5 BM25 search, numpy cosine search, and RRF fusion."""

from __future__ import annotations

import json
import re
import sqlite3
import threading
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from app.schemas import SearchMode

_TOKEN_RE = re.compile(r"[A-Za-z0-9가-힣ぁ-ゔァ-ヴー一-龥]+")
_HANGUL_RE = re.compile(r"^[가-힣]+$")
_KO_PARTICLES: tuple[str, ...] = (
    "에대해서",
    "에대해",
    "에서는",
    "으로는",
    "에게는",
    "에서도",
    "부터는",
    "까지는",
    "에서의",
    "으로의",
    "에서",
    "으로",
    "에게",
    "한테",
    "부터",
    "까지",
    "처럼",
    "만큼",
    "보다",
    "하고",
    "이며",
    "이나",
    "이란",
    "에는",
    "에도",
    "은",
    "는",
    "이",
    "가",
    "을",
    "를",
    "에",
    "의",
    "로",
    "와",
    "과",
    "도",
    "만",
    "요",
)
_FTS_STOPWORDS: frozenset[str] = frozenset(
    {
        "대해서",
        "대해",
        "설명해줄래",
        "설명해줘",
        "알려줘",
        "알려주세요",
        "무엇인가요",
        "뭐야",
        "어떻게",
        "what",
        "how",
        "about",
        "explain",
        "please",
        "the",
        "is",
        "are",
    }
)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def new_id() -> str:
    return uuid.uuid4().hex


def _normalize_vec(vec: list[float]) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32)
    norm = float(np.linalg.norm(arr))
    if norm > 0.0:
        arr = arr / norm
    return arr


def _strip_korean_particle(token: str) -> str:
    if not _HANGUL_RE.match(token):
        return token
    for suffix in _KO_PARTICLES:
        if token.endswith(suffix) and len(token) - len(suffix) >= 2:
            return token[: -len(suffix)]
    return token


def _sanitize_fts_query(query: str) -> str:
    stemmed: list[str] = []
    for raw in _TOKEN_RE.findall(query):
        tok = _strip_korean_particle(raw)
        if tok:
            stemmed.append(tok)

    filtered = [t for t in stemmed if t.lower() not in _FTS_STOPWORDS]
    candidates = filtered if filtered else stemmed

    seen: set[str] = set()
    terms: list[str] = []
    for tok in candidates:
        low = tok.lower()
        if low in seen:
            continue
        seen.add(low)
        terms.append(f'"{tok}"*' if len(tok) >= 2 else f'"{tok}"')
        if len(terms) >= 24:
            break

    return " OR ".join(terms)


@dataclass(slots=True)
class StoredHit:
    chunk_id: str
    document_id: str
    filename: str
    section: str
    page: int | None
    content: str
    rrf_score: float
    vector_score: float | None
    lexical_score: float | None


class SQLiteStore:
    """Thread-safe local SQLite store for workspaces, documents, chunks, threads, and messages."""

    def __init__(self, db_path: str | Path) -> None:
        self._lock = threading.RLock()
        path_str = str(db_path)
        if path_str != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(path_str, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA foreign_keys=ON")
            self._conn.execute("PRAGMA busy_timeout=5000")
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS workspaces (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    description TEXT NOT NULL DEFAULT '',
                    system_prompt TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS documents (
                    id TEXT PRIMARY KEY,
                    workspace_id TEXT NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
                    filename TEXT NOT NULL,
                    content_type TEXT NOT NULL DEFAULT '',
                    size_bytes INTEGER NOT NULL,
                    sha256 TEXT NOT NULL,
                    chunk_count INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    UNIQUE(workspace_id, sha256)
                );

                CREATE TABLE IF NOT EXISTS chunks (
                    id TEXT PRIMARY KEY,
                    workspace_id TEXT NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
                    document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                    chunk_index INTEGER NOT NULL,
                    content TEXT NOT NULL,
                    section TEXT NOT NULL DEFAULT '',
                    page INTEGER,
                    embedding BLOB NOT NULL,
                    embedding_dim INTEGER NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_chunks_ws_doc
                    ON chunks(workspace_id, document_id);

                CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                    chunk_id UNINDEXED,
                    workspace_id UNINDEXED,
                    document_id UNINDEXED,
                    filename,
                    section,
                    content,
                    tokenize='unicode61'
                );

                CREATE TABLE IF NOT EXISTS threads (
                    id TEXT PRIMARY KEY,
                    workspace_id TEXT NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
                    title TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS messages (
                    id TEXT PRIMARY KEY,
                    thread_id TEXT NOT NULL REFERENCES threads(id) ON DELETE CASCADE,
                    role TEXT NOT NULL CHECK(role IN ('user', 'assistant')),
                    content TEXT NOT NULL,
                    citations_json TEXT NOT NULL DEFAULT '[]',
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_messages_thread_created
                    ON messages(thread_id, created_at);
                """
            )
            fts_cols = {r[1] for r in self._conn.execute("PRAGMA table_info(chunks_fts)").fetchall()}
            if "filename" not in fts_cols:
                self._conn.execute("DROP TABLE chunks_fts")
                self._conn.execute(
                    """
                    CREATE VIRTUAL TABLE chunks_fts USING fts5(
                        chunk_id UNINDEXED,
                        workspace_id UNINDEXED,
                        document_id UNINDEXED,
                        filename,
                        section,
                        content,
                        tokenize='unicode61'
                    )
                    """
                )
                self._conn.execute(
                    """
                    INSERT INTO chunks_fts (chunk_id, workspace_id, document_id, filename, section, content)
                    SELECT c.id, c.workspace_id, c.document_id, d.filename, c.section, c.content
                    FROM chunks c
                    JOIN documents d ON d.id = c.document_id
                    """
                )
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # ── Workspaces ────────────────────────────────────────────────────────────

    def create_workspace(
        self, name: str, description: str = "", system_prompt: str = ""
    ) -> dict[str, Any]:
        ws_id = new_id()
        now = utc_now_iso()
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO workspaces (id, name, description, system_prompt, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (ws_id, name, description, system_prompt, now, now),
            )
        return self.get_workspace(ws_id)  # type: ignore[return-value]

    def list_workspaces(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT
                    w.*,
                    COALESCE(d.doc_count, 0) AS document_count,
                    COALESCE(d.total_chunks, 0) AS chunk_count
                FROM workspaces w
                LEFT JOIN (
                    SELECT workspace_id, COUNT(*) AS doc_count, COALESCE(SUM(chunk_count), 0) AS total_chunks
                    FROM documents
                    GROUP BY workspace_id
                ) d ON d.workspace_id = w.id
                ORDER BY w.updated_at DESC, w.created_at DESC
                """
            ).fetchall()
        return [dict(r) for r in rows]

    def get_workspace(self, workspace_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT
                    w.*,
                    (SELECT COUNT(*) FROM documents d WHERE d.workspace_id = w.id) AS document_count,
                    (SELECT COUNT(*) FROM chunks c WHERE c.workspace_id = w.id) AS chunk_count
                FROM workspaces w
                WHERE w.id = ?
                """,
                (workspace_id,),
            ).fetchone()
        return dict(row) if row else None

    def update_workspace(
        self,
        workspace_id: str,
        name: str | None = None,
        description: str | None = None,
        system_prompt: str | None = None,
    ) -> dict[str, Any] | None:
        with self._lock:
            existing = self.get_workspace(workspace_id)
            if existing is None:
                return None
            new_name = name if name is not None else existing["name"]
            new_desc = description if description is not None else existing["description"]
            new_prompt = system_prompt if system_prompt is not None else existing["system_prompt"]
            now = utc_now_iso()
            with self._conn:
                self._conn.execute(
                    """
                    UPDATE workspaces
                    SET name = ?, description = ?, system_prompt = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (new_name, new_desc, new_prompt, now, workspace_id),
                )
            return self.get_workspace(workspace_id)

    def delete_workspace(self, workspace_id: str) -> bool:
        with self._lock, self._conn:
            self._conn.execute("DELETE FROM chunks_fts WHERE workspace_id = ?", (workspace_id,))
            cur = self._conn.execute("DELETE FROM workspaces WHERE id = ?", (workspace_id,))
            return cur.rowcount > 0

    # ── Documents & Chunks ────────────────────────────────────────────────────

    def has_document_hash(self, workspace_id: str, sha256: str) -> bool:
        with self._lock:
            row = self._conn.execute(
                "SELECT 1 FROM documents WHERE workspace_id = ? AND sha256 = ?",
                (workspace_id, sha256),
            ).fetchone()
        return row is not None

    def add_document_with_chunks(
        self,
        workspace_id: str,
        filename: str,
        content_type: str,
        size_bytes: int,
        sha256: str,
        chunks: list[dict[str, Any]],
    ) -> dict[str, Any]:
        doc_id = new_id()
        now = utc_now_iso()
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO documents (id, workspace_id, filename, content_type, size_bytes, sha256, chunk_count, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (doc_id, workspace_id, filename, content_type, size_bytes, sha256, len(chunks), now),
            )
            chunk_rows = []
            fts_rows = []
            for item in chunks:
                cid = new_id()
                vec = _normalize_vec(item["embedding"])
                chunk_rows.append(
                    (
                        cid,
                        workspace_id,
                        doc_id,
                        int(item["chunk_index"]),
                        str(item["content"]),
                        str(item.get("section", "")),
                        item.get("page"),
                        vec.tobytes(),
                        int(vec.shape[0]),
                        now,
                    )
                )
                fts_rows.append(
                    (cid, workspace_id, doc_id, filename, str(item.get("section", "")), str(item["content"]))
                )

            self._conn.executemany(
                """
                INSERT INTO chunks (
                    id, workspace_id, document_id, chunk_index, content,
                    section, page, embedding, embedding_dim, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                chunk_rows,
            )
            self._conn.executemany(
                """
                INSERT INTO chunks_fts (chunk_id, workspace_id, document_id, filename, section, content)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                fts_rows,
            )
            self._conn.execute(
                "UPDATE workspaces SET updated_at = ? WHERE id = ?",
                (now, workspace_id),
            )
        return self.get_document(doc_id)  # type: ignore[return-value]

    def list_documents(self, workspace_id: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM documents WHERE workspace_id = ? ORDER BY created_at DESC",
                (workspace_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_document(self, document_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM documents WHERE id = ?", (document_id,)
            ).fetchone()
        return dict(row) if row else None

    def delete_document(self, workspace_id: str, document_id: str) -> bool:
        with self._lock, self._conn:
            self._conn.execute(
                "DELETE FROM chunks_fts WHERE workspace_id = ? AND document_id = ?",
                (workspace_id, document_id),
            )
            cur = self._conn.execute(
                "DELETE FROM documents WHERE workspace_id = ? AND id = ?",
                (workspace_id, document_id),
            )
            if cur.rowcount > 0:
                self._conn.execute(
                    "UPDATE workspaces SET updated_at = ? WHERE id = ?",
                    (utc_now_iso(), workspace_id),
                )
                return True
            return False

    def get_chunk(self, chunk_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT
                    c.id AS chunk_id,
                    c.workspace_id,
                    c.document_id,
                    d.filename,
                    c.chunk_index,
                    c.section,
                    c.page,
                    c.content
                FROM chunks c
                JOIN documents d ON d.id = c.document_id
                WHERE c.id = ?
                """,
                (chunk_id,),
            ).fetchone()
        return dict(row) if row else None

    # ── Hybrid Search (Dense Cosine + FTS5 BM25 + RRF) ────────────────────────

    def _doc_filter_clause(self, alias: str, document_ids: list[str] | None) -> tuple[str, list[Any]]:
        if document_ids is None:
            return "", []
        placeholders = ", ".join("?" for _ in document_ids)
        return f" AND {alias}.document_id IN ({placeholders})", list(document_ids)

    def _vector_candidates(
        self,
        workspace_id: str,
        query_vector: list[float],
        limit: int,
        min_score: float,
        document_ids: list[str] | None,
    ) -> list[tuple[str, float]]:
        q = _normalize_vec(query_vector)
        dim = int(q.shape[0])
        if dim == 0 or float(np.linalg.norm(q)) == 0.0:
            return []

        doc_sql, doc_params = self._doc_filter_clause("c", document_ids)
        with self._lock:
            rows = self._conn.execute(
                f"""
                SELECT c.id, c.embedding
                FROM chunks c
                WHERE c.workspace_id = ? AND c.embedding_dim = ? {doc_sql}
                """,
                [workspace_id, dim, *doc_params],
            ).fetchall()

        if not rows:
            return []

        ids = [r["id"] for r in rows]
        matrix = np.vstack([np.frombuffer(r["embedding"], dtype=np.float32) for r in rows])
        scores = matrix @ q
        order = np.argsort(-scores)

        out: list[tuple[str, float]] = []
        for idx in order:
            score = float(scores[int(idx)])
            if score < min_score:
                break
            out.append((ids[int(idx)], score))
            if len(out) >= limit:
                break
        return out

    def _keyword_candidates(
        self,
        workspace_id: str,
        query: str,
        limit: int,
        document_ids: list[str] | None,
    ) -> list[tuple[str, float]]:
        fts_query = _sanitize_fts_query(query)
        if not fts_query:
            return []

        doc_sql, doc_params = self._doc_filter_clause("chunks_fts", document_ids)
        with self._lock:
            rows = self._conn.execute(
                f"""
                SELECT chunk_id, -bm25(chunks_fts, 0.0, 0.0, 0.0, 3.0, 2.0, 1.0) AS lex_score
                FROM chunks_fts
                WHERE chunks_fts MATCH ? AND workspace_id = ? {doc_sql}
                ORDER BY bm25(chunks_fts, 0.0, 0.0, 0.0, 3.0, 2.0, 1.0) ASC
                LIMIT ?
                """,
                [fts_query, workspace_id, *doc_params, limit],
            ).fetchall()

        return [(r["chunk_id"], float(r["lex_score"])) for r in rows]

    def list_workspace_chunks(self, workspace_id: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT c.id, c.document_id, d.filename, c.section, c.content
                FROM chunks c
                JOIN documents d ON d.id = c.document_id
                WHERE c.workspace_id = ?
                ORDER BY c.document_id, c.chunk_index
                """,
                (workspace_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def replace_workspace_embeddings(
        self, workspace_id: str, chunk_vectors: dict[str, list[float]]
    ) -> int:
        now = utc_now_iso()
        updates: list[tuple[bytes, int, str]] = []
        for cid, raw_vec in chunk_vectors.items():
            vec = _normalize_vec(raw_vec)
            updates.append((vec.tobytes(), int(vec.shape[0]), cid))

        with self._lock, self._conn:
            self._conn.executemany(
                "UPDATE chunks SET embedding = ?, embedding_dim = ? WHERE id = ?",
                updates,
            )
            self._conn.execute("DELETE FROM chunks_fts WHERE workspace_id = ?", (workspace_id,))
            self._conn.execute(
                """
                INSERT INTO chunks_fts (chunk_id, workspace_id, document_id, filename, section, content)
                SELECT c.id, c.workspace_id, c.document_id, d.filename, c.section, c.content
                FROM chunks c
                JOIN documents d ON d.id = c.document_id
                WHERE c.workspace_id = ?
                """,
                (workspace_id,),
            )
            self._conn.execute(
                "UPDATE workspaces SET updated_at = ? WHERE id = ?",
                (now, workspace_id),
            )
        return len(updates)

    def _fetch_chunks_by_ids(self, chunk_ids: list[str]) -> dict[str, dict[str, Any]]:
        if not chunk_ids:
            return {}
        placeholders = ", ".join("?" for _ in chunk_ids)
        with self._lock:
            rows = self._conn.execute(
                f"""
                SELECT
                    c.id AS chunk_id,
                    c.document_id,
                    d.filename,
                    c.section,
                    c.page,
                    c.content
                FROM chunks c
                JOIN documents d ON d.id = c.document_id
                WHERE c.id IN ({placeholders})
                """,
                chunk_ids,
            ).fetchall()
        return {r["chunk_id"]: dict(r) for r in rows}

    def search(
        self,
        workspace_id: str,
        query: str,
        query_vector: list[float] | None,
        mode: SearchMode = "hybrid",
        top_k: int = 6,
        rrf_k: int = 60,
        min_vector_score: float = 0.15,
        document_ids: list[str] | None = None,
    ) -> list[StoredHit]:
        if document_ids is not None and len(document_ids) == 0:
            return []

        cand_limit = max(top_k * 4, 24)
        dense: list[tuple[str, float]] = []
        lexical: list[tuple[str, float]] = []

        if mode in ("hybrid", "vector") and query_vector is not None:
            dense = self._vector_candidates(
                workspace_id=workspace_id,
                query_vector=query_vector,
                limit=cand_limit if mode == "hybrid" else top_k,
                min_score=min_vector_score,
                document_ids=document_ids,
            )

        if mode in ("hybrid", "keyword"):
            lexical = self._keyword_candidates(
                workspace_id=workspace_id,
                query=query,
                limit=cand_limit if mode == "hybrid" else top_k,
                document_ids=document_ids,
            )

        dense_scores = dict(dense)
        lex_scores = dict(lexical)
        ranked_ids: list[tuple[str, float]] = []

        if mode == "vector":
            ranked_ids = dense[:top_k]
        elif mode == "keyword":
            ranked_ids = lexical[:top_k]
        else:
            dense_rank = {cid: i + 1 for i, (cid, _) in enumerate(dense)}
            lex_rank = {cid: i + 1 for i, (cid, _) in enumerate(lexical)}
            all_ids = set(dense_rank) | set(lex_rank)
            scored: list[tuple[str, float]] = []
            for cid in all_ids:
                score = 0.0
                if cid in dense_rank:
                    score += 1.0 / (rrf_k + dense_rank[cid])
                if cid in lex_rank:
                    score += 1.0 / (rrf_k + lex_rank[cid])
                scored.append((cid, score))
            scored.sort(key=lambda item: (-item[1], -(dense_scores.get(item[0], 0.0))))
            ranked_ids = scored[:top_k]

        meta_map = self._fetch_chunks_by_ids([cid for cid, _ in ranked_ids])
        hits: list[StoredHit] = []
        for cid, primary_score in ranked_ids:
            meta = meta_map.get(cid)
            if not meta:
                continue
            hits.append(
                StoredHit(
                    chunk_id=cid,
                    document_id=meta["document_id"],
                    filename=meta["filename"],
                    section=meta["section"],
                    page=meta["page"],
                    content=meta["content"],
                    rrf_score=float(primary_score),
                    vector_score=dense_scores.get(cid),
                    lexical_score=lex_scores.get(cid),
                )
            )
        return hits

    # ── Threads & Messages ────────────────────────────────────────────────────

    def create_thread(self, workspace_id: str, title: str = "New conversation") -> dict[str, Any]:
        thread_id = new_id()
        now = utc_now_iso()
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO threads (id, workspace_id, title, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (thread_id, workspace_id, title, now, now),
            )
        return self.get_thread(thread_id)  # type: ignore[return-value]

    def list_threads(self, workspace_id: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM threads WHERE workspace_id = ? ORDER BY updated_at DESC, created_at DESC",
                (workspace_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_thread(self, thread_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM threads WHERE id = ?", (thread_id,)).fetchone()
        return dict(row) if row else None

    def update_thread_title(self, thread_id: str, title: str) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "UPDATE threads SET title = ?, updated_at = ? WHERE id = ?",
                (title, utc_now_iso(), thread_id),
            )

    def delete_thread(self, thread_id: str) -> bool:
        with self._lock, self._conn:
            cur = self._conn.execute("DELETE FROM threads WHERE id = ?", (thread_id,))
            return cur.rowcount > 0

    def add_message(
        self,
        thread_id: str,
        role: str,
        content: str,
        citations: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        msg_id = new_id()
        now = utc_now_iso()
        cit_json = json.dumps(citations or [], ensure_ascii=False)
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO messages (id, thread_id, role, content, citations_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (msg_id, thread_id, role, content, cit_json, now),
            )
            self._conn.execute(
                "UPDATE threads SET updated_at = ? WHERE id = ?",
                (now, thread_id),
            )
        return {
            "id": msg_id,
            "thread_id": thread_id,
            "role": role,
            "content": content,
            "citations": citations or [],
            "created_at": now,
        }

    def list_messages(self, thread_id: str, limit: int | None = None) -> list[dict[str, Any]]:
        with self._lock:
            if limit is not None:
                rows = self._conn.execute(
                    """
                    SELECT id, thread_id, role, content, citations_json, created_at FROM (
                        SELECT *, rowid AS _ord FROM messages WHERE thread_id = ? ORDER BY rowid DESC LIMIT ?
                    ) sub ORDER BY _ord ASC
                    """,
                    (thread_id, limit),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM messages WHERE thread_id = ? ORDER BY rowid ASC",
                    (thread_id,),
                ).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            item = dict(r)
            item["citations"] = json.loads(item.pop("citations_json", "[]"))
            out.append(item)
        return out
