"""Tests for SQLiteStore hybrid search (dense cosine + FTS5 BM25 + RRF)."""

from __future__ import annotations

from app.db.store import SQLiteStore


def _add_sample_doc(store: SQLiteStore, ws_id: str, filename: str, sha: str, items: list[tuple[str, list[float]]]) -> str:
    doc = store.add_document_with_chunks(
        workspace_id=ws_id,
        filename=filename,
        content_type="text/plain",
        size_bytes=100,
        sha256=sha,
        chunks=[
            {
                "chunk_index": idx,
                "content": text,
                "section": f"S{idx}",
                "page": idx + 1,
                "embedding": vec,
            }
            for idx, (text, vec) in enumerate(items)
        ],
    )
    return doc["id"]


def test_workspace_and_document_cascade_clean_fts():
    store = SQLiteStore(":memory:")
    ws = store.create_workspace("Engineering", "Docs")
    doc_id = _add_sample_doc(
        store,
        ws["id"],
        "notes.md",
        "sha1",
        [("Kubernetes ingress TLS certificate renewal guide", [1.0, 0.0, 0.0, 0.0])],
    )

    assert len(store.search(ws["id"], "Kubernetes ingress", None, mode="keyword")) == 1
    assert store.delete_document(ws["id"], doc_id) is True
    assert store.search(ws["id"], "Kubernetes ingress", None, mode="keyword") == []

    _add_sample_doc(
        store,
        ws["id"],
        "notes2.md",
        "sha2",
        [("Postgres connection pool configuration", [0.0, 1.0, 0.0, 0.0])],
    )
    assert store.delete_workspace(ws["id"]) is True
    assert store.list_workspaces() == []
    assert store.search(ws["id"], "Postgres", None, mode="keyword") == []
    store.close()


def test_hybrid_rrf_combines_dense_and_lexical_and_handles_special_chars():
    store = SQLiteStore(":memory:")
    ws = store.create_workspace("Hybrid")
    doc_a = _add_sample_doc(
        store,
        ws["id"],
        "alpha.md",
        "shaA",
        [
            ("Vector embeddings enable semantic search across documents.", [1.0, 0.0, 0.0, 0.0]),
            ("Billing invoice retention schedule for annual audits.", [0.0, 1.0, 0.0, 0.0]),
        ],
    )
    doc_b = _add_sample_doc(
        store,
        ws["id"],
        "beta.md",
        "shaB",
        [
            ("한국어 하이브리드 검색은 키워드와 벡터를 결합합니다 C++ parser.", [0.8, 0.6, 0.0, 0.0]),
        ],
    )

    # Punctuation-heavy query must not fail FTS5 MATCH
    lex_hits = store.search(
        ws["id"],
        'C++? (한국어): "키워드"-테스트',
        None,
        mode="keyword",
        top_k=5,
    )
    assert len(lex_hits) == 1
    assert lex_hits[0].filename == "beta.md"
    assert lex_hits[0].lexical_score is not None and lex_hits[0].lexical_score > 0

    # Hybrid search ranks item matching both dense + keyword high
    hybrid_hits = store.search(
        ws["id"],
        "semantic search vector",
        [1.0, 0.0, 0.0, 0.0],
        mode="hybrid",
        top_k=3,
    )
    assert hybrid_hits[0].filename == "alpha.md"
    assert hybrid_hits[0].vector_score is not None
    assert hybrid_hits[0].lexical_score is not None

    # document_ids filtering
    scoped = store.search(
        ws["id"],
        "search",
        [1.0, 0.0, 0.0, 0.0],
        mode="hybrid",
        document_ids=[doc_b],
    )
    assert len(scoped) == 1
    assert scoped[0].document_id == doc_b

    # Empty document_ids list returns zero hits
    assert store.search(ws["id"], "search", [1.0, 0.0, 0.0, 0.0], document_ids=[]) == []
    assert doc_a != doc_b
    store.close()


def test_fts_korean_particles_filename_boost_and_migration(tmp_path):
    import sqlite3
    from app.db.store import _sanitize_fts_query

    assert '"아키텍처"*' in _sanitize_fts_query("아키텍처에 대해서 설명해줄래?")
    assert "설명해줄래" not in _sanitize_fts_query("아키텍처에 대해서 설명해줄래?")

    # Simulate legacy 4-column chunks_fts schema and verify automatic migration
    db_file = tmp_path / "legacy.db"
    conn = sqlite3.connect(str(db_file))
    conn.executescript(
        """
        CREATE TABLE workspaces (id TEXT PRIMARY KEY, name TEXT NOT NULL, description TEXT NOT NULL DEFAULT '', system_prompt TEXT NOT NULL DEFAULT '', created_at TEXT NOT NULL, updated_at TEXT NOT NULL);
        CREATE TABLE documents (id TEXT PRIMARY KEY, workspace_id TEXT NOT NULL, filename TEXT NOT NULL, content_type TEXT NOT NULL DEFAULT '', size_bytes INTEGER NOT NULL, sha256 TEXT NOT NULL, chunk_count INTEGER NOT NULL DEFAULT 0, created_at TEXT NOT NULL);
        CREATE TABLE chunks (id TEXT PRIMARY KEY, workspace_id TEXT NOT NULL, document_id TEXT NOT NULL, chunk_index INTEGER NOT NULL, content TEXT NOT NULL, section TEXT NOT NULL DEFAULT '', page INTEGER, embedding BLOB NOT NULL, embedding_dim INTEGER NOT NULL, created_at TEXT NOT NULL);
        CREATE VIRTUAL TABLE chunks_fts USING fts5(chunk_id UNINDEXED, workspace_id UNINDEXED, document_id UNINDEXED, content, tokenize='unicode61');
        CREATE TABLE threads (id TEXT PRIMARY KEY, workspace_id TEXT NOT NULL, title TEXT NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL);
        CREATE TABLE messages (id TEXT PRIMARY KEY, thread_id TEXT NOT NULL, role TEXT NOT NULL, content TEXT NOT NULL, citations_json TEXT NOT NULL DEFAULT '[]', created_at TEXT NOT NULL);
        """
    )
    import numpy as np
    vec_blob = np.asarray([1.0, 0.0], dtype=np.float32).tobytes()
    conn.execute("INSERT INTO workspaces VALUES ('ws1', 'Test', '', '', 't', 't')")
    conn.execute("INSERT INTO documents VALUES ('d1', 'ws1', '아키텍처_가이드.md', 'text/markdown', 10, 'h1', 1, 't')")
    conn.execute("INSERT INTO chunks VALUES ('c1', 'ws1', 'd1', 0, 'System overview details.', 'Architecture', 1, ?, 2, 't')", (vec_blob,))
    conn.execute("INSERT INTO chunks_fts VALUES ('c1', 'ws1', 'd1', 'System overview details.')")
    conn.commit()
    conn.close()

    store = SQLiteStore(db_file)
    hits = store.search("ws1", "아키텍처에 대해서 설명해줄래?", None, mode="keyword")
    assert len(hits) == 1
    assert hits[0].filename == "아키텍처_가이드.md"
    store.close()
