# OpenRAG Architecture

OpenRAG is intentionally compact so the entire codebase can be read, understood, and extended in an afternoon.

## Design Goals

1. **Zero external infrastructure**: Local SQLite handles workspaces, document metadata, FTS5 BM25 inverted indexes, normalized float32 embeddings, and chat threads in one file (`data/open_rag.db`).
2. **Protocol-driven providers**: LLM streaming and embeddings sit behind tiny `Protocol` interfaces so swapping between `demo`, OpenAI-compatible HTTP endpoints, and the `google-genai` SDK requires zero changes to retrieval or route handlers.
3. **Inspectable retrieval**: Both `/api/workspaces/{id}/search` and `/api/threads/{id}/chat` expose Reciprocal Rank Fusion (`rrf_score`), cosine (`vector_score`), and BM25 (`lexical_score`) scores side by side.

---

## Project Layout

```
open-rag/
├── backend/app/
│   ├── main.py                # App factory, CORS, security headers, SPA fallback
│   ├── config.py              # Dataclass settings from .env / environment
│   ├── schemas.py             # Pydantic v2 API contracts
│   ├── api/
│   │   ├── deps.py            # AppContext container & optional constant-time API key auth
│   │   ├── workspaces.py      # Workspace CRUD, streaming upload, document delete, search
│   │   └── chat.py            # Thread CRUD, SSE chat endpoint, chunk inspector
│   ├── db/
│   │   └── store.py           # SQLite WAL store + FTS5 + numpy cosine + RRF merger
│   ├── ingestion/
│   │   ├── parsers.py         # PDF, DOCX, Markdown, TXT, CSV extractors
│   │   └── chunker.py         # Boundary-aware overlapping splitter
│   ├── providers/
│   │   ├── __init__.py        # LLMProvider & EmbeddingProvider protocols + factory
│   │   ├── demo.py            # Feature-hashing embedder & grounded extractive demo LLM
│   │   ├── local.py           # Local sentence-transformers multilingual neural embeddings
│   │   ├── openai_compat.py   # Async httpx adapter (OpenAI / Ollama / vLLM / llama.cpp)
│   │   └── gemini.py          # Official google-genai SDK adapter
│   └── services/
│       ├── indexing.py        # Upload validation, SHA-256 dedup, chunk+embed transaction
│       └── chat.py            # Prompt grounding, retrieval call, SSE event generator
├── backend/tests/             # Pytest unit & FastAPI ASGI integration tests
├── frontend/src/              # React 19 + TypeScript + Vite workspace UI
├── Dockerfile & docker-compose.yml
└── README.md
```

---

## Core Data Flows

### 1. Document Ingestion (`POST /api/workspaces/{id}/documents`)

1. `workspaces.upload_document` streams the multipart upload in 64 KB chunks, aborting immediately with `413` if `MAX_UPLOAD_BYTES` is exceeded.
2. `services.indexing.sanitize_filename` strips path segments, blocks dotfiles and null bytes, and checks `ALLOWED_EXTENSIONS` (`.pdf`, `.docx`, `.md`, `.txt`, `.csv`).
3. SHA-256 deduplication prevents indexing identical bytes twice in the same workspace (`409`).
4. Format parser extracts `ParsedSection` items preserving PDF page numbers and DOCX/Markdown heading breadcrumbs.
5. `chunker.chunk_sections` splits sections near `CHUNK_SIZE` on paragraph/sentence boundaries with `CHUNK_OVERLAP`.
6. `EmbeddingProvider.embed_texts` computes dense vectors in batches; `SQLiteStore.add_document_with_chunks` L2-normalizes vectors into `float32` BLOBs and inserts rows into both `chunks` and `chunks_fts` in a single transaction.

### 2. Hybrid Retrieval (`SQLiteStore.search`)

- **Dense (`vector`)**: Queries chunk embeddings matching `workspace_id`, `embedding_dim`, and optional `document_ids`, computes `matrix @ query_unit` via `numpy`, and filters below `MIN_VECTOR_SCORE`.
- **Lexical (`keyword`)**: Extracts alphanumeric and CJK tokens (`[A-Za-z0-9가-힣ぁ-ゔァ-ヴー一-龥]+`), quotes each token for FTS5 safety, queries `chunks_fts MATCH ... ORDER BY bm25(chunks_fts) ASC`, and negates `bm25()` into positive relevance scores.
- **Fusion (`hybrid`)**: Fetches top `max(top_k * 4, 24)` candidates from each signal and scores every candidate with:
  `rrf = 1 / (rrf_k + dense_rank) + 1 / (rrf_k + lexical_rank)`.

### 3. Streaming RAG Turn (`POST /api/threads/{id}/chat`)

1. Persists the user turn in `messages`.
2. Runs retrieval and emits `event: citations` immediately before generation begins so the UI can show source pills early.
3. Builds a `<context>` system prompt treating retrieved chunks strictly as untrusted data and instructing inline `[1]`, `[2]` citations.
4. Streams tokens as `event: delta`, persists the final assistant message + citations JSON, auto-titles new threads from the first question, and emits `event: done`.

---

## Security Defaults

- Uploads enforce extension allowlist, dotfile rejection, basename sanitization, and streaming byte limits.
- FTS5 queries sanitize and double-quote tokens so user punctuation cannot trigger FTS query syntax errors.
- Static SPA serving validates `os.path.commonpath` against `FRONTEND_DIST` and excludes `/api/*`.
- All responses attach `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, and `Referrer-Policy: no-referrer`.
- Optional `APP_API_KEY` verification uses `hmac.compare_digest`.

---

## Extension Points

- **Adding a document format**: Add an extractor returning `list[ParsedSection]` in `backend/app/ingestion/parsers.py` and register its extension in `ALLOWED_EXTENSIONS`.
- **Adding an LLM or embedding backend**: Implement `LLMProvider` or `EmbeddingProvider` under `backend/app/providers/` and wire it in `build_providers`.
- **Scaling out storage**: Replace `SQLiteStore` with a PostgreSQL + `pgvector` implementation matching the store's workspace/chunk/search methods without changing API routes or UI code.
