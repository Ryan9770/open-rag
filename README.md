# OpenRAG — Zero-Infra Local-First Workspace RAG

OpenRAG is a lightweight, workspace-centric Retrieval-Augmented Generation (RAG) web application built with **FastAPI**, **SQLite (WAL + FTS5 + vector embeddings)**, and **React 19 + TypeScript**.

Upload documents directly in the browser, organize them into isolated workspaces, inspect Hybrid / Vector / BM25 retrieval scores, and stream grounded answers with clickable `[1]` source citations — with **no external database or GPU server required**.

---

## Features

- **Workspace-First Knowledge Bases**: Create multiple isolated workspaces, drag-and-drop upload `.pdf`, `.docx`, `.md`, `.txt`, and `.csv` files, and scope chats to specific documents.
- **Zero-Infra Hybrid Search (RRF)**: Combines SQLite **FTS5 (`unicode61`) BM25** lexical matching and normalized **`numpy` float32 cosine similarity** in a single `open_rag.db` file via Reciprocal Rank Fusion.
- **Multi-Provider LLM & Embeddings**:
  - `demo`: Zero-key deterministic feature-hashing embedder + grounded extractive demo responder out of the box.
  - `local`: Free local multilingual neural embeddings via `sentence-transformers` (`intfloat/multilingual-e5-small` or `BAAI/bge-m3`) — zero API limits and strong Korean/English cross-lingual retrieval.
  - `openai`: Any OpenAI-compatible API (**OpenAI, Ollama, vLLM, llama.cpp, OpenRouter**).
  - `gemini`: Official **`google-genai`** SDK (`gemini-3.8-flash` & `gemini-embedding-001`).
- **Real-Time SSE Streaming & Citation Inspector**: Streams tokens over Server-Sent Events (`citations` → `delta` → `done`) with clickable `[1]` badges opening exact chunk excerpts and retrieval scores.
- **Built-In Search Tester**: Compare `Hybrid (RRF)`, `Vector`, and `Keyword (BM25)` rankings directly in the right panel.
- **Optional API Key Guard**: Open local mode by default; set `APP_API_KEY` in `.env` to protect endpoints.

---

## Architecture Overview

```
Browser (React 19 + Vite)
   │  REST + Fetch SSE (/api/*)
   ▼
FastAPI Backend (backend/app/)
   ├─ Ingestion: Upload guard ─▶ Parsers (PDF/DOCX/MD/TXT/CSV) ─▶ Chunker ─▶ Embedder
   ├─ Storage:   SQLite WAL (`data/open_rag.db`)
   │               ├─ `chunks` (float32 normalized vectors)
   │               └─ `chunks_fts` (SQLite FTS5 BM25 index)
   └─ Retrieval: Dense cosine ⊕ FTS5 BM25 ─▶ Reciprocal Rank Fusion ─▶ LLM Stream
```

See [ARCHITECTURE.md](ARCHITECTURE.md) for design details and extension points.

---

## 60-Second Quickstart (Local, No Docker Required)

### 1. Backend

```bash
cd backend
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

cd ..
cp .env.example .env             # Optional: defaults work immediately in Demo mode
cd backend
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

### 2. Frontend

```bash
cd frontend
npm install
npm run dev
```

Open `http://127.0.0.1:5173`. You can create a workspace, drop files, test hybrid search, and stream answers immediately in zero-key `demo` mode.

---

## Switching to Real Models (`.env`)

### Local Ollama (No API Key)

```env
LLM_PROVIDER=openai
EMBEDDING_PROVIDER=openai
OPENAI_BASE_URL=http://127.0.0.1:11434/v1
OPENAI_API_KEY=
OPENAI_CHAT_MODEL=llama3.2
OPENAI_EMBED_MODEL=nomic-embed-text
```

### OpenAI

```env
LLM_PROVIDER=openai
EMBEDDING_PROVIDER=openai
OPENAI_BASE_URL=https://api.openai.com/v1
OPENAI_API_KEY=sk-...
OPENAI_CHAT_MODEL=gpt-4o-mini
OPENAI_EMBED_MODEL=text-embedding-3-small
```

### Google Gemini (`google-genai`)

```env
LLM_PROVIDER=gemini
EMBEDDING_PROVIDER=gemini
GEMINI_API_KEY=...
GEMINI_CHAT_MODEL=gemini-3.8-flash
GEMINI_EMBED_MODEL=gemini-embedding-001
```

---

## Docker Compose

```bash
cp .env.example .env
docker compose up --build
```

App and pre-built UI are served together at `http://localhost:8000`, persisting SQLite data under `./data`.

---

## API Surface

| Method & Path | Purpose |
|---|---|
| `GET /api/health` | Provider status & auth mode |
| `GET / POST /api/workspaces` | List or create workspaces |
| `PATCH / DELETE /api/workspaces/{id}` | Update or cascade-delete a workspace |
| `GET / POST /api/workspaces/{id}/documents` | List or upload & index documents |
| `DELETE /api/workspaces/{id}/documents/{doc_id}` | Delete document, chunks, and FTS5 entries |
| `POST /api/workspaces/{id}/search` | Direct Hybrid / Vector / BM25 search |
| `GET / POST /api/workspaces/{id}/threads` | List or create conversation threads |
| `GET /api/threads/{id}/messages` | Fetch persisted message history |
| `POST /api/threads/{id}/chat` | Stream SSE RAG response (`citations`, `delta`, `done`) |
| `GET /api/chunks/{chunk_id}` | Retrieve full chunk text and metadata |

---

## Running Tests & Checks

```bash
# Backend unit + API integration tests
pytest -v

# Frontend type-check & production build
cd frontend && npm run build
```

## License

MIT ([LICENSE](LICENSE))
