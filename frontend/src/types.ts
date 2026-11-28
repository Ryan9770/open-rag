export type SearchMode = 'hybrid' | 'vector' | 'keyword'

export interface HealthInfo {
  status: string
  llm_provider: string
  llm_model: string
  embedding_provider: string
  embedding_model: string
  auth_required: boolean
}

export interface Workspace {
  id: string
  name: string
  description: string
  system_prompt: string
  document_count: number
  chunk_count: number
  created_at: string
  updated_at: string
}

export interface DocumentItem {
  id: string
  workspace_id: string
  filename: string
  content_type: string
  size_bytes: number
  sha256: string
  chunk_count: number
  created_at: string
}

export interface SearchHit {
  chunk_id: string
  document_id: string
  filename: string
  section: string
  page: number | null
  content: string
  rrf_score: number
  vector_score: number | null
  lexical_score: number | null
}

export interface Thread {
  id: string
  workspace_id: string
  title: string
  created_at: string
  updated_at: string
}

export interface Citation {
  index: number
  chunk_id: string
  document_id: string
  filename: string
  section: string
  page: number | null
  excerpt: string
  rrf_score: number
  vector_score: number | null
  lexical_score: number | null
}

export interface ChatMessage {
  id: string
  thread_id: string
  role: 'user' | 'assistant'
  content: string
  citations: Citation[]
  created_at: string
}

export interface ChunkDetail {
  chunk_id: string
  workspace_id: string
  document_id: string
  filename: string
  chunk_index: number
  section: string
  page: number | null
  content: string
}

export interface ReindexResult {
  workspace_id: string
  documents_reindexed: number
  chunks_reindexed: number
  embedding_dim: number
}
