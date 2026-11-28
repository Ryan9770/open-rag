import { useRef, useState, type DragEvent, type FormEvent } from 'react'
import { FileText, RefreshCw, Search, Trash2, UploadCloud } from 'lucide-react'

import { api } from '../api.ts'
import type { DocumentItem, SearchHit, SearchMode } from '../types.ts'

interface DocumentPanelProps {
  workspaceId: string | null
  documents: DocumentItem[]
  selectedDocIds: string[]
  uploading: boolean
  reindexing: boolean
  onUploadFiles: (files: File[]) => Promise<void>
  onDeleteDocument: (docId: string) => Promise<void>
  onReindexWorkspace: () => Promise<void>
  onToggleDocSelection: (docId: string) => void
  onClearSelection: () => void
  onOpenChunk: (chunkId: string) => void
}

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`
}

export function DocumentPanel({
  workspaceId,
  documents,
  selectedDocIds,
  uploading,
  reindexing,
  onUploadFiles,
  onDeleteDocument,
  onReindexWorkspace,
  onToggleDocSelection,
  onClearSelection,
  onOpenChunk,
}: DocumentPanelProps) {
  const [tab, setTab] = useState<'docs' | 'search'>('docs')
  const [dragging, setDragging] = useState(false)
  const [searchQuery, setSearchQuery] = useState('')
  const [searchMode, setSearchMode] = useState<SearchMode>('hybrid')
  const [searchHits, setSearchHits] = useState<SearchHit[]>([])
  const [searching, setSearching] = useState(false)
  const [searchErr, setSearchErr] = useState('')
  const fileInputRef = useRef<HTMLInputElement>(null)

  function handleDrop(e: DragEvent<HTMLDivElement>) {
    e.preventDefault()
    setDragging(false)
    if (!workspaceId || uploading) return
    const dropped = Array.from(e.dataTransfer.files)
    if (dropped.length > 0) {
      void onUploadFiles(dropped)
    }
  }

  async function runSearchTest(e: FormEvent) {
    e.preventDefault()
    if (!workspaceId || !searchQuery.trim() || searching) return
    setSearching(true)
    setSearchErr('')
    try {
      const res = await api.searchWorkspace(workspaceId, {
        query: searchQuery.trim(),
        mode: searchMode,
        top_k: 6,
        document_ids: selectedDocIds.length > 0 ? selectedDocIds : null,
      })
      setSearchHits(res.hits)
    } catch (err) {
      setSearchErr(err instanceof Error ? err.message : 'Search failed')
    } finally {
      setSearching(false)
    }
  }

  return (
    <aside className="doc-panel">
      <div className="panel-tabs">
        <button
          type="button"
          className={`panel-tab ${tab === 'docs' ? 'active' : ''}`}
          onClick={() => setTab('docs')}
        >
          <FileText size={14} />
          <span>Documents ({documents.length})</span>
        </button>
        <button
          type="button"
          className={`panel-tab ${tab === 'search' ? 'active' : ''}`}
          onClick={() => setTab('search')}
        >
          <Search size={14} />
          <span>Search Tester</span>
        </button>
      </div>

      {tab === 'docs' ? (
        <div className="panel-body">
          <div
            className={`dropzone ${dragging ? 'dragging' : ''} ${uploading ? 'disabled' : ''}`}
            onDragOver={(e) => {
              e.preventDefault()
              setDragging(true)
            }}
            onDragLeave={() => setDragging(false)}
            onDrop={handleDrop}
            onClick={() => workspaceId && !uploading && fileInputRef.current?.click()}
            role="button"
            tabIndex={0}
            onKeyDown={(e) => e.key === 'Enter' && fileInputRef.current?.click()}
          >
            <input
              ref={fileInputRef}
              type="file"
              multiple
              accept=".pdf,.docx,.md,.txt,.csv"
              className="hidden-input"
              onChange={(e) => {
                const picked = Array.from(e.target.files ?? [])
                if (picked.length > 0) {
                  void onUploadFiles(picked)
                }
                e.target.value = ''
              }}
            />
            <UploadCloud size={22} />
            <strong>{uploading ? 'Indexing upload...' : 'Drop files or click to upload'}</strong>
            <span>PDF, DOCX, MD, TXT, CSV (max 20 MB)</span>
          </div>

          {documents.length > 0 && (
            <div className="filter-bar">
              <span>
                {selectedDocIds.length > 0
                  ? `${selectedDocIds.length} selected for chat filter`
                  : `${documents.length} indexed document${documents.length > 1 ? 's' : ''}`}
              </span>
              <div style={{ display: 'flex', gap: '8px', alignItems: 'center' }}>
                {selectedDocIds.length > 0 && (
                  <button type="button" className="link-btn" onClick={onClearSelection}>
                    Clear
                  </button>
                )}
                <button
                  type="button"
                  className="btn-ghost btn-sm"
                  onClick={() => void onReindexWorkspace()}
                  disabled={reindexing || uploading}
                  title="Re-embed all documents with current embedding provider"
                  style={{ display: 'inline-flex', alignItems: 'center', gap: '4px', padding: '4px 8px' }}
                >
                  <RefreshCw size={12} />
                  <span>{reindexing ? 'Re-indexing...' : 'Re-index'}</span>
                </button>
              </div>
            </div>
          )}

          <div className="doc-list">
            {documents.map((doc) => {
              const checked = selectedDocIds.includes(doc.id)
              return (
                <div key={doc.id} className={`doc-card ${checked ? 'selected' : ''}`}>
                  <label className="doc-check">
                    <input
                      type="checkbox"
                      checked={checked}
                      onChange={() => onToggleDocSelection(doc.id)}
                    />
                    <div className="doc-info">
                      <span className="doc-name truncate" title={doc.filename}>
                        {doc.filename}
                      </span>
                      <span className="doc-meta">
                        {formatBytes(doc.size_bytes)} · {doc.chunk_count} chunks
                      </span>
                    </div>
                  </label>
                  <button
                    type="button"
                    className="icon-btn danger-hover"
                    onClick={() => void onDeleteDocument(doc.id)}
                    title="Delete document"
                  >
                    <Trash2 size={14} />
                  </button>
                </div>
              )
            })}
            {documents.length === 0 && (
              <p className="empty-hint">No documents uploaded to this workspace.</p>
            )}
          </div>
        </div>
      ) : (
        <div className="panel-body">
          <form className="search-form" onSubmit={runSearchTest}>
            <input
              type="text"
              placeholder="Test retrieval query..."
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
            />
            <div className="search-controls">
              <select
                value={searchMode}
                onChange={(e) => setSearchMode(e.target.value as SearchMode)}
              >
                <option value="hybrid">Hybrid (RRF)</option>
                <option value="vector">Vector only</option>
                <option value="keyword">Keyword (BM25)</option>
              </select>
              <button
                type="submit"
                className="btn-primary btn-sm"
                disabled={!workspaceId || !searchQuery.trim() || searching}
              >
                {searching ? 'Running...' : 'Search'}
              </button>
            </div>
          </form>

          {searchErr && <p className="error-text">{searchErr}</p>}

          <div className="search-results">
            {searchHits.map((hit, idx) => (
              <button
                key={hit.chunk_id}
                type="button"
                className="hit-card"
                onClick={() => onOpenChunk(hit.chunk_id)}
              >
                <div className="hit-header">
                  <strong>
                    #{idx + 1} {hit.filename}
                  </strong>
                  <span className="hit-score">score {hit.rrf_score.toFixed(4)}</span>
                </div>
                <div className="hit-scores-row">
                  {hit.vector_score !== null && <span>vec {hit.vector_score.toFixed(3)}</span>}
                  {hit.lexical_score !== null && <span>bm25 {hit.lexical_score.toFixed(3)}</span>}
                </div>
                <p className="hit-snippet">{hit.content}</p>
              </button>
            ))}
            {searchHits.length === 0 && !searching && (
              <p className="empty-hint">Run a query to inspect vector, BM25, and RRF scores.</p>
            )}
          </div>
        </div>
      )}
    </aside>
  )
}
