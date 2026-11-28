import { FileSearch, X } from 'lucide-react'

import type { ChunkDetail, Citation } from '../types.ts'

interface CitationDrawerProps {
  citation: Citation | null
  chunkDetail: ChunkDetail | null
  loading: boolean
  onClose: () => void
}

export function CitationDrawer({
  citation,
  chunkDetail,
  loading,
  onClose,
}: CitationDrawerProps) {
  if (!citation && !chunkDetail) return null

  const title = chunkDetail?.filename ?? citation?.filename ?? 'Chunk Inspector'
  const section = chunkDetail?.section || citation?.section || ''
  const page = chunkDetail?.page ?? citation?.page ?? null

  return (
    <div className="drawer-backdrop" onClick={onClose}>
      <section
        className="drawer-card"
        onClick={(e) => e.stopPropagation()}
        aria-label="Source excerpt detail"
      >
        <header className="drawer-header">
          <div className="drawer-title">
            <FileSearch size={17} />
            <div>
              <h3>{title}</h3>
              <span className="drawer-meta">
                {page !== null ? `Page ${page}` : ''}
                {page !== null && section ? ' · ' : ''}
                {section || 'Excerpt'}
                {chunkDetail ? ` · Chunk #${chunkDetail.chunk_index}` : ''}
              </span>
            </div>
          </div>
          <button type="button" className="icon-btn" onClick={onClose} title="Close">
            <X size={16} />
          </button>
        </header>

        {citation && (
          <div className="score-badges">
            <span className="badge">RRF: {citation.rrf_score.toFixed(5)}</span>
            {citation.vector_score !== null && (
              <span className="badge">Vector cosine: {citation.vector_score.toFixed(4)}</span>
            )}
            {citation.lexical_score !== null && (
              <span className="badge">BM25: {citation.lexical_score.toFixed(4)}</span>
            )}
          </div>
        )}

        <div className="drawer-content">
          {loading ? (
            <p className="empty-hint">Loading full chunk...</p>
          ) : (
            <pre className="chunk-pre">{chunkDetail?.content ?? citation?.excerpt ?? ''}</pre>
          )}
        </div>
      </section>
    </div>
  )
}
