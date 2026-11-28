import { Fragment, useEffect, useRef, useState, type FormEvent, type ReactNode } from 'react'
import { BookOpen, Send, Square, X } from 'lucide-react'

import type { ChatMessage, Citation, DocumentItem, SearchMode, Workspace } from '../types.ts'

interface ChatStageProps {
  workspace: Workspace | null
  documents: DocumentItem[]
  selectedDocIds: string[]
  messages: ChatMessage[]
  streamingText: string
  streamingCitations: Citation[]
  isStreaming: boolean
  mode: SearchMode
  onModeChange: (mode: SearchMode) => void
  onSendMessage: (text: string) => Promise<void>
  onStopStreaming: () => void
  onSelectCitation: (citation: Citation) => void
  onClearDocFilter: () => void
}

function renderInline(
  text: string,
  citations: Citation[],
  onSelectCitation: (citation: Citation) => void,
): ReactNode[] {
  const tokens = text.split(/(\[\d+\]|`[^`]+`|\*\*[^*]+\*\*)/g)
  return tokens.map((tok, idx) => {
    const citMatch = /^\[(\d+)\]$/.exec(tok)
    if (citMatch) {
      const num = Number(citMatch[1])
      const found = citations.find((c) => c.index === num)
      if (found) {
        return (
          <button
            key={idx}
            type="button"
            className="citation-chip"
            onClick={() => onSelectCitation(found)}
            title={`${found.filename}${found.section ? ` — ${found.section}` : ''}`}
          >
            [{num}]
          </button>
        )
      }
      return <span key={idx} className="citation-muted">{tok}</span>
    }
    if (tok.startsWith('`') && tok.endsWith('`') && tok.length >= 2) {
      return <code key={idx} className="inline-code">{tok.slice(1, -1)}</code>
    }
    if (tok.startsWith('**') && tok.endsWith('**') && tok.length >= 4) {
      return <strong key={idx}>{tok.slice(2, -2)}</strong>
    }
    return <Fragment key={idx}>{tok}</Fragment>
  })
}

function RichContent({
  content,
  citations,
  onSelectCitation,
}: {
  content: string
  citations: Citation[]
  onSelectCitation: (c: Citation) => void
}) {
  const blocks = content.split(/(```[\s\S]*?```)/g)
  return (
    <div className="rich-text">
      {blocks.map((block, bIdx) => {
        if (block.startsWith('```') && block.endsWith('```')) {
          const inner = block.slice(3, -3)
          const nl = inner.indexOf('\n')
          const code = nl === -1 ? inner : inner.slice(nl + 1)
          return (
            <pre key={bIdx} className="code-block">
              <code>{code}</code>
            </pre>
          )
        }
        return block.split('\n').map((line, lIdx) => {
          const key = `${bIdx}-${lIdx}`
          if (!line.trim()) return <div key={key} className="line-gap" />
          if (line.startsWith('### ')) {
            return <h4 key={key}>{renderInline(line.slice(4), citations, onSelectCitation)}</h4>
          }
          if (line.startsWith('## ')) {
            return <h3 key={key}>{renderInline(line.slice(3), citations, onSelectCitation)}</h3>
          }
          if (line.startsWith('- ') || line.startsWith('* ')) {
            return (
              <div key={key} className="bullet-row">
                <span className="bullet-dot">•</span>
                <span>{renderInline(line.slice(2), citations, onSelectCitation)}</span>
              </div>
            )
          }
          return <p key={key}>{renderInline(line, citations, onSelectCitation)}</p>
        })
      })}
    </div>
  )
}

export function ChatStage({
  workspace,
  documents,
  selectedDocIds,
  messages,
  streamingText,
  streamingCitations,
  isStreaming,
  mode,
  onModeChange,
  onSendMessage,
  onStopStreaming,
  onSelectCitation,
  onClearDocFilter,
}: ChatStageProps) {
  const [input, setInput] = useState('')
  const bottomRef = useRef<HTMLDivElement>(null)

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [messages.length, streamingText])

  async function handleSubmit(e: FormEvent) {
    e.preventDefault()
    const trimmed = input.trim()
    if (!trimmed || isStreaming) return
    setInput('')
    await onSendMessage(trimmed)
  }

  const scopedDocs = documents.filter((d) => selectedDocIds.includes(d.id))

  return (
    <main className="chat-stage">
      <header className="stage-header">
        <div>
          <h1>{workspace ? workspace.name : 'Select a Workspace'}</h1>
          {workspace?.description && <p className="stage-sub">{workspace.description}</p>}
        </div>

        <div className="mode-toggle" role="group" aria-label="Retrieval mode">
          {(['hybrid', 'vector', 'keyword'] as SearchMode[]).map((m) => (
            <button
              key={m}
              type="button"
              className={`mode-btn ${mode === m ? 'active' : ''}`}
              onClick={() => onModeChange(m)}
            >
              {m === 'hybrid' ? 'Hybrid (RRF)' : m === 'vector' ? 'Vector' : 'Keyword (BM25)'}
            </button>
          ))}
        </div>
      </header>

      {scopedDocs.length > 0 && (
        <div className="scope-banner">
          <span>
            Scoped to {scopedDocs.length} document{scopedDocs.length > 1 ? 's' : ''}:{' '}
            {scopedDocs.map((d) => d.filename).join(', ')}
          </span>
          <button type="button" className="icon-btn" onClick={onClearDocFilter} title="Clear filter">
            <X size={14} />
          </button>
        </div>
      )}

      <div className="timeline">
        {messages.length === 0 && !isStreaming && (
          <div className="empty-stage">
            <BookOpen size={36} className="empty-icon" />
            <h2>Ask your workspace documents</h2>
            <p>
              Upload PDF, DOCX, Markdown, TXT, or CSV files on the right panel, then ask a question
              below. Every answer cites exact retrieved chunks with inspectable Hybrid/BM25/Vector
              scores.
            </p>
          </div>
        )}

        {messages.map((msg) => (
          <article key={msg.id} className={`msg-row msg-${msg.role}`}>
            <div className="msg-bubble">
              {msg.role === 'assistant' ? (
                <RichContent
                  content={msg.content}
                  citations={msg.citations}
                  onSelectCitation={onSelectCitation}
                />
              ) : (
                <p className="user-text">{msg.content}</p>
              )}

              {msg.role === 'assistant' && msg.citations.length > 0 && (
                <div className="citations-strip">
                  {msg.citations.map((cit) => (
                    <button
                      key={cit.chunk_id}
                      type="button"
                      className="source-pill"
                      onClick={() => onSelectCitation(cit)}
                    >
                      <span className="source-idx">[{cit.index}]</span>
                      <span className="truncate">{cit.filename}</span>
                      {cit.page !== null && <span className="source-page">p.{cit.page}</span>}
                    </button>
                  ))}
                </div>
              )}
            </div>
          </article>
        ))}

        {isStreaming && (
          <article className="msg-row msg-assistant">
            <div className="msg-bubble">
              <RichContent
                content={streamingText || 'Searching workspace...'}
                citations={streamingCitations}
                onSelectCitation={onSelectCitation}
              />
              {streamingCitations.length > 0 && (
                <div className="citations-strip">
                  {streamingCitations.map((cit) => (
                    <button
                      key={cit.chunk_id}
                      type="button"
                      className="source-pill"
                      onClick={() => onSelectCitation(cit)}
                    >
                      <span className="source-idx">[{cit.index}]</span>
                      <span className="truncate">{cit.filename}</span>
                    </button>
                  ))}
                </div>
              )}
            </div>
          </article>
        )}
        <div ref={bottomRef} />
      </div>

      <form className="composer" onSubmit={handleSubmit}>
        <textarea
          rows={2}
          placeholder={
            workspace
              ? 'Ask a question about the documents in this workspace...'
              : 'Create a workspace first'
          }
          value={input}
          onChange={(e) => setInput(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === 'Enter' && !e.shiftKey) {
              e.preventDefault()
              void handleSubmit(e)
            }
          }}
          disabled={!workspace || isStreaming}
        />
        {isStreaming ? (
          <button
            type="button"
            className="btn-danger composer-btn"
            onClick={onStopStreaming}
            title="Stop streaming"
          >
            <Square size={16} />
          </button>
        ) : (
          <button
            type="submit"
            className="btn-primary composer-btn"
            disabled={!workspace || !input.trim()}
            title="Send message"
          >
            <Send size={16} />
          </button>
        )}
      </form>
    </main>
  )
}
