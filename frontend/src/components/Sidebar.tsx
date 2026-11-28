import { useState, type FormEvent } from 'react'
import { FolderPlus, MessageSquare, Moon, Plus, Sun, Trash2 } from 'lucide-react'

import type { HealthInfo, Thread, Workspace } from '../types.ts'

interface SidebarProps {
  workspaces: Workspace[]
  activeWorkspaceId: string | null
  threads: Thread[]
  activeThreadId: string | null
  health: HealthInfo | null
  theme: 'light' | 'dark'
  onSelectWorkspace: (id: string) => void
  onCreateWorkspace: (name: string, description: string) => Promise<void>
  onDeleteWorkspace: (id: string) => Promise<void>
  onSelectThread: (id: string) => void
  onCreateThread: () => Promise<void>
  onDeleteThread: (id: string) => Promise<void>
  onToggleTheme: () => void
}

export function Sidebar({
  workspaces,
  activeWorkspaceId,
  threads,
  activeThreadId,
  health,
  theme,
  onSelectWorkspace,
  onCreateWorkspace,
  onDeleteWorkspace,
  onSelectThread,
  onCreateThread,
  onDeleteThread,
  onToggleTheme,
}: SidebarProps) {
  const [creating, setCreating] = useState(false)
  const [wsName, setWsName] = useState('')
  const [wsDesc, setWsDesc] = useState('')
  const [busy, setBusy] = useState(false)

  async function handleSubmit(e: FormEvent) {
    e.preventDefault()
    if (!wsName.trim() || busy) return
    setBusy(true)
    try {
      await onCreateWorkspace(wsName.trim(), wsDesc.trim())
      setWsName('')
      setWsDesc('')
      setCreating(false)
    } finally {
      setBusy(false)
    }
  }

  return (
    <aside className="sidebar">
      <div className="sidebar-brand">
        <div className="brand-title">
          <span className="brand-dot" />
          <span>OpenRAG</span>
        </div>
        <button
          type="button"
          className="icon-btn"
          onClick={onToggleTheme}
          title={theme === 'dark' ? 'Switch to light theme' : 'Switch to dark theme'}
        >
          {theme === 'dark' ? <Sun size={16} /> : <Moon size={16} />}
        </button>
      </div>

      <section className="sidebar-section">
        <div className="section-header">
          <span>Workspaces</span>
          <button
            type="button"
            className="icon-btn"
            onClick={() => setCreating((v) => !v)}
            title="New workspace"
          >
            <FolderPlus size={15} />
          </button>
        </div>

        {creating && (
          <form className="ws-create-form" onSubmit={handleSubmit}>
            <input
              type="text"
              placeholder="Workspace name"
              value={wsName}
              onChange={(e) => setWsName(e.target.value)}
              autoFocus
            />
            <input
              type="text"
              placeholder="Description (optional)"
              value={wsDesc}
              onChange={(e) => setWsDesc(e.target.value)}
            />
            <div className="ws-create-actions">
              <button type="submit" className="btn-primary btn-sm" disabled={busy || !wsName.trim()}>
                Create
              </button>
              <button
                type="button"
                className="btn-ghost btn-sm"
                onClick={() => setCreating(false)}
              >
                Cancel
              </button>
            </div>
          </form>
        )}

        <div className="item-list">
          {workspaces.map((ws) => (
            <div
              key={ws.id}
              className={`nav-item ${ws.id === activeWorkspaceId ? 'active' : ''}`}
              onClick={() => onSelectWorkspace(ws.id)}
              role="button"
              tabIndex={0}
              onKeyDown={(e) => e.key === 'Enter' && onSelectWorkspace(ws.id)}
            >
              <div className="nav-item-main">
                <span className="nav-item-title">{ws.name}</span>
                <span className="nav-item-meta">
                  {ws.document_count} docs · {ws.chunk_count} chunks
                </span>
              </div>
              {workspaces.length > 1 && (
                <button
                  type="button"
                  className="icon-btn danger-hover"
                  onClick={(e) => {
                    e.stopPropagation()
                    void onDeleteWorkspace(ws.id)
                  }}
                  title="Delete workspace"
                >
                  <Trash2 size={13} />
                </button>
              )}
            </div>
          ))}
        </div>
      </section>

      <section className="sidebar-section flex-grow">
        <div className="section-header">
          <span>Conversations</span>
          <button
            type="button"
            className="icon-btn"
            onClick={() => void onCreateThread()}
            disabled={!activeWorkspaceId}
            title="New conversation"
          >
            <Plus size={15} />
          </button>
        </div>

        <div className="item-list">
          {threads.map((th) => (
            <div
              key={th.id}
              className={`nav-item ${th.id === activeThreadId ? 'active' : ''}`}
              onClick={() => onSelectThread(th.id)}
              role="button"
              tabIndex={0}
              onKeyDown={(e) => e.key === 'Enter' && onSelectThread(th.id)}
            >
              <MessageSquare size={14} className="nav-icon" />
              <span className="nav-item-title truncate">{th.title}</span>
              <button
                type="button"
                className="icon-btn danger-hover"
                onClick={(e) => {
                  e.stopPropagation()
                  void onDeleteThread(th.id)
                }}
                title="Delete conversation"
              >
                <Trash2 size={13} />
              </button>
            </div>
          ))}
          {threads.length === 0 && (
            <p className="empty-hint">No conversations yet.</p>
          )}
        </div>
      </section>

      {health && (
        <footer className="sidebar-footer">
          <div className="status-pill">
            <span className="status-dot" />
            <span>
              {health.llm_provider} · {health.llm_model}
            </span>
          </div>
          <div className="status-sub">
            Embed: {health.embedding_provider} ({health.embedding_model})
          </div>
        </footer>
      )}
    </aside>
  )
}
