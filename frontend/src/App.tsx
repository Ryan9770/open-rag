import { useEffect, useRef, useState, type FormEvent } from 'react'
import { KeyRound } from 'lucide-react'

import { api, ApiError, getStoredApiKey, setStoredApiKey, streamChat } from './api.ts'
import { ChatStage } from './components/ChatStage.tsx'
import { CitationDrawer } from './components/CitationDrawer.tsx'
import { DocumentPanel } from './components/DocumentPanel.tsx'
import { Sidebar } from './components/Sidebar.tsx'
import type {
  ChatMessage,
  ChunkDetail,
  Citation,
  DocumentItem,
  HealthInfo,
  SearchMode,
  Thread,
  Workspace,
} from './types.ts'

export default function App() {
  const [theme, setTheme] = useState<'light' | 'dark'>(() => {
    return window.matchMedia?.('(prefers-color-scheme: dark)').matches ? 'dark' : 'light'
  })
  const [health, setHealth] = useState<HealthInfo | null>(null)
  const [authPrompt, setAuthPrompt] = useState(false)
  const [apiKeyInput, setApiKeyInput] = useState('')
  const [bannerError, setBannerError] = useState('')

  const [workspaces, setWorkspaces] = useState<Workspace[]>([])
  const [activeWorkspaceId, setActiveWorkspaceId] = useState<string | null>(null)
  const [documents, setDocuments] = useState<DocumentItem[]>([])
  const [selectedDocIds, setSelectedDocIds] = useState<string[]>([])
  const [threads, setThreads] = useState<Thread[]>([])
  const [activeThreadId, setActiveThreadId] = useState<string | null>(null)
  const [messages, setMessages] = useState<ChatMessage[]>([])

  const [mode, setMode] = useState<SearchMode>('hybrid')
  const [uploading, setUploading] = useState(false)
  const [reindexing, setReindexing] = useState(false)
  const [isStreaming, setIsStreaming] = useState(false)
  const [streamingText, setStreamingText] = useState('')
  const [streamingCitations, setStreamingCitations] = useState<Citation[]>([])
  const abortRef = useRef<AbortController | null>(null)

  const [selectedCitation, setSelectedCitation] = useState<Citation | null>(null)
  const [chunkDetail, setChunkDetail] = useState<ChunkDetail | null>(null)
  const [loadingChunk, setLoadingChunk] = useState(false)

  useEffect(() => {
    document.documentElement.dataset.theme = theme
  }, [theme])

  async function bootstrap() {
    try {
      const h = await api.health()
      setHealth(h)
      if (h.auth_required && !getStoredApiKey()) {
        setAuthPrompt(true)
        return
      }
      await loadWorkspaces()
    } catch (err) {
      if (err instanceof ApiError && err.status === 401) {
        setAuthPrompt(true)
      } else {
        setBannerError(err instanceof Error ? err.message : 'Failed to connect to backend.')
      }
    }
  }

  async function loadWorkspaces(preferId?: string) {
    let wsList = await api.listWorkspaces()
    if (wsList.length === 0) {
      const created = await api.createWorkspace({
        name: 'General Knowledge Base',
        description: 'Default workspace',
      })
      wsList = [created]
    }
    setWorkspaces(wsList)
    const nextId = preferId && wsList.some((w) => w.id === preferId) ? preferId : wsList[0].id
    setActiveWorkspaceId(nextId)
  }

  useEffect(() => {
    void bootstrap()
  }, [])

  useEffect(() => {
    if (!activeWorkspaceId) return
    const wsId = activeWorkspaceId
    setSelectedDocIds([])
    void (async () => {
      try {
        const [docs, ths] = await Promise.all([
          api.listDocuments(wsId),
          api.listThreads(wsId),
        ])
        setDocuments(docs)
        if (ths.length === 0) {
          const created = await api.createThread(wsId)
          setThreads([created])
          setActiveThreadId(created.id)
        } else {
          setThreads(ths)
          setActiveThreadId((prev) => (prev && ths.some((t) => t.id === prev) ? prev : ths[0].id))
        }
      } catch (err) {
        setBannerError(err instanceof Error ? err.message : 'Failed to load workspace data.')
      }
    })()
  }, [activeWorkspaceId])

  useEffect(() => {
    if (!activeThreadId) {
      setMessages([])
      return
    }
    void (async () => {
      try {
        const msgs = await api.listMessages(activeThreadId)
        setMessages(msgs)
      } catch (err) {
        setBannerError(err instanceof Error ? err.message : 'Failed to load messages.')
      }
    })()
  }, [activeThreadId])

  async function handleUnlock(e: FormEvent) {
    e.preventDefault()
    setStoredApiKey(apiKeyInput)
    setAuthPrompt(false)
    setBannerError('')
    await bootstrap()
  }

  async function handleCreateWorkspace(name: string, description: string) {
    const created = await api.createWorkspace({ name, description })
    await loadWorkspaces(created.id)
  }

  async function handleDeleteWorkspace(id: string) {
    await api.deleteWorkspace(id)
    await loadWorkspaces()
  }

  async function handleCreateThread() {
    if (!activeWorkspaceId) return
    const created = await api.createThread(activeWorkspaceId)
    setThreads((prev) => [created, ...prev])
    setActiveThreadId(created.id)
  }

  async function handleDeleteThread(id: string) {
    await api.deleteThread(id)
    const remaining = threads.filter((t) => t.id !== id)
    if (remaining.length === 0 && activeWorkspaceId) {
      const fresh = await api.createThread(activeWorkspaceId)
      setThreads([fresh])
      setActiveThreadId(fresh.id)
    } else {
      setThreads(remaining)
      if (activeThreadId === id) {
        setActiveThreadId(remaining[0]?.id ?? null)
      }
    }
  }

  async function handleUploadFiles(files: File[]) {
    if (!activeWorkspaceId) return
    setUploading(true)
    setBannerError('')
    try {
      for (const file of files) {
        await api.uploadDocument(activeWorkspaceId, file)
      }
      const [docs, wsList] = await Promise.all([
        api.listDocuments(activeWorkspaceId),
        api.listWorkspaces(),
      ])
      setDocuments(docs)
      setWorkspaces(wsList)
    } catch (err) {
      setBannerError(err instanceof Error ? err.message : 'Upload failed.')
    } finally {
      setUploading(false)
    }
  }

  async function handleDeleteDocument(docId: string) {
    if (!activeWorkspaceId) return
    await api.deleteDocument(activeWorkspaceId, docId)
    setSelectedDocIds((prev) => prev.filter((id) => id !== docId))
    const [docs, wsList] = await Promise.all([
      api.listDocuments(activeWorkspaceId),
      api.listWorkspaces(),
    ])
    setDocuments(docs)
    setWorkspaces(wsList)
  }

  async function handleReindexWorkspace() {
    if (!activeWorkspaceId || reindexing) return
    setReindexing(true)
    setBannerError('')
    try {
      await api.reindexWorkspace(activeWorkspaceId)
      const [docs, wsList] = await Promise.all([
        api.listDocuments(activeWorkspaceId),
        api.listWorkspaces(),
      ])
      setDocuments(docs)
      setWorkspaces(wsList)
    } catch (err) {
      setBannerError(err instanceof Error ? err.message : 'Re-index failed.')
    } finally {
      setReindexing(false)
    }
  }

  async function handleSendMessage(text: string) {
    if (!activeWorkspaceId || !activeThreadId) return
    setBannerError('')
    const tempUserMsg: ChatMessage = {
      id: `temp-${Date.now()}`,
      thread_id: activeThreadId,
      role: 'user',
      content: text,
      citations: [],
      created_at: new Date().toISOString(),
    }
    setMessages((prev) => [...prev, tempUserMsg])
    setIsStreaming(true)
    setStreamingText('')
    setStreamingCitations([])

    const controller = new AbortController()
    abortRef.current = controller

    try {
      await streamChat(
        activeThreadId,
        {
          message: text,
          mode,
          top_k: 6,
          document_ids: selectedDocIds.length > 0 ? selectedDocIds : null,
        },
        {
          signal: controller.signal,
          onCitations: (cits) => setStreamingCitations(cits),
          onDelta: (delta) => setStreamingText((prev) => prev + delta),
          onDone: (savedMsg) => {
            setMessages((prev) => [...prev, savedMsg])
            setStreamingText('')
            setStreamingCitations([])
          },
          onError: (detail) => setBannerError(detail),
        },
      )
      const updatedThreads = await api.listThreads(activeWorkspaceId)
      setThreads(updatedThreads)
    } catch (err) {
      if ((err as Error).name !== 'AbortError') {
        setBannerError(err instanceof Error ? err.message : 'Streaming failed.')
      }
    } finally {
      abortRef.current = null
      setIsStreaming(false)
    }
  }

  async function inspectCitation(cit: Citation) {
    setSelectedCitation(cit)
    setChunkDetail(null)
    setLoadingChunk(true)
    try {
      const detail = await api.getChunk(cit.chunk_id)
      setChunkDetail(detail)
    } catch (err) {
      setBannerError(err instanceof Error ? err.message : 'Failed to load source chunk.')
    } finally {
      setLoadingChunk(false)
    }
  }

  async function openChunkById(chunkId: string) {
    setSelectedCitation(null)
    setChunkDetail(null)
    setLoadingChunk(true)
    try {
      const detail = await api.getChunk(chunkId)
      setChunkDetail(detail)
    } catch (err) {
      setBannerError(err instanceof Error ? err.message : 'Failed to load chunk.')
    } finally {
      setLoadingChunk(false)
    }
  }

  const activeWorkspace = workspaces.find((w) => w.id === activeWorkspaceId) ?? null

  return (
    <div className="app-root">
      {bannerError && (
        <div className="error-banner">
          <span>{bannerError}</span>
          <button type="button" className="link-btn" onClick={() => setBannerError('')}>
            Dismiss
          </button>
        </div>
      )}

      <div className="workspace-grid">
        <Sidebar
          workspaces={workspaces}
          activeWorkspaceId={activeWorkspaceId}
          threads={threads}
          activeThreadId={activeThreadId}
          health={health}
          theme={theme}
          onSelectWorkspace={setActiveWorkspaceId}
          onCreateWorkspace={handleCreateWorkspace}
          onDeleteWorkspace={handleDeleteWorkspace}
          onSelectThread={setActiveThreadId}
          onCreateThread={handleCreateThread}
          onDeleteThread={handleDeleteThread}
          onToggleTheme={() => setTheme((t) => (t === 'dark' ? 'light' : 'dark'))}
        />

        <ChatStage
          workspace={activeWorkspace}
          documents={documents}
          selectedDocIds={selectedDocIds}
          messages={messages}
          streamingText={streamingText}
          streamingCitations={streamingCitations}
          isStreaming={isStreaming}
          mode={mode}
          onModeChange={setMode}
          onSendMessage={handleSendMessage}
          onStopStreaming={() => abortRef.current?.abort()}
          onSelectCitation={(cit) => void inspectCitation(cit)}
          onClearDocFilter={() => setSelectedDocIds([])}
        />

        <DocumentPanel
          workspaceId={activeWorkspaceId}
          documents={documents}
          selectedDocIds={selectedDocIds}
          uploading={uploading}
          reindexing={reindexing}
          onUploadFiles={handleUploadFiles}
          onDeleteDocument={handleDeleteDocument}
          onReindexWorkspace={handleReindexWorkspace}
          onToggleDocSelection={(id) =>
            setSelectedDocIds((prev) =>
              prev.includes(id) ? prev.filter((x) => x !== id) : [...prev, id],
            )
          }
          onClearSelection={() => setSelectedDocIds([])}
          onOpenChunk={(chunkId) => void openChunkById(chunkId)}
        />
      </div>

      <CitationDrawer
        citation={selectedCitation}
        chunkDetail={chunkDetail}
        loading={loadingChunk}
        onClose={() => {
          setSelectedCitation(null)
          setChunkDetail(null)
        }}
      />

      {authPrompt && (
        <div className="drawer-backdrop">
          <form className="auth-modal" onSubmit={handleUnlock}>
            <div className="auth-title">
              <KeyRound size={20} />
              <h2>API Key Required</h2>
            </div>
            <p>This OpenRAG server enforces `APP_API_KEY`. Enter your key to continue.</p>
            <input
              type="password"
              placeholder="Enter APP_API_KEY"
              value={apiKeyInput}
              onChange={(e) => setApiKeyInput(e.target.value)}
              autoFocus
            />
            <button type="submit" className="btn-primary" disabled={!apiKeyInput.trim()}>
              Unlock
            </button>
          </form>
        </div>
      )}
    </div>
  )
}
