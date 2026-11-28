import type {
  ChatMessage,
  ChunkDetail,
  Citation,
  DocumentItem,
  HealthInfo,
  ReindexResult,
  SearchHit,
  SearchMode,
  Thread,
  Workspace,
} from './types.ts'

const API_KEY_STORAGE = 'openrag_api_key'

export function getStoredApiKey(): string {
  return sessionStorage.getItem(API_KEY_STORAGE) ?? ''
}

export function setStoredApiKey(key: string): void {
  const clean = key.trim()
  if (clean) {
    sessionStorage.setItem(API_KEY_STORAGE, clean)
  } else {
    sessionStorage.removeItem(API_KEY_STORAGE)
  }
}

export class ApiError extends Error {
  status: number

  constructor(status: number, message: string) {
    super(message)
    this.status = status
  }
}

function authHeaders(extra?: Record<string, string>): Record<string, string> {
  const headers: Record<string, string> = { ...(extra ?? {}) }
  const key = getStoredApiKey()
  if (key) {
    headers['X-API-Key'] = key
  }
  return headers
}

async function requestJson<T>(path: string, init: RequestInit = {}): Promise<T> {
  const headers = authHeaders(
    init.body instanceof FormData
      ? (init.headers as Record<string, string> | undefined)
      : { 'Content-Type': 'application/json', ...(init.headers as Record<string, string> | undefined) },
  )
  const resp = await fetch(path, { ...init, headers })
  if (!resp.ok) {
    let detail = `${resp.status} ${resp.statusText}`
    try {
      const payload = (await resp.json()) as { detail?: string }
      if (payload.detail) {
        detail = payload.detail
      }
    } catch {
      // ignore non-json error body
    }
    throw new ApiError(resp.status, detail)
  }
  if (resp.status === 204) {
    return undefined as T
  }
  return (await resp.json()) as T
}

export const api = {
  health: () => requestJson<HealthInfo>('/api/health'),

  listWorkspaces: () => requestJson<Workspace[]>('/api/workspaces'),
  createWorkspace: (data: { name: string; description: string; system_prompt?: string }) =>
    requestJson<Workspace>('/api/workspaces', {
      method: 'POST',
      body: JSON.stringify(data),
    }),
  deleteWorkspace: (workspaceId: string) =>
    requestJson<void>(`/api/workspaces/${workspaceId}`, { method: 'DELETE' }),

  listDocuments: (workspaceId: string) =>
    requestJson<DocumentItem[]>(`/api/workspaces/${workspaceId}/documents`),
  uploadDocument: (workspaceId: string, file: File) => {
    const form = new FormData()
    form.append('file', file)
    return requestJson<DocumentItem>(`/api/workspaces/${workspaceId}/documents`, {
      method: 'POST',
      body: form,
    })
  },
  deleteDocument: (workspaceId: string, documentId: string) =>
    requestJson<void>(`/api/workspaces/${workspaceId}/documents/${documentId}`, {
      method: 'DELETE',
    }),

  searchWorkspace: (
    workspaceId: string,
    body: { query: string; mode: SearchMode; top_k: number; document_ids?: string[] | null },
  ) =>
    requestJson<{ query: string; mode: SearchMode; hits: SearchHit[] }>(
      `/api/workspaces/${workspaceId}/search`,
      { method: 'POST', body: JSON.stringify(body) },
    ),
  reindexWorkspace: (workspaceId: string) =>
    requestJson<ReindexResult>(`/api/workspaces/${workspaceId}/reindex`, { method: 'POST' }),

  listThreads: (workspaceId: string) =>
    requestJson<Thread[]>(`/api/workspaces/${workspaceId}/threads`),
  createThread: (workspaceId: string, title = 'New conversation') =>
    requestJson<Thread>(`/api/workspaces/${workspaceId}/threads`, {
      method: 'POST',
      body: JSON.stringify({ title }),
    }),
  deleteThread: (threadId: string) =>
    requestJson<void>(`/api/threads/${threadId}`, { method: 'DELETE' }),

  listMessages: (threadId: string) =>
    requestJson<ChatMessage[]>(`/api/threads/${threadId}/messages`),

  getChunk: (chunkId: string) => requestJson<ChunkDetail>(`/api/chunks/${chunkId}`),
}

export async function streamChat(
  threadId: string,
  payload: {
    message: string
    mode: SearchMode
    top_k: number
    document_ids: string[] | null
  },
  callbacks: {
    signal?: AbortSignal
    onCitations: (citations: Citation[]) => void
    onDelta: (text: string) => void
    onDone: (message: ChatMessage) => void
    onError: (detail: string) => void
  },
): Promise<void> {
  const resp = await fetch(`/api/threads/${threadId}/chat`, {
    method: 'POST',
    headers: authHeaders({ 'Content-Type': 'application/json' }),
    body: JSON.stringify(payload),
    signal: callbacks.signal,
  })
  if (!resp.ok || !resp.body) {
    let detail = `Chat failed (${resp.status})`
    try {
      const errJson = (await resp.json()) as { detail?: string }
      if (errJson.detail) detail = errJson.detail
    } catch {
      // ignore
    }
    throw new ApiError(resp.status, detail)
  }

  const reader = resp.body.getReader()
  const decoder = new TextDecoder()
  let buffer = ''

  while (true) {
    const { done, value } = await reader.read()
    if (done) break
    buffer += decoder.decode(value, { stream: true })

    let boundary = buffer.indexOf('\n\n')
    while (boundary !== -1) {
      const rawEvent = buffer.slice(0, boundary)
      buffer = buffer.slice(boundary + 2)

      let eventType = 'message'
      const dataLines: string[] = []
      for (const line of rawEvent.split('\n')) {
        if (line.startsWith('event:')) {
          eventType = line.slice(6).trim()
        } else if (line.startsWith('data:')) {
          dataLines.push(line.slice(5).trim())
        }
      }

      if (dataLines.length > 0) {
        const parsed = JSON.parse(dataLines.join('\n'))
        if (eventType === 'citations') {
          callbacks.onCitations(parsed as Citation[])
        } else if (eventType === 'delta') {
          callbacks.onDelta((parsed as { text: string }).text)
        } else if (eventType === 'done') {
          callbacks.onDone(parsed as ChatMessage)
        } else if (eventType === 'error') {
          callbacks.onError((parsed as { detail: string }).detail)
        }
      }
      boundary = buffer.indexOf('\n\n')
    }
  }
}
