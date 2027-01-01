// Tiny fetch wrapper: base URL, JWT header, and a WebSocket URL helper.
const BASE = import.meta.env.VITE_API_BASE || 'http://localhost:8000'

export function wsUrl(path) {
  return BASE.replace(/^http/, 'ws') + path
}

function authHeaders() {
  const t = localStorage.getItem('token')
  return t ? { Authorization: `Bearer ${t}` } : {}
}

async function handle(r) {
  if (r.status === 401) {
    localStorage.removeItem('token')
    throw new Error('unauthorized')
  }
  if (!r.ok) throw new Error(await r.text())
  return r.json()
}

export async function apiGet(path) {
  return handle(await fetch(BASE + path, { headers: { ...authHeaders() } }))
}

export async function apiPost(path, { params, json } = {}) {
  return apiSend('POST', path, { params, json })
}

export async function apiPut(path, json) {
  return apiSend('PUT', path, { json })
}

// Multipart upload (audio import). Content-Type is set by the browser (boundary included).
export async function apiUpload(path, file) {
  const fd = new FormData()
  fd.append('file', file)
  const r = await fetch(BASE + path, { method: 'POST', headers: { ...authHeaders() }, body: fd })
  return handle(r)
}

export async function apiDelete(path) {
  const r = await fetch(BASE + path, { method: 'DELETE', headers: { ...authHeaders() } })
  if (r.status === 401) {
    localStorage.removeItem('token')
    throw new Error('unauthorized')
  }
  if (!r.ok) throw new Error(await r.text())
  return true
}

async function apiSend(method, path, { params, json } = {}) {
  const url = new URL(BASE + path)
  if (params) Object.entries(params).forEach(([k, v]) => url.searchParams.set(k, v))
  const opts = { method, headers: { ...authHeaders() } }
  if (json) {
    opts.headers['Content-Type'] = 'application/json'
    opts.body = JSON.stringify(json)
  }
  return handle(await fetch(url, opts))
}

// Fetch an authenticated binary endpoint (PDF/CSV) and trigger a browser download.
export async function downloadFile(path, filename) {
  const r = await fetch(BASE + path, { headers: { ...authHeaders() } })
  if (!r.ok) throw new Error(await r.text())
  const blob = await r.blob()
  const url = URL.createObjectURL(blob)
  const a = document.createElement('a')
  a.href = url
  a.download = filename || ''
  document.body.appendChild(a)
  a.click()
  a.remove()
  URL.revokeObjectURL(url)
}

export async function login(username, password) {
  const r = await fetch(BASE + '/auth/login', {
    method: 'POST',
    body: new URLSearchParams({ username, password }),
  })
  if (!r.ok) throw new Error('Identifiants invalides')
  const data = await r.json()
  localStorage.setItem('token', data.access_token)
  localStorage.setItem('role', data.role || 'admin')
  localStorage.setItem('displayName', data.name || username)
  return data
}

export { BASE }
