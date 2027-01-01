import { useEffect, useMemo, useRef, useState } from 'react'
import { Link, useNavigate } from 'react-router-dom'
import * as api from '../api.js'
import Icon from './Icon.jsx'
import EmotionBadge from './EmotionBadge.jsx'
import StatusBadge from './StatusBadge.jsx'
import Skeleton from './Skeleton.jsx'

const fmtDur = (s) =>
  s == null ? '—' : `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, '0')}`

const relTime = (iso) => {
  if (!iso) return '—'
  const diff = (Date.now() - new Date(iso).getTime()) / 1000
  if (diff < 3600) return `il y a ${Math.max(1, Math.floor(diff / 60))} min`
  if (diff < 86400) return `il y a ${Math.floor(diff / 3600)} h`
  return new Date(iso).toLocaleDateString('fr-FR')
}

const iconTone = (c) => {
  if (c.status === 'error') return 'bg-error-container/40 text-error'
  if (c.dominant_emotion === 'Negative') return 'bg-error-container/40 text-error'
  if (c.dominant_emotion === 'Positive') return 'bg-emerald-100 text-emerald-600'
  return 'bg-primary/10 text-primary'
}

// The global "Historique des appels" — every call across every agent, with the same triage tools
// as the per-agent view. This is the real call-history browse path (the sidebar used to lead here
// but showed the agent list instead).
export default function AllCalls() {
  const [calls, setCalls] = useState(null)
  const [q, setQ] = useState('')
  const [emotion, setEmotion] = useState('')
  const [status, setStatus] = useState('')
  const [category, setCategory] = useState('')
  const [agentId, setAgentId] = useState('')
  const [date, setDate] = useState('')          // YYYY-MM-DD (native date input)
  const [reviewOnly, setReviewOnly] = useState(false)
  const [bulkBusy, setBulkBusy] = useState(false)
  const [uploadBusy, setUploadBusy] = useState(false)
  const [uploadErr, setUploadErr] = useState('')
  const [page, setPage] = useState(1)
  const fileRef = useRef(null)
  const nav = useNavigate()
  const PAGE_SIZE = 12

  const load = () => api.apiGet('/calls').then(setCalls).catch(() => setCalls([]))
  useEffect(() => { load() }, [])

  // While any call is being analyzed (e.g. after a bulk run), poll so statuses/verdicts update live.
  useEffect(() => {
    if (!calls || !calls.some((c) => c.status === 'analyzing')) return
    const t = setInterval(() => api.apiGet('/calls').then(setCalls).catch(() => {}), 4000)
    return () => clearInterval(t)
  }, [calls])

  const analyzeNew = async () => {
    setBulkBusy(true)
    try {
      // Fast core-only triage of the whole backlog (jobs still run one at a time on the GPU).
      await api.apiPost('/calls/analyze-new', { params: { with_xai: false, with_report: false } })
      await load()
    } finally {
      setBulkBusy(false)
    }
  }

  // Import an audio file from the supervisor's machine → new call, then open its page.
  const uploadAudio = async (file) => {
    if (!file) return
    setUploadBusy(true)
    setUploadErr('')
    try {
      const call = await api.apiUpload('/calls/upload', file)
      nav(`/calls/${call.id}`)
    } catch (e) {
      setUploadErr(String(e.message || e).replace(/^{.*"detail":"?|"?}$/g, '') || 'Import impossible.')
    } finally {
      setUploadBusy(false)
      if (fileRef.current) fileRef.current.value = ''
    }
  }

  // Category options = the fixed taxonomy values actually present in the data.
  const categories = useMemo(
    () => [...new Set((calls || []).map((c) => c.category).filter(Boolean))].sort(),
    [calls],
  )

  // Agent options = the agents that actually have calls in the list.
  const agents = useMemo(() => {
    const map = new Map()
    for (const c of calls || []) {
      if (c.agent_id != null && !map.has(c.agent_id)) map.set(c.agent_id, c.agent_name || `#${c.agent_id}`)
    }
    return [...map.entries()].sort((a, b) => a[1].localeCompare(b[1]))
  }, [calls])

  // Local calendar day of a call, as YYYY-MM-DD (to compare with the date input).
  const localDay = (iso) => {
    if (!iso) return null
    const d = new Date(iso)
    return `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, '0')}-${String(d.getDate()).padStart(2, '0')}`
  }

  const filtered = useMemo(() => {
    if (!calls) return []
    const needle = q.trim().toLowerCase()
    return calls.filter((c) => {
      if (emotion && c.dominant_emotion !== emotion) return false
      if (status && c.status !== status) return false
      if (category && c.category !== category) return false
      if (agentId && String(c.agent_id) !== agentId) return false
      if (date && localDay(c.started_at) !== date) return false
      if (reviewOnly && !c.review_worthy) return false
      if (needle) {
        const hay = `#${c.id} ${c.agent_name || ''} ${c.audio_path || ''}`.toLowerCase()
        if (!hay.includes(needle)) return false
      }
      return true
    })
  }, [calls, q, emotion, status, category, agentId, date, reviewOnly])

  // Reset to the first page whenever the filters change the result set.
  useEffect(() => { setPage(1) }, [q, emotion, status, category, agentId, date, reviewOnly])

  if (!calls)
    return (
      <div className="space-y-5">
        <div>
          <Skeleton className="h-7 w-64" />
          <Skeleton className="h-4 w-80 mt-2" />
        </div>
        <div className="card p-5 space-y-3">
          {Array.from({ length: 6 }).map((_, i) => (
            <div key={i} className="flex items-center gap-3">
              <Skeleton className="h-9 w-9 rounded-full" />
              <Skeleton className="h-4 flex-1" />
              <Skeleton className="h-4 w-20" />
              <Skeleton className="h-4 w-16" />
            </div>
          ))}
        </div>
      </div>
    )
  const reviewCount = calls.filter((c) => c.review_worthy).length
  const newCount = calls.filter((c) => c.status === 'new').length
  const pageCount = Math.max(1, Math.ceil(filtered.length / PAGE_SIZE))
  const safePage = Math.min(page, pageCount)
  const start = (safePage - 1) * PAGE_SIZE
  const paged = filtered.slice(start, start + PAGE_SIZE)

  return (
    <div className="space-y-5">
      <div className="flex items-start justify-between gap-3 flex-wrap">
        <div>
          <h1 className="text-2xl font-semibold text-on-surface">Historique des appels</h1>
          <p className="text-sm text-on-surface-variant mt-0.5">
            Tous les appels, tous conseillers confondus.
          </p>
        </div>
        <div className="flex items-center gap-2 flex-wrap">
          <input
            ref={fileRef}
            type="file"
            accept=".wav,.mp3,.ogg,.flac,.m4a,audio/*"
            className="hidden"
            onChange={(e) => uploadAudio(e.target.files?.[0])}
          />
          <button
            onClick={() => fileRef.current?.click()}
            disabled={uploadBusy}
            className="btn btn-soft"
            title="Importer un fichier audio depuis votre ordinateur (wav, mp3, ogg, flac, m4a)"
          >
            <Icon name="upload_file" className="text-[18px]" />
            {uploadBusy ? 'Import…' : 'Importer un audio'}
          </button>
          {newCount > 0 && (
            <button
              onClick={analyzeNew}
              disabled={bulkBusy}
              className="btn-primary"
              title="Lancer une analyse rapide (cœur) sur tous les appels non analysés"
            >
              <Icon name="bolt" className="text-[18px]" />
              {bulkBusy ? 'Mise en file…' : `Analyser les nouveaux (${newCount})`}
            </button>
          )}
        </div>
      </div>
      {uploadErr && <p className="text-xs text-error">{uploadErr}</p>}

      {/* Triage toolbar */}
      <div className="flex flex-wrap items-center gap-2.5">
        <div className="relative flex-1 min-w-[200px]">
          <span className="absolute left-3 top-1/2 -translate-y-1/2 text-on-surface-variant pointer-events-none">
            <Icon name="search" className="text-[18px]" />
          </span>
          <input
            className="input pl-9"
            placeholder="Rechercher (n°, conseiller, fichier)…"
            value={q}
            onChange={(e) => setQ(e.target.value)}
          />
        </div>
        <select className="input w-auto" value={emotion} onChange={(e) => setEmotion(e.target.value)}>
          <option value="">Toutes émotions</option>
          <option value="Negative">Négatif</option>
          <option value="Neutral">Neutre</option>
          <option value="Positive">Positif</option>
        </select>
        <select className="input w-auto" value={status} onChange={(e) => setStatus(e.target.value)}>
          <option value="">Tous statuts</option>
          <option value="new">Nouveau</option>
          <option value="analyzing">En analyse</option>
          <option value="analyzed">Analysé</option>
          <option value="error">Erreur</option>
        </select>
        {categories.length > 0 && (
          <select className="input w-auto" value={category} onChange={(e) => setCategory(e.target.value)}>
            <option value="">Toutes catégories</option>
            {categories.map((cat) => (
              <option key={cat} value={cat}>{cat}</option>
            ))}
          </select>
        )}
        <select className="input w-auto" value={agentId} onChange={(e) => setAgentId(e.target.value)}>
          <option value="">Tous conseillers</option>
          {agents.map(([id, name]) => (
            <option key={id} value={String(id)}>{name}</option>
          ))}
        </select>
        <input
          type="date"
          className="input w-auto"
          value={date}
          onChange={(e) => setDate(e.target.value)}
          title="Filtrer par date d'appel"
        />
        {date && (
          <button onClick={() => setDate('')} className="btn btn-soft" title="Effacer le filtre de date">
            <Icon name="close" className="text-[16px]" />
          </button>
        )}
        <button
          onClick={() => setReviewOnly((v) => !v)}
          className={`btn ${reviewOnly ? 'bg-error text-on-error hover:bg-error/90' : 'btn-soft'}`}
          title="Afficher uniquement les appels à examiner"
        >
          <Icon name="flag" className="text-[18px]" />
          À examiner{reviewCount > 0 ? ` (${reviewCount})` : ''}
        </button>
      </div>

      <div className="card overflow-hidden">
        <table className="w-full text-sm">
          <thead>
            <tr className="text-left section-label border-b border-outline-variant bg-surface-container-low">
              <th className="px-5 py-3 font-semibold">Appel</th>
              <th className="px-5 py-3 font-semibold">Conseiller</th>
              <th className="px-5 py-3 font-semibold">Durée</th>
              <th className="px-5 py-3 font-semibold">Émotion</th>
              <th className="px-5 py-3 font-semibold">Statut</th>
              <th className="px-5 py-3" />
            </tr>
          </thead>
          <tbody>
            {filtered.length === 0 && (
              <tr>
                <td colSpan={6} className="px-5 py-8 text-center text-on-surface-variant">
                  {calls.length === 0 ? 'Aucun appel.' : 'Aucun appel ne correspond aux filtres.'}
                </td>
              </tr>
            )}
            {paged.map((c) => (
              <tr key={c.id} className="border-b border-outline-variant/60 last:border-0 hover:bg-surface-container-low transition-colors">
                <td className="px-5 py-3">
                  <Link to={`/calls/${c.id}`} className="flex items-center gap-3 group">
                    <span className={`w-9 h-9 rounded-full flex items-center justify-center shrink-0 ${iconTone(c)}`}>
                      <Icon name="call" fill className="text-[18px]" />
                    </span>
                    <span className="min-w-0">
                      <span className="flex items-center gap-2 font-medium text-on-surface group-hover:text-primary transition-colors">
                        Appel #{c.id}
                        {c.review_worthy && (
                          <span
                            className="inline-flex items-center gap-0.5 text-[10px] font-medium text-error bg-error-container/40 px-1.5 py-0.5 rounded-full"
                            title={c.review_reason || 'À examiner'}
                          >
                            <Icon name="flag" className="text-[12px]" /> {c.review_reason || 'à examiner'}
                          </span>
                        )}
                      </span>
                      <span className="block text-xs text-on-surface-variant truncate max-w-[220px]">
                        {relTime(c.started_at)}
                        {c.category && <span className="text-primary/70"> · {c.category}</span>}
                      </span>
                    </span>
                  </Link>
                </td>
                <td className="px-5 py-3">
                  <Link to={`/agents/${c.agent_id}`} className="text-on-surface-variant hover:text-primary">
                    {c.agent_name || `#${c.agent_id}`}
                  </Link>
                </td>
                <td className="px-5 py-3 tabular-nums text-on-surface-variant">{fmtDur(c.duration)}</td>
                <td className="px-5 py-3">
                  {c.dominant_emotion ? <EmotionBadge emotion={c.dominant_emotion} /> : <span className="text-on-surface-variant">—</span>}
                </td>
                <td className="px-5 py-3"><StatusBadge status={c.status} /></td>
                <td className="px-5 py-3 text-right">
                  <Link to={`/calls/${c.id}`} className="inline-flex text-on-surface-variant hover:text-primary" title="Ouvrir">
                    <Icon name="chevron_right" />
                  </Link>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
        <div className="px-5 py-3 border-t border-outline-variant flex items-center justify-between gap-3 text-xs text-on-surface-variant">
          <span>
            {filtered.length === 0
              ? 'Aucun appel'
              : `${start + 1}–${Math.min(start + PAGE_SIZE, filtered.length)} sur ${filtered.length}`}
            {filtered.length !== calls.length && ` (filtré de ${calls.length})`}
          </span>
          {pageCount > 1 && (
            <div className="flex items-center gap-1">
              <button
                onClick={() => setPage(safePage - 1)}
                disabled={safePage <= 1}
                className="inline-flex items-center justify-center w-8 h-8 rounded-lg border border-outline-variant hover:bg-surface-container disabled:opacity-40 disabled:pointer-events-none"
                aria-label="Page précédente"
              >
                <Icon name="chevron_left" className="text-[18px]" />
              </button>
              <span className="px-2 tabular-nums">Page {safePage} / {pageCount}</span>
              <button
                onClick={() => setPage(safePage + 1)}
                disabled={safePage >= pageCount}
                className="inline-flex items-center justify-center w-8 h-8 rounded-lg border border-outline-variant hover:bg-surface-container disabled:opacity-40 disabled:pointer-events-none"
                aria-label="Page suivante"
              >
                <Icon name="chevron_right" className="text-[18px]" />
              </button>
            </div>
          )}
        </div>
      </div>
    </div>
  )
}
